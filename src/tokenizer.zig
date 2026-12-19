const std = @import("std");

pub const TokenType = enum(i32) {
    undefined = 0,
    normal = 1,
    unknown = 2,
    control = 3,
    user_defined = 4,
    unused = 5,
    byte = 6,
    _,
};

pub const Tokenizer = struct {
    model: []const u8,
    tokens: []const []const u8,
    token_type: []const TokenType,
    merges: []const []const u8,
    bos_token_id: u32,
    eos_token_id: u32,
    unknown_token_id: u32,
    vocab: std.StringHashMap(u32),
    merge_rank: std.StringHashMap(u32),

    pub fn init(
        allocator: std.mem.Allocator,
        model: []const u8,
        tokens: []const []const u8,
        token_type: []const TokenType,
        merges: []const []const u8,
        bos_token_id: u32,
        eos_token_id: u32,
        unknown_token_id: u32,
    ) !Tokenizer {
        var vocab = std.StringHashMap(u32).init(allocator);
        errdefer vocab.deinit();
        try vocab.ensureTotalCapacity(@intCast(tokens.len));
        for (tokens, 0..) |token, i| vocab.putAssumeCapacity(token, @intCast(i));

        var merge_rank = std.StringHashMap(u32).init(allocator);
        errdefer merge_rank.deinit();
        try merge_rank.ensureTotalCapacity(@intCast(merges.len));
        for (merges, 0..) |merge, i| merge_rank.putAssumeCapacity(merge, @intCast(i));

        return .{
            .model = model,
            .tokens = tokens,
            .token_type = token_type,
            .merges = merges,
            .bos_token_id = bos_token_id,
            .eos_token_id = eos_token_id,
            .unknown_token_id = unknown_token_id,
            .vocab = vocab,
            .merge_rank = merge_rank,
        };
    }

    // String fields borrow from GGUF metadata; only the slice arrays and maps are owned.
    pub fn deinit(self: *Tokenizer, allocator: std.mem.Allocator) void {
        self.vocab.deinit();
        self.merge_rank.deinit();
        allocator.free(self.tokens);
        allocator.free(self.token_type);
        allocator.free(self.merges);
        self.* = undefined;
    }

    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        // 1. replace all " " with "▁" and append "▁" to the start of the text
        const replaced = try std.mem.replaceOwned(u8, allocator, text, " ", "▁");
        defer allocator.free(replaced);
        const s = try std.mem.concat(allocator, u8, &.{ "▁", replaced });
        defer allocator.free(s);

        // 2. convert text to unicode codepoints
        var pieces: std.ArrayList([]const u8) = .empty;
        defer pieces.deinit(allocator);
        var view = try std.unicode.Utf8View.init(s);
        var it = view.iterator();
        while (it.nextCodepointSlice()) |cp| {
            try pieces.append(allocator, cp);
        }

        // 3. iterate over pairs of codepoints
        // and repeatedly merge the highest-ranked adjacent pairs
        // until no more pairs can be merged
        while (true) {
            var best: ?struct { i: usize, rank: u32 } = null;
            if (pieces.items.len < 2) break;
            for (0..pieces.items.len - 1) |i| {
                const left = pieces.items[i];
                const right = pieces.items[i + 1];
                const key = try std.mem.concat(allocator, u8, &.{ left, " ", right });
                defer allocator.free(key);
                if (self.merge_rank.get(key)) |rank| {
                    if (best == null or rank < best.?.rank) {
                        best = .{ .i = i, .rank = rank };
                    }
                }
            }
            if (best == null) break; // no more pairs can be merged

            // merge: widen the left slice over the right (they're contiguous in `s`),
            // so this needs no allocation
            const best_i = best.?.i;
            const left = pieces.items[best_i];
            const right = pieces.items[best_i + 1];
            pieces.items[best_i] = left.ptr[0 .. left.len + right.len];
            _ = pieces.orderedRemove(best_i + 1); // delete index and shift left
        }

        // 4. look up each token to get the token ID, falling back to
        // raw bytes if the token is not in the vocab
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        try ids.append(allocator, self.bos_token_id);
        for (pieces.items) |piece| {
            if (self.vocab.get(piece)) |id| {
                try ids.append(allocator, id);
            } else {
                // fall back to raw bytes if piece not found in vocab.
                // llama uses SPM (SentencePiece Model) byte fallback tokens
                // https://github.com/google/sentencepiece/blob/a8b911c4f9fc2fc4e6b6e0d6ff83132ca24c9f22/src/model_interface.cc#L272-L281
                for (piece) |byte| {
                    var buf: [6]u8 = undefined;
                    const key = std.fmt.bufPrint(&buf, "<0x{X:0>2}>", .{byte}) catch unreachable;
                    try ids.append(allocator, self.vocab.get(key) orelse self.unknown_token_id);
                }
            }
        }
        return ids.toOwnedSlice(allocator);
    }

    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(allocator);

        for (ids) |id| {
            const token = self.tokens[id];
            switch (self.token_type[id]) {
                .control, .unknown => continue,
                .byte => try out.append(allocator, std.fmt.parseInt(u8, token[3..5], 16) catch unreachable),
                else => try out.appendSlice(allocator, token),
            }
        }

        const text = std.mem.cutPrefix(u8, out.items, "▁") orelse out.items;
        return std.mem.replaceOwned(u8, allocator, text, "▁", " ");
    }
};

test "decode skips bos/eos/unk, restores spaces and drops the leading space" {
    const allocator = std.testing.allocator;
    const tokens = try allocator.dupe([]const u8, &.{ "<unk>", "<s>", "</s>", "▁hello", "▁world", "!" });
    const token_type = try allocator.dupe(TokenType, &.{ .unknown, .control, .control, .normal, .normal, .normal });
    const merges = try allocator.dupe([]const u8, &.{});
    var tokenizer = try Tokenizer.init(allocator, "llama", tokens, token_type, merges, 1, 2, 0);
    defer tokenizer.deinit(allocator);

    const full = try tokenizer.decode(allocator, &.{ 1, 3, 0, 4, 5, 2 });
    defer allocator.free(full);
    try std.testing.expectEqualStrings("hello world!", full);
}

test "encode looks up vocab ids and falls back to bytes" {
    const allocator = std.testing.allocator;
    const tokens = try allocator.dupe([]const u8, &.{ "<unk>", "<s>", "</s>", "▁", "a", "b", "<0xC3>", "<0xA9>" });
    const token_type = try allocator.dupe(TokenType, &.{ .unknown, .control, .control, .normal, .normal, .normal, .byte, .byte });
    const merges = try allocator.dupe([]const u8, &.{});
    var tokenizer = try Tokenizer.init(allocator, "llama", tokens, token_type, merges, 1, 2, 0);
    defer tokenizer.deinit(allocator);

    const ids = try tokenizer.encode(allocator, "ab");
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 4, 5 }, ids);

    const bytes = try tokenizer.encode(allocator, "é");
    defer allocator.free(bytes);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 6, 7 }, bytes);
}

test "encode prepends dummy prefix and merges adjacent pairs" {
    const allocator = std.testing.allocator;
    const tokens = try allocator.dupe([]const u8, &.{ "<unk>", "<s>", "</s>", "▁", "h", "e", "he", "▁he" });
    const token_type = try allocator.dupe(TokenType, &.{ .unknown, .control, .control, .normal, .normal, .normal, .normal, .normal });
    const merges = try allocator.dupe([]const u8, &.{ "h e", "▁ he" });
    var tokenizer = try Tokenizer.init(allocator, "llama", tokens, token_type, merges, 1, 2, 0);
    defer tokenizer.deinit(allocator);

    const ids = try tokenizer.encode(allocator, "he");
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 7 }, ids);
}

test "round trip hello world" {
    const allocator = std.testing.allocator;
    const tokens = try allocator.dupe([]const u8, &.{
        "<unk>", "<s>", "</s>",
        "▁",
        "h",     "e",   "l",
        "o",     "w",   "r",
        "d",
    });
    const token_type = try allocator.dupe(TokenType, &.{
        .unknown, .control, .control,
        .normal,  .normal,  .normal,
        .normal,  .normal,  .normal,
        .normal,  .normal,
    });
    const merges = try allocator.dupe([]const u8, &.{});
    var tokenizer = try Tokenizer.init(allocator, "llama", tokens, token_type, merges, 1, 2, 0);
    defer tokenizer.deinit(allocator);

    const ids = try tokenizer.encode(allocator, "hello world");
    defer allocator.free(ids);
    const text = try tokenizer.decode(allocator, ids);
    defer allocator.free(text);
    try std.testing.expectEqualStrings("hello world", text);
}

test "decode maps byte tokens back to raw bytes" {
    const allocator = std.testing.allocator;
    const tokens = try allocator.dupe([]const u8, &.{ "<unk>", "<s>", "</s>", "▁", "<0xC3>", "<0xA9>" });
    const token_type = try allocator.dupe(TokenType, &.{ .unknown, .control, .control, .normal, .byte, .byte });
    const merges = try allocator.dupe([]const u8, &.{});
    var tokenizer = try Tokenizer.init(allocator, "llama", tokens, token_type, merges, 1, 2, 0);
    defer tokenizer.deinit(allocator);

    const text = try tokenizer.decode(allocator, &.{ 1, 3, 4, 5 });
    defer allocator.free(text);
    try std.testing.expectEqualStrings("é", text);
}
