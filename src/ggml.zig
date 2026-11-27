const std = @import("std");

const ggml_c = @cImport({
    @cInclude("ggml.h");
    @cInclude("ggml-cpu.h");
});

// zig fmt: off
pub const GGMLType = enum(u32) {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q6_K = 14,
};
// zig fmt: on

// QK = number of values after dequantization
// QK_K = super-block size
const QK_K = 256;
const K_SCALE_SIZE = 12;

// 4-bit quantization
// 8 blocks of 32 elements each
// weight is represented as x = a * q + b
// Effectively 4.5 bits per weight
const BlockQ4K = extern struct {
    d: f16, // super-block scale for quantized scales
    dmin: f16, // super-block scale for quantized mins
    scales: [K_SCALE_SIZE]u8, // scales and mins, quantized with 6 bits
    qs: [QK_K / 2]u8, // 4--bit quants
};

// 6-bit quantization
// weight is represented as x = a * q
// 16 blocks of 16 elements each
// Effectively 6.5625 bits per weight
const BlockQ6K = extern struct {
    ql: [QK_K / 2]u8, // quants, lower 4 bits
    qh: [QK_K / 4]u8, // quants, upper 2 bits
    scales: [QK_K / 16]i8, // scales, quantized with 8 bits
    d: f16, // super-block scale
};

const TypeTraits = struct { name: []const u8, blck_size: u32, type_size: u32, is_quantized: bool };

pub fn traits(t: GGMLType) TypeTraits {
    return switch (t) {
        .GGML_TYPE_F32 => .{ .name = "f32", .blck_size = 1, .type_size = @sizeOf(f32), .is_quantized = false },
        .GGML_TYPE_Q4_K => .{ .name = "q4_K", .blck_size = QK_K, .type_size = @sizeOf(BlockQ4K), .is_quantized = true },
        .GGML_TYPE_Q6_K => .{ .name = "q6_K", .blck_size = QK_K, .type_size = @sizeOf(BlockQ6K), .is_quantized = true },
    };
}

test "traits" {
    try std.testing.expectEqual(144, traits(.GGML_TYPE_Q4_K).type_size);
    try std.testing.expectEqual(210, traits(.GGML_TYPE_Q6_K).type_size);
}

pub fn matmul(c: []f32, a: []const f32, a_dims: []const u64, b: []const f32, b_dims: []const u64) !void {
    // ggml tensor data is stored in row-major order (rows contiguous) = [rows][cols]
    // ggml shape is stored in the opposite order (inner most first)
    // dimensions = [cols][rows]
    // to calculate float at [row][col]
    // cols = dimension[0]; rows = dimension[1]
    // data[row][col] = data[cols*row + col]
    if (a_dims[0] != b_dims[1]) return error.ShapeMismatch;

    //A : m × n      (ggml shape {n, m})
    //B : n × p      (ggml shape {p, n})
    //C : m × p      (ggml shape {p, m})
    const n = a_dims[0];
    const m = a_dims[1];
    const p = b_dims[0];
    if (a.len != n * m or b.len != n * p or c.len != m * p) return error.ShapeMismatch;

    var sum: f32 = 0;
    for (0..m) |i| { // row of A (and of C)
        for (0..p) |j| { // column of B (and of C)
            sum = 0;
            for (0..n) |k| { // walk along row i of A and down column j of B
                // C[i][j] = Σ_k  A[i][k] · B[k][j]
                sum += a[n * i + k] * b[p * k + j];
            }
            // C[i][j] = c[p*i + j]
            c[p * i + j] = sum;
        }
    }
}

pub fn matmul_simd(c: []f32, a: []const f32, a_dims: []const u64, bt: []const f32, bt_dims: []const u64) !void {
    if (a_dims[0] != bt_dims[0]) return error.ShapeMismatch;

    const n = a_dims[0];
    const m = a_dims[1];
    const p = bt_dims[1];
    if (a.len != n * m or bt.len != n * p or c.len != m * p) return error.ShapeMismatch;

    const len = std.simd.suggestVectorLength(f32) orelse 4; // native vector width for target
    for (0..m) |i| { // row of A (and of C)
        for (0..p) |j| { // row of Bt (column of B and of C)
            var acc: @Vector(len, f32) = @splat(0);
            // accumulate over fixed chunks
            var k: usize = 0;
            while (k + len <= n) : (k += len) {
                const a_chunk: @Vector(len, f32) = a[n * i + k ..][0..len].*;
                const b_chunk: @Vector(len, f32) = bt[n * j + k ..][0..len].*;
                acc += a_chunk * b_chunk;
            }
            var sum = @reduce(.Add, acc);
            // remaining elements that don't fill a whole chunk
            while (k < n) : (k += 1) {
                sum += a[n * i + k] * bt[n * j + k];
            }
            c[p * i + j] = sum;
        }
    }
}

pub fn matmul_simd_acc4(c: []f32, a: []const f32, a_dims: []const u64, bt: []const f32, bt_dims: []const u64) !void {
    if (a_dims[0] != bt_dims[0]) return error.ShapeMismatch;

    const n = a_dims[0];
    const m = a_dims[1];
    const p = bt_dims[1];
    if (a.len != n * m or bt.len != n * p or c.len != m * p) return error.ShapeMismatch;

    const len = std.simd.suggestVectorLength(f32) orelse 4;
    const accs = 4; // independent chains so the CPU can overlap the FMAs
    for (0..m) |i| {
        for (0..p) |j| {
            var acc: [accs]@Vector(len, f32) = @splat(@splat(0));
            var k: usize = 0;
            while (k + accs * len <= n) : (k += accs * len) {
                inline for (0..accs) |u| {
                    const a_chunk: @Vector(len, f32) = a[n * i + k + u * len ..][0..len].*;
                    const b_chunk: @Vector(len, f32) = bt[n * j + k + u * len ..][0..len].*;
                    acc[u] += a_chunk * b_chunk;
                }
            }
            while (k + len <= n) : (k += len) {
                const a_chunk: @Vector(len, f32) = a[n * i + k ..][0..len].*;
                const b_chunk: @Vector(len, f32) = bt[n * j + k ..][0..len].*;
                acc[0] += a_chunk * b_chunk;
            }
            var sum = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
            while (k < n) : (k += 1) {
                sum += a[n * i + k] * bt[n * j + k];
            }
            c[p * i + j] = sum;
        }
    }
}

pub fn matmul_ggml(c: []f32, a: []const f32, a_dims: []const u64, bt: []const f32, bt_dims: []const u64) !void {
    if (a_dims[0] != bt_dims[0]) return error.ShapeMismatch;
    if (a.len != a_dims[0] * a_dims[1] or bt.len != bt_dims[0] * bt_dims[1] or c.len != a_dims[1] * bt_dims[1]) return error.ShapeMismatch;

    const n = a_dims[0];
    const m = a_dims[1];
    const p = bt_dims[1];

    const num_tensors = 3;
    const data_size = (a.len + bt.len + c.len) * @sizeOf(f32);
    const ctx = ggml_c.ggml_init(.{
        .mem_size = data_size + num_tensors * ggml_c.ggml_tensor_overhead() + ggml_c.ggml_graph_overhead() + 1024,
        .mem_buffer = null,
        .no_alloc = false,
    }) orelse return error.GgmlInitFailed;
    defer ggml_c.ggml_free(ctx);

    const tensor_a = ggml_c.ggml_new_tensor_2d(ctx, ggml_c.GGML_TYPE_F32, @intCast(n), @intCast(m));
    const tensor_bt = ggml_c.ggml_new_tensor_2d(ctx, ggml_c.GGML_TYPE_F32, @intCast(n), @intCast(p));
    @memcpy(@as([*]f32, @ptrCast(@alignCast(tensor_a.*.data)))[0..a.len], a);
    @memcpy(@as([*]f32, @ptrCast(@alignCast(tensor_bt.*.data)))[0..bt.len], bt);

    const graph = ggml_c.ggml_new_graph(ctx);
    const tensor_ct = ggml_c.ggml_mul_mat(ctx, tensor_a, tensor_bt);
    ggml_c.ggml_build_forward_expand(graph, tensor_ct);

    const n_threads = 1;
    if (ggml_c.ggml_graph_compute_with_ctx(ctx, graph, n_threads) != ggml_c.GGML_STATUS_SUCCESS) return error.ComputeFailed;

    const ct = @as([*]const f32, @ptrCast(@alignCast(tensor_ct.*.data)))[0..c.len];
    transpose(c, ct, m, p);
}

pub fn transpose(dst: []f32, src: []const f32, cols: usize, rows: usize) void {
    for (0..rows) |r| {
        for (0..cols) |c| {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

fn matmulFromBt(c: []f32, a: []const f32, a_dims: []const u64, bt: []const f32, bt_dims: []const u64) !void {
    const b = try std.testing.allocator.alloc(f32, bt.len);
    defer std.testing.allocator.free(b);
    transpose(b, bt, bt_dims[0], bt_dims[1]);
    try matmul(c, a, a_dims, b, &.{ bt_dims[1], bt_dims[0] });
}

const matmul_impls = .{ matmulFromBt, matmul_simd, matmul_simd_acc4 };

test "matmul 2x3 by 3x2" {
    const a = [_]f32{ 7, 9, 11, 8, 10, 12 };
    const bt = [_]f32{ 1, 2, 3, 4, 5, 6 };

    inline for (matmul_impls) |matmul_fn| {
        var c = [_]f32{0} ** 4;
        try matmul_fn(&c, &a, &.{ 3, 2 }, &bt, &.{ 3, 2 });
        try std.testing.expectEqualSlices(f32, &.{ 58, 139, 64, 154 }, &c);
    }
}

test "matmul with identity returns the other operand" {
    const a = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const identity = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };

    inline for (matmul_impls) |matmul_fn| {
        var c = [_]f32{0} ** 9;
        try matmul_fn(&c, &a, &.{ 3, 3 }, &identity, &.{ 3, 3 });
        try std.testing.expectEqualSlices(f32, &a, &c);
    }
}

test "matmul non-square output is m rows of p" {
    const a = [_]f32{ 1, 1, 10, 10 };
    const bt = [_]f32{ 1, 1, 2, 2, 3, 3, 4, 4 };

    inline for (matmul_impls) |matmul_fn| {
        var c = [_]f32{0} ** 8;
        try matmul_fn(&c, &a, &.{ 2, 2 }, &bt, &.{ 2, 4 });
        try std.testing.expectEqualSlices(f32, &.{ 2, 4, 6, 8, 20, 40, 60, 80 }, &c);
    }
}

test "matmul rejects mismatched shared dimension" {
    const a = [_]f32{0} ** 6;
    const bt = [_]f32{0} ** 4;

    inline for (matmul_impls) |matmul_fn| {
        var c = [_]f32{0} ** 4;
        try std.testing.expectError(error.ShapeMismatch, matmul_fn(&c, &a, &.{ 3, 2 }, &bt, &.{ 2, 2 }));
    }
}

test "matmul rejects wrongly sized output" {
    const a = [_]f32{0} ** 6;
    const bt = [_]f32{0} ** 6;

    inline for (matmul_impls) |matmul_fn| {
        var c = [_]f32{0} ** 9;
        try std.testing.expectError(error.ShapeMismatch, matmul_fn(&c, &a, &.{ 3, 2 }, &bt, &.{ 3, 2 }));
    }
}

test "matmul_simd matches matmul when shared dimension is not a multiple of the vector width" {
    const n = 19;
    const m = 3;
    const p = 2;
    var a: [n * m]f32 = undefined;
    var bt: [n * p]f32 = undefined;
    for (&a, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx % 7)) - 3;
    for (&bt, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx % 5)) * 0.5;

    var expected = [_]f32{0} ** (m * p);
    var actual = [_]f32{0} ** (m * p);
    try matmulFromBt(&expected, &a, &.{ n, m }, &bt, &.{ n, p });
    try matmul_simd(&actual, &a, &.{ n, m }, &bt, &.{ n, p });

    try std.testing.expectEqualSlices(f32, &expected, &actual);
}

test "matmul_ggml matches matmul" {
    const a = [_]f32{ 7, 9, 11, 8, 10, 12 };
    const bt = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var c = [_]f32{0} ** 4;

    try matmul_ggml(&c, &a, &.{ 3, 2 }, &bt, &.{ 3, 2 });

    try std.testing.expectEqualSlices(f32, &.{ 58, 139, 64, 154 }, &c);
}
