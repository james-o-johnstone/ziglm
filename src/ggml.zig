const std = @import("std");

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

pub fn matmul(c: []f32, a: []const f32, a_dims: []const u64, bt: []const f32, bt_dims: []const u64) !void {
    // ggml tensor data is stored in row-major order (rows contiguous) = [rows][cols]
    // ggml shape is stored in the opposite order (inner most first)
    // dimensions = [cols][rows]
    // to calculate float at [row][col]
    // cols = dimension[0]; rows = dimension[1]
    // data[row][col] = data[cols*row + col]
    if (a_dims[0] != bt_dims[0]) return error.ShapeMismatch;

    //A  : m × n      (ggml shape {n, m})
    //Bt : p × n      (ggml shape {n, p})   B transposed, so each row of Bt is a column of B
    //C  : m × p      (ggml shape {p, m})
    //C = A · B = A · Btᵀ = (m×n)·(n×p) = m×p
    const n = a_dims[0];
    const m = a_dims[1];
    const p = bt_dims[1];
    if (a.len != n * m or bt.len != n * p or c.len != m * p) return error.ShapeMismatch;

    var sum: f32 = 0;
    for (0..m) |i| { // row of A (and of C)
        for (0..p) |j| { // row of Bt (column of B and of C)
            sum = 0;
            for (0..n) |k| { // walk along row i of A and row j of Bt
                // C[i][j] = Σ_k  A[i][k] · Bt[j][k]
                sum += a[n * i + k] * bt[n * j + k];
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

pub fn transpose(dst: []f32, src: []const f32, cols: usize, rows: usize) void {
    for (0..rows) |r| {
        for (0..cols) |c| {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

const matmul_impls = .{ matmul, matmul_simd };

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
    try matmul(&expected, &a, &.{ n, m }, &bt, &.{ n, p });
    try matmul_simd(&actual, &a, &.{ n, m }, &bt, &.{ n, p });

    try std.testing.expectEqualSlices(f32, &expected, &actual);
}
