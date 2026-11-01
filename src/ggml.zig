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

pub fn matmul(dst: []f32, a: []const f32, a_dims: []const u64, b: []const f32, b_dims: []const u64) !void {
    // ggml tensor data is stored in row-major order (rows contiguous) = [y][x]
    // ggml shape is stored in the opposite order (inner most first)
    // dimensions = [x][y]
    // to calculate float at [y][x]
    // cols = dimension[0]; rows = dimension[1]
    // data[y][x] = data[cols*y + x]
    if (a_dims[0] != b_dims[0]) return error.ShapeMismatch;

    //A   : y × x      (ggml shape {x, y})
    //B   : z × x      (ggml shape {x, z})
    //dst : z × y      (ggml shape {y, z})
    //dst = B · Aᵀ  =  (z×x)·(x×y) = z×y
    const x = a_dims[0];
    const y = a_dims[1];
    const z = b_dims[1];
    if (a.len != x * y or b.len != x * z or dst.len != y * z) return error.ShapeMismatch;

    var sum: f32 = 0;
    for (0..z) |i| {
        for (0..y) |j| {
            sum = 0;
            for (0..x) |k| {
                // dst[i][j] = Σ_k  B[i][k] · A[j][k]
                sum += b[i * x + k] * a[j * x + k];
            }
            // dst[i][j] = dst[i*y + j]
            dst[i * y + j] = sum;
        }
    }
}

test "matmul 2x3 by 3x2" {
    const a = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const b = [_]f32{ 7, 9, 11, 8, 10, 12 };
    var dst = [_]f32{0} ** 4;

    try matmul(&dst, &a, &.{ 3, 2 }, &b, &.{ 3, 2 });

    try std.testing.expectEqualSlices(f32, &.{ 58, 139, 64, 154 }, &dst);
}

test "matmul with identity returns the other operand" {
    const identity = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    const m = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var dst = [_]f32{0} ** 9;

    try matmul(&dst, &identity, &.{ 3, 3 }, &m, &.{ 3, 3 });

    try std.testing.expectEqualSlices(f32, &m, &dst);
}

test "matmul non-square output is b rows of a rows" {
    const a = [_]f32{ 1, 1, 2, 2, 3, 3, 4, 4 };
    const b = [_]f32{ 1, 1, 10, 10 };
    var dst = [_]f32{0} ** 8;

    try matmul(&dst, &a, &.{ 2, 4 }, &b, &.{ 2, 2 });

    try std.testing.expectEqualSlices(f32, &.{ 2, 4, 6, 8, 20, 40, 60, 80 }, &dst);
}

test "matmul rejects mismatched contraction dimension" {
    const a = [_]f32{0} ** 6;
    const b = [_]f32{0} ** 4;
    var dst = [_]f32{0} ** 4;

    try std.testing.expectError(error.ShapeMismatch, matmul(&dst, &a, &.{ 3, 2 }, &b, &.{ 2, 2 }));
}

test "matmul rejects wrongly sized destination" {
    const a = [_]f32{0} ** 6;
    const b = [_]f32{0} ** 6;
    var dst = [_]f32{0} ** 9;

    try std.testing.expectError(error.ShapeMismatch, matmul(&dst, &a, &.{ 3, 2 }, &b, &.{ 3, 2 }));
}
