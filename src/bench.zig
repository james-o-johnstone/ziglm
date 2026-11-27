const std = @import("std");
const ggml = @import("ggml.zig");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.gpa;

    const N: usize = 2048;

    const a = try allocator.alloc(f32, N * N);
    defer allocator.free(a);

    const b = try allocator.alloc(f32, N * N);
    defer allocator.free(b);

    for (a, 0..) |*v, n| v.* = @as(f32, @floatFromInt(n));
    for (b, 0..) |*v, n| v.* = @as(f32, @floatFromInt(n)) * 0.5;

    const out = try allocator.alloc(f32, N * N);
    defer allocator.free(out);

    var start = std.Io.Timestamp.now(io, .real);
    try ggml.matmul(out, a, &.{ N, N }, b, &.{ N, N });
    std.mem.doNotOptimizeAway(out);
    const matmul_ms = start.untilNow(io, .real).toMilliseconds();

    start = std.Io.Timestamp.now(io, .real);
    try ggml.matmul_simd(out, a, &.{ N, N }, b, &.{ N, N });
    std.mem.doNotOptimizeAway(out);
    const matmul_simd_ms = start.untilNow(io, .real).toMilliseconds();

    start = std.Io.Timestamp.now(io, .real);
    try ggml.matmul_simd_acc4(out, a, &.{ N, N }, b, &.{ N, N });
    std.mem.doNotOptimizeAway(out);
    const matmul_simd_acc4_ms = start.untilNow(io, .real).toMilliseconds();

    start = std.Io.Timestamp.now(io, .real);
    try ggml.matmul_ggml(out, a, &.{ N, N }, b, &.{ N, N });
    std.mem.doNotOptimizeAway(out);
    const matmul_ggml_ms = start.untilNow(io, .real).toMilliseconds();

    std.debug.print("matmul time: {d:.2} ms\n", .{@as(f64, @floatFromInt(matmul_ms))});
    std.debug.print("SIMD time: {d:.2} ms\n", .{@as(f64, @floatFromInt(matmul_simd_ms))});
    std.debug.print("SIMD 4 acc time: {d:.2} ms\n", .{@as(f64, @floatFromInt(matmul_simd_acc4_ms))});
    std.debug.print("ggml time: {d:.2} ms\n", .{@as(f64, @floatFromInt(matmul_ggml_ms))});
}
