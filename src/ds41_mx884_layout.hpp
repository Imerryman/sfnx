// Volta mma.sync.m8n8k4.row.col with FP32 accumulators. See PTX ISA 9.7.16.5.1.
// One warp computes the same tile at four independent block indices. Group g
// consists of lanes 4g..4g+3 and 4g+16..4g+19. No scale crosses a group.
#pragma once

namespace fnx::ds41::mx884 {
#ifdef __CUDACC__
#define FNX_884_HD __host__ __device__
#else
#define FNX_884_HD
#endif
FNX_884_HD constexpr int group(int lane) { return (lane >> 2) & 3; }
FNX_884_HD constexpr int operand(int lane) { return (lane & 3) + ((lane & 16) >> 2); }
FNX_884_HD constexpr int owner(int lane, int r) { return (lane & 12) + (r & 3) + ((r & 4) << 2); }
FNX_884_HD constexpr int row(int lane, int i) { return ((lane & 16) >> 2) + (lane & 1) + (i & 2); }
FNX_884_HD constexpr int col(int lane, int i) { return (i & 4) + (lane & 2) + (i & 1); }
FNX_884_HD constexpr int k_lane(int tid) { return (tid >> 5) * 4 + group(tid); }
// The store and load use different orders. Give the eight output rows
// different starting banks while keeping each K reduction contiguous.
FNX_884_HD constexpr int partial(int r, int c, int k) { return (r * 8 + c) * 33 + k; }
#undef FNX_884_HD
}  // namespace fnx::ds41::mx884
