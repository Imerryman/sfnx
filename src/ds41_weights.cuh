// Loads of weights. A layer's weights are about ten times what the L2 holds, and nothing reads one twice before the layer comes round again; what they push out of there is the next kernels'
// code, and a KB of that costs an SM 0.38 us from the memory, 0.13 from the L2 (ds41_code_test). once (FNX_DS41_WEIGHTS_ONCE): the load says so (PTX .cs, "cache streaming, likely accessed
// once"), and the L2 may give up its line first. The weights' scales too, a seventeenth of the bytes but 6 to 14 MB of a layer (a warp's lanes take a sector of them together, so nobody reads
// one twice either), and the boundaries' matrices, 2 MB each. Either way a barrier behind the load stays behind it, which is not so for __ldg: such loads (.nc) have been moved past one
#pragma once
#include <cuda_runtime.h>
namespace fnx::ds41 {
template <class V>   // int4 or uint4
__device__ __forceinline__ V weight16(const void* p, bool once) {
    V v;
    if (once) asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    else v = *static_cast<const V*>(p);
    return v;
}
__device__ __forceinline__ uint2 weight8(const void* p, bool once) {
    uint2 v;
    if (once) asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    else v = *static_cast<const uint2*>(p);
    return v;
}
__device__ __forceinline__ unsigned scale8(const uint8_t* p, bool once) {
    unsigned v;
    if (once) asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    else v = *p;
    return v;
}
__device__ __forceinline__ unsigned short scale16(const uint16_t* p, bool once) {
    unsigned short v;
    if (once) asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    else v = *p;
    return v;
}
__device__ __forceinline__ float matrix(const float* p, bool once) {
    float v;
    if (once) asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
    else v = *p;
    return v;
}
}  // namespace fnx::ds41
