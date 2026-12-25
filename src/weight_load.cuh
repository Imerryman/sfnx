// A wide read of a matrix's values. A window reads gigabytes of them, each line once for all its rows, through 6 MB of L2 a
// card (a V100's) that also hold the code of the kernels to come and what they hand to each other. Built with
// FNX_STREAM_WEIGHTS=1 such a read says so: ld.global.cs, for which "global lines [are allocated] with evict-first policy in L1
// and L2 to limit cache pollution" (NVIDIA's PTX ISA, Cache Operators), so a weight goes before anything else has to. For what
// is read once a launch: not for scales, whose lines serve many rows. The same values either way.
#pragma once

namespace fnx {

template <class V> __device__ __forceinline__ V weights_at(const V* p) {
#if FNX_STREAM_WEIGHTS
    return __ldcs(p);
#else
    return __ldg(p);
#endif
}

}  // namespace fnx
