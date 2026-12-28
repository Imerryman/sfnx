// Matched window probes. Each uses the production grid, job passes and
// primitives. The isolated arms do not replace or run in the engine.
enum class VtqProbe { LOADS, DECODE, FAST_DECODE, DOTS, TRANSFORM, GATE_UP };

__global__ void k_vtq_h_probe(VtqArgs a) {
    const int ji = blockIdx.y;
    if (ji >= *a.njobs || !vtq_expert(a.w, a.jobs[ji].w)) return;
    const Job& job = a.jobs[ji];
    const int col = int(blockIdx.x) * 32 + (threadIdx.x & 31);
    for (int j = threadIdx.x / 32; j < job.n; j += blockDim.x / 32) {
        const size_t pick = job.out[j];
        const float* gu = a.gu + pick * 2 * a.ffs;
        const float gv = fminf(gu[col], a.lim), uv = fminf(fmaxf(gu[a.ffs + col], -a.lim), a.lim);
        const float e = expf(gv >= 0 ? -gv : gv);
        const float v = gv * ((gv >= 0 ? 1.f : e) / (1.f + e)) * uv * a.pw[pick];
        float maxv = fabsf(v);
#pragma unroll
        for (int o = 16; o; o /= 2) maxv = fmaxf(maxv, __shfl_xor_sync(VTQ_WARP, maxv, o));
        const float d = maxv / 127.f;
        a.h[pick * a.ffs + col] = maxv == 0.f ? 0 : int8_t(roundf(v / d));
        if ((threadIdx.x & 31) == 0) a.hd[pick * (a.ffs / 32) + blockIdx.x] = __half2float(__float2half(d));
    }
}

template <bool DOWN, VtqProbe PROBE>
__global__ void __launch_bounds__(VTQ_THREADS, 2) k_vtq_probe(VtqArgs a, unsigned* sink) {
    const int ji = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    if (ji >= *a.njobs) return;
    const Job& job = a.jobs[ji];
    const uint8_t* weights = vtq_expert(a.w, job.w);
    if (!weights) return;
    const int nu = DOWN ? a.ffs / 32 : VTQ_KU;
    const int first = DOWN ? a.fb0 : 0;
    const int b0 = vtq::dn_first(first), blocks = vtq::dn_count(first, first + nu);
    const int band = int(blockIdx.x) * (DOWN ? 8 : 4) + (DOWN ? warp : warp % 4) + (!DOWN && warp >= 4 ? a.ffs / 8 : 0);
    const int stream = lane / 8, row = lane % 8;
    const auto load = [&](int b) { return vtq_load(vtq_tile<DOWN>(weights, band, b), stream, row); };
    extern __shared__ VtqAct acts[];
    __shared__ VtqBook books[8];
    unsigned used = 0;
    VtqWeights lattice{};
    VtqStream seed{};
    if constexpr (PROBE == VtqProbe::DECODE || PROBE == VtqProbe::FAST_DECODE || PROBE == VtqProbe::DOTS || PROBE == VtqProbe::GATE_UP) {
        if (tid < 8) books[tid] = VTQ_BOOKS.bank[tid];
        seed = load(0);
        __syncthreads();
        if constexpr (PROBE == VtqProbe::DOTS) lattice = vtq_unpack(seed, books);
    }
    if constexpr (PROBE == VtqProbe::DOTS) {
        // Hold varied synthetic coefficients in the same shared layout as the
        // transformed units. Seed once to keep the dot body independent of H32.
        auto* words = reinterpret_cast<unsigned*>(acts);
        constexpr int act_words = sizeof(VtqAct) / sizeof(unsigned), scale_word = offsetof(VtqAct, scale) / sizeof(unsigned);
        const int len = min(VTQ_PASS, job.n) * nu * act_words;
        for (int i = tid; i < len; i += VTQ_THREADS)
            words[i] = (i % act_words == scale_word) ? __float_as_uint(.001f) : unsigned(i) * 0x9e3779b9u;
        __syncthreads();
    }
#pragma unroll 1
    for (int j0 = 0; j0 < job.n; j0 += VTQ_PASS) {
        const int count = min(VTQ_PASS, job.n - j0);
        if constexpr (PROBE == VtqProbe::TRANSFORM || PROBE == VtqProbe::GATE_UP) {
            for (int i = warp; i < count * nu; i += VTQ_THREADS / 32) {
                const int j = i / nu, u = i % nu;
                const size_t src = DOWN ? job.out[j0 + j] : job.y[j0 + j];
                const size_t at = src * nu + u;
                vtq_transform(acts[i], (DOWN ? a.h : a.x) + at * 32, (DOWN ? a.hd : a.xd)[at], first + u);
            }
            __syncthreads();
            if constexpr (PROBE == VtqProbe::TRANSFORM) {
                // Consume one word per lane after the shared stores, then fence reuse.
                const int span = count * nu * int(sizeof(VtqAct) / sizeof(unsigned));
                used ^= reinterpret_cast<const unsigned*>(acts)[tid % span];
                __syncthreads();
            }
        }
        if constexpr (PROBE != VtqProbe::TRANSFORM) {
            float acc[VTQ_PASS] = {};
            VtqStream next = seed;
#pragma unroll 1
            for (int b = 0; b < blocks; ++b) {
                if constexpr (PROBE == VtqProbe::LOADS) {
                    const VtqStream v = load(b);
                    used ^= v.base.x ^ v.base.y ^ v.high ^ v.scale;
                } else if constexpr (PROBE == VtqProbe::DECODE || PROBE == VtqProbe::FAST_DECODE) {
                    VtqStream v = seed;
                    // Vary the four indices without streaming the weights.
                    v.base.x ^= unsigned(b + j0) * 0x9e3779b9u;
                    v.base.y ^= unsigned(b + j0) * 0x7feb352du;
                    const auto w = PROBE == VtqProbe::FAST_DECODE ? vtq_unpack_fast(v, books) : vtq_unpack(v, books);
#pragma unroll
                    for (int i = 0; i < 4; ++i) used ^= w.q[i].x ^ w.q[i].y;
                } else {
                    VtqWeights w = lattice;
                    if constexpr (PROBE == VtqProbe::GATE_UP) {
                        const VtqStream now = next;
                        if (b + 1 < blocks) next = load(b + 1);
                        __syncwarp();
                        w = vtq_unpack(now, books);
                    }
                    const int u = (b0 + b) * vtq::FF_PER_BLOCK - first;
#pragma unroll
                    for (int j = 0; j < VTQ_PASS; ++j) {
                        if (j >= count) break;
                        const VtqAct* x = acts + j * nu;
                        if (!DOWN || (u >= 0 && u < nu)) acc[j] = vtq_term<0>(w, x[u], stream, false, acc[j]);
                        if (!DOWN || (u + 1 >= 0 && u + 1 < nu)) acc[j] = vtq_term<0>(w, x[u + 1], stream, true, acc[j]);
                        if (!DOWN || (u + 2 >= 0 && u + 2 < nu)) acc[j] = vtq_term<1>(w, x[u + 2], stream, false, acc[j]);
                        if (!DOWN || (u + 3 >= 0 && u + 3 < nu)) acc[j] = vtq_term<1>(w, x[u + 3], stream, true, acc[j]);
                    }
                }
            }
            if constexpr (PROBE == VtqProbe::DOTS) used ^= __float_as_uint(acc[0]) ^ __float_as_uint(acc[1]);
            if constexpr (PROBE == VtqProbe::GATE_UP) {
                if (stream == 0)
                    for (int j = 0; j < count; ++j)
                        a.gu[size_t(job.out[j0 + j]) * 2 * a.ffs + band * 8 + row] = acc[j];
                __syncthreads();
            }
        }
    }
    if constexpr (PROBE != VtqProbe::GATE_UP) sink[(size_t(ji) * gridDim.x + blockIdx.x) * VTQ_THREADS + tid] = used;
}
