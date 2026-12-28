// Exact window products with one activation transform and at most four rows per weight pass.
__device__ __forceinline__ void vtq_store_activation(VtqAct* acts, int i, int v, float scale, int unit) {
    const int lane = threadIdx.x & 31;
    if (vtq::negative(unit * 32 + lane)) v = -v;
    #pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
        const int other = __shfl_xor_sync(VTQ_WARP, v, bit);
        v = other + ((lane & bit) ? -v : v);
    }
    auto& a = acts[i];
    v = (v & 255) | (((v + 128) >> 8) & 255) << 8;
    const unsigned p = unsigned(v) & 65535u;
    const unsigned b = __shfl_xor_sync(VTQ_WARP, p, 1);
    const unsigned c = __shfl_xor_sync(VTQ_WARP, p, 2);
    const unsigned d = __shfl_xor_sync(VTQ_WARP, p, 3);
    if ((lane & 3) == 0) {
        const unsigned lo = p | b << 16, hi = c | d << 16;
        a.q[lane / 4] = make_uint2(__byte_perm(lo, hi, 0x6420), __byte_perm(lo, hi, 0x7531));
        if (lane == 0) a.scale = scale;
    }
}

__global__ void k_vtq_pre_x(VtqAct* a, const int8_t* x, const float* xd, int n) {
    const int i = int(blockIdx.x) * 4 + threadIdx.x / 32;
    if (i < n) vtq_store_activation(a, i, int(x[i * 32 + (threadIdx.x & 31)]), xd[i], i % VTQ_KU);
}

__device__ __forceinline__ void vtq_finish_h(const VtqArgs& a, VtqAct* h, size_t pick, int unit, float g, float u) {
    const int lane = threadIdx.x & 31;
    const float gv = fminf(g, a.lim), uv = fminf(fmaxf(u, -a.lim), a.lim);
    const float e = expf(gv >= 0 ? -gv : gv);
    const float v = gv * ((gv >= 0 ? 1.f : e) / (1.f + e)) * uv * a.pw[pick];
    float maxv = fabsf(v);
    #pragma unroll
    for (int o = 16; o; o /= 2) maxv = fmaxf(maxv, __shfl_xor_sync(VTQ_WARP, maxv, o));
    const float d = maxv / 127.f, d16 = __half2float(__float2half(d));
    const int q = maxv == 0.f ? 0 : int(roundf(v / d));
    const int at = int(pick) * (a.ffs / 32) + unit;
    a.h[at * 32 + lane] = int8_t(q);
    if (lane == 0) a.hd[at] = d16;
    vtq_store_activation(h, at, q, d16, a.fb0 + unit);
}

template <bool DOWN, int CAP, bool FAST = false, int RESIDENT = 2>
__global__ void __launch_bounds__(VTQ_THREADS, RESIDENT) k_vtq_window_pre(VtqArgs a, const VtqAct* rotated, VtqAct* h) {
    const int ji = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    if (ji >= *a.njobs) return;
    const Job& job = a.jobs[ji];
    const auto* weights = vtq_expert(a.w, job.w);
    if (!weights) return;
    const int nu = DOWN ? a.ffs / 32 : VTQ_KU, first = DOWN ? a.fb0 : 0;
    const int b0 = vtq::dn_first(first), blocks = vtq::dn_count(first, first + nu);
    const int band = int(blockIdx.x) * (DOWN ? 8 : 4) + (DOWN ? warp : warp % 4) + (!DOWN && warp >= 4 ? a.ffs / 8 : 0);
    const int stream = lane / 8, row = lane % 8;
    const auto load = [&](int b) { return vtq_load(vtq_tile<DOWN>(weights, band, b), stream, row); };
    const auto token = [&](int j) { return DOWN ? job.out[j] : job.y[j]; };
    __shared__ VtqBook books[8];
    __shared__ float gu[DOWN ? 1 : CAP * 64];
    extern __shared__ VtqAct local[];
    if (tid < 8) books[tid] = VTQ_BOOKS.bank[tid];
    const auto initial = load(0);
    __syncthreads();
    #pragma unroll 1
    for (int j0 = 0; j0 < job.n; j0 += CAP) {
        const int count = min(CAP, job.n - j0);
        const VtqAct* x[CAP];
        #pragma unroll
        for (int j = 0; j < CAP; ++j) {
            if (j >= count) break;
            x[j] = local + j * nu;
        }
        {
            constexpr int words = sizeof(VtqAct) / sizeof(unsigned);
            auto* dst = reinterpret_cast<unsigned*>(local);
            for (int i = tid; i < count * nu * words; i += VTQ_THREADS) {
                const int j = i / (nu * words), c = i % (nu * words);
                const auto* src = reinterpret_cast<const unsigned*>(rotated + size_t(token(j0 + j)) * nu);
                dst[i] = __ldg(src + c);
            }
            __syncthreads();
        }
        float acc[CAP] = {};
        auto next = initial;
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            const VtqStream code = next;
            if (b + 1 < blocks) next = load(b + 1);
            __syncwarp();
            const VtqWeights w = FAST ? vtq_unpack_fast(code, books) : vtq_unpack(code, books);
            const int u = (b0 + b) * 4 - first;
            #pragma unroll
            for (int j = 0; j < CAP; ++j) {
                if (j >= count) break;
                if (!DOWN || (u >= 0 && u < nu)) acc[j] = vtq_term<0>(w, x[j][u], stream, false, acc[j]);
                if (!DOWN || (u + 1 >= 0 && u + 1 < nu)) acc[j] = vtq_term<0>(w, x[j][u + 1], stream, true, acc[j]);
                if (!DOWN || (u + 2 >= 0 && u + 2 < nu)) acc[j] = vtq_term<1>(w, x[j][u + 2], stream, false, acc[j]);
                if (!DOWN || (u + 3 >= 0 && u + 3 < nu)) acc[j] = vtq_term<1>(w, x[j][u + 3], stream, true, acc[j]);
            }
        }
        if (stream == 0) {
            #pragma unroll
            for (int j = 0; j < CAP; ++j) {
                if (j >= count) break;
                if constexpr (DOWN) a.out[size_t(job.out[j0 + j]) * a.os + band * 8 + row] = acc[j];
                else gu[j * 64 + warp * 8 + row] = acc[j];
            }
        }
        __syncthreads();
        if constexpr (!DOWN) {
            if (warp < count) {
                const size_t pick = job.out[j0 + warp];
                const int unit = blockIdx.x, col = unit * 32 + lane;
                const float g = gu[warp * 64 + lane], u = gu[warp * 64 + lane + 32];
                vtq_finish_h(a, h, pick, unit, g, u);
                if (a.gu) {
                    a.gu[pick * 2 * a.ffs + col] = g;
                    a.gu[pick * 2 * a.ffs + a.ffs + col] = u;
                }
            }
            __syncthreads();
        }
    }
}
