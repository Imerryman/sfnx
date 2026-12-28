// The original two-row window for the card diagnostics and fiber emulator.
constexpr int VTQ_PASS = 2;

__device__ __forceinline__ void vtq_transform(VtqAct& out, const int8_t* q, float d, int global_unit) {
    const int lane = threadIdx.x & 31;
    int v = q[lane];
    if (vtq::negative(global_unit * 32 + lane)) v = -v;
#pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
        const int other = __shfl_xor_sync(VTQ_WARP, v, bit);
        v = other + ((lane & bit) ? -v : v);
    }
    const unsigned bytes = (unsigned(v) & 255u) | (unsigned((v + 128) >> 8) << 8 & 0xff00u);
    const unsigned b1 = __shfl_xor_sync(VTQ_WARP, bytes, 1);
    const unsigned b2 = __shfl_xor_sync(VTQ_WARP, bytes, 2);
    const unsigned b3 = __shfl_xor_sync(VTQ_WARP, bytes, 3);
    if ((lane & 3) == 0) {
        const unsigned x = __byte_perm(bytes, b1, 0x5410), y = __byte_perm(b2, b3, 0x5410);
        out.q[lane / 4] = make_uint2(__byte_perm(x, y, 0x6420), __byte_perm(x, y, 0x7531));
        if (lane == 0) out.scale = d;
    }
}

template <bool DOWN>
__global__ void __launch_bounds__(VTQ_THREADS, 2) k_vtq_window(VtqArgs a) {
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
    __shared__ VtqBook books[8];
    __shared__ float gu[DOWN ? 1 : 64 * VTQ_PASS];
    extern __shared__ VtqAct acts[];
    if (tid < 8) books[tid] = VTQ_BOOKS.bank[tid];
    const VtqStream initial = load(0);
#pragma unroll 1
    for (int j0 = 0; j0 < job.n; j0 += VTQ_PASS) {
        const int count = min(VTQ_PASS, job.n - j0);
        for (int i = warp; i < count * nu; i += VTQ_THREADS / 32) {
            const int j = i / nu, u = i % nu;
            const size_t src = DOWN ? job.out[j0 + j] : job.y[j0 + j];
            const size_t at = src * nu + u;
            vtq_transform(acts[i], (DOWN ? a.h : a.x) + at * 32, (DOWN ? a.hd : a.xd)[at], first + u);
        }
        __syncthreads();
        float acc[VTQ_PASS] = {};
        VtqStream next = initial;
#pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            const VtqStream now = next;
            if (b + 1 < blocks) next = load(b + 1);
            __syncwarp();
            const VtqWeights w = vtq_unpack(now, books);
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
        if (stream == 0) {
#pragma unroll
            for (int j = 0; j < VTQ_PASS; ++j) {
                if (j >= count) break;
                if constexpr (DOWN) a.out[size_t(job.out[j0 + j]) * a.os + band * 8 + row] = acc[j];
                else gu[j * 64 + warp * 8 + row] = acc[j];
            }
        }
        __syncthreads();
        if constexpr (!DOWN) {
            if (warp < count) {
                const size_t pick = job.out[j0 + warp];
                const int col = int(blockIdx.x) * 32 + lane;
                const float g = gu[warp * 64 + lane], u = gu[warp * 64 + lane + 32];
                const float gv = fminf(g, a.lim), uv = fminf(fmaxf(u, -a.lim), a.lim);
                const float e = expf(gv >= 0 ? -gv : gv);
                const float v = gv * ((gv >= 0 ? 1.f : e) / (1.f + e)) * uv * a.pw[pick];
                float maxv = fabsf(v);
#pragma unroll
                for (int o = 16; o; o /= 2) maxv = fmaxf(maxv, __shfl_xor_sync(VTQ_WARP, maxv, o));
                const float d = maxv / 127.f;
                a.h[pick * a.ffs + col] = maxv == 0.f ? 0 : int8_t(roundf(v / d));
                if (lane == 0) a.hd[pick * (a.ffs / 32) + blockIdx.x] = __half2float(__float2half(d));
                if (a.gu) {
                    a.gu[pick * 2 * a.ffs + col] = g;
                    a.gu[pick * 2 * a.ffs + a.ffs + col] = u;
                }
            }
            __syncthreads();
        }
    }
}
