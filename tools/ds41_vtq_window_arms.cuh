// Window candidates keep one exact integer product per original q8 unit.
enum class VtqActForm { SPLIT, S16, EVEN };
struct VtqEven {
    __half q[32];
    float scale;
    int parity;
};
static_assert(sizeof(VtqEven) == sizeof(VtqAct));

template <VtqActForm FORM>
__device__ __forceinline__ void vtq_store_activation(VtqAct* acts, int i, int v, float scale, int unit) {
    const int lane = threadIdx.x & 31;
    if (vtq::negative(unit * 32 + lane)) v = -v;
    #pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
        const int other = __shfl_xor_sync(VTQ_WARP, v, bit);
        v = other + ((lane & bit) ? -v : v);
    }
    if constexpr (FORM == VtqActForm::EVEN) {
        auto* x = reinterpret_cast<VtqEven*>(acts) + i;
        const int parity = v & 1;
        x->q[lane] = __float2half_rn(float(v - parity));
        if (lane == 0) x->scale = scale, x->parity = parity;
    } else {
        auto& a = acts[i];
        if constexpr (FORM == VtqActForm::SPLIT) {
            v = (v & 255) | (((v + 128) >> 8) & 255) << 8;
        }
        const unsigned p = unsigned(v) & 65535u;
        const unsigned b = __shfl_xor_sync(VTQ_WARP, p, 1);
        const unsigned c = __shfl_xor_sync(VTQ_WARP, p, 2);
        const unsigned d = __shfl_xor_sync(VTQ_WARP, p, 3);
        if ((lane & 3) == 0) {
            const unsigned lo = p | b << 16, hi = c | d << 16;
            if constexpr (FORM == VtqActForm::SPLIT)
                a.q[lane / 4] = make_uint2(__byte_perm(lo, hi, 0x6420), __byte_perm(lo, hi, 0x7531));
            else a.q[lane / 4] = make_uint2(lo, hi);
            if (lane == 0) a.scale = scale;
        }
    }
}

template <VtqActForm FORM>
__global__ void k_vtq_pre_x(VtqAct* a, const int8_t* x, const float* xd, int n) {
    const int i = int(blockIdx.x) * 4 + threadIdx.x / 32;
    if (i < n) vtq_store_activation<FORM>(a, i, int(x[i * 32 + (threadIdx.x & 31)]), xd[i], i % VTQ_KU);
}

template <VtqActForm FORM>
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
    vtq_store_activation<FORM>(h, at, q, d16, a.fb0 + unit);
}

template <int HALF, VtqActForm FORM>
__device__ __forceinline__ float vtq_pre_term(const VtqWeights& w, const VtqAct& a, int stream, bool upper, float acc) {
    if constexpr (FORM == VtqActForm::SPLIT) return vtq_term<HALF>(w, a, stream, upper, acc);
    else {
        int sum = 0;
        const int at = (stream & 1) * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 word = w.q[HALF * 2 + k / 2], x = a.q[at + k];
            const int ww = int(k % 2 ? word.y : word.x);
            sum = __dp2a_lo(int(x.x), ww, sum);
            sum = __dp2a_hi(int(x.y), ww, sum);
        }
        if (upper && stream >= 2) sum = -sum;
        sum += __shfl_xor_sync(VTQ_WARP, sum, 8);
        sum += __shfl_xor_sync(VTQ_WARP, sum, 16);
        return fmaf(float(sum), w.scale * a.scale, acc);
    }
}

template <bool DOWN, int CAP, VtqActForm FORM, bool SHARED>
__global__ void __launch_bounds__(VTQ_THREADS, 2) k_vtq_window_pre(VtqArgs a, const VtqAct* rotated, VtqAct* h) {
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
            x[j] = SHARED ? local + j * nu : rotated + size_t(token(j0 + j)) * nu;
        }
        if constexpr (SHARED) {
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
            const VtqWeights w = vtq_unpack(code, books);
            const int u = (b0 + b) * 4 - first;
            #pragma unroll
            for (int j = 0; j < CAP; ++j) {
                if (j >= count) break;
                if (!DOWN || (u >= 0 && u < nu)) acc[j] = vtq_pre_term<0, FORM>(w, x[j][u], stream, false, acc[j]);
                if (!DOWN || (u + 1 >= 0 && u + 1 < nu)) acc[j] = vtq_pre_term<0, FORM>(w, x[j][u + 1], stream, true, acc[j]);
                if (!DOWN || (u + 2 >= 0 && u + 2 < nu)) acc[j] = vtq_pre_term<1, FORM>(w, x[j][u + 2], stream, false, acc[j]);
                if (!DOWN || (u + 3 >= 0 && u + 3 < nu)) acc[j] = vtq_pre_term<1, FORM>(w, x[j][u + 3], stream, true, acc[j]);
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
        if constexpr (!DOWN || SHARED) __syncthreads();
        if constexpr (!DOWN) {
            if (warp < count) {
                const size_t pick = job.out[j0 + warp];
                const int unit = blockIdx.x, col = unit * 32 + lane;
                const float g = gu[warp * 64 + lane], u = gu[warp * 64 + lane + 32];
                vtq_finish_h<FORM>(a, h, pick, unit, g, u);
                if (a.gu) {
                    a.gu[pick * 2 * a.ffs + col] = g;
                    a.gu[pick * 2 * a.ffs + a.ffs + col] = u;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void k_vtq_even_h(VtqArgs a, const float* gu, VtqAct* h) {
    const int ji = blockIdx.y;
    if (ji >= *a.njobs || !vtq_expert(a.w, a.jobs[ji].w)) return;
    const Job& job = a.jobs[ji];
    const int unit = blockIdx.x, col = unit * 32 + (threadIdx.x & 31);
    for (int j = threadIdx.x / 32; j < job.n; j += blockDim.x / 32) {
        const size_t pick = job.out[j];
        const float* g = gu + pick * 2 * a.ffs + col;
        vtq_finish_h<VtqActForm::EVEN>(a, h, pick, unit, g[0], g[a.ffs]);
    }
}

template <bool DOWN>
__global__ void __launch_bounds__(128) k_vtq_window_hmma(VtqArgs a, const VtqEven* x, float* gu) {
    using namespace nvcuda;
    const int ji = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    if (ji >= *a.njobs) return;
    const Job& job = a.jobs[ji];
    const auto* src = vtq_expert(a.w, job.w);
    if (!src) return;
    const int r0 = int(blockIdx.x) * 32, r = warp * 8 + lane % 8, stream = lane / 8;
    const int nu = DOWN ? a.ffs / 32 : VTQ_KU, first = DOWN ? a.fb0 : 0;
    const int b0 = vtq::dn_first(first), blocks = vtq::dn_count(first, first + nu);
    constexpr int LD = 80, CAP = 8;
    __shared__ VtqBook books[8];
    __shared__ __align__(32) __half wmat[32][LD], xmat[2][16][LD];
    __shared__ __align__(32) float dot[4][16 * 16];
    __shared__ int corr[2][32], parity[2][CAP];
    __shared__ float wd[32], xd[2][CAP];
    if (tid < 8) books[tid] = VTQ_BOOKS.bank[tid];
    __syncthreads();
    #pragma unroll 1
    for (int j0 = 0; j0 < job.n; j0 += CAP) {
        const int n = min(job.n - j0, CAP);
        float total[2] = {};
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            const VtqWeights w = vtq_unpack(vtq_load(vtq_tile<DOWN>(src, (r0 + r) / 8, b), stream, lane % 8), books);
            if (stream == 0) wd[r] = w.scale;
            #pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const int u = (b0 + b) * 4 + 2 * half - first;
                int s = 0;
                #pragma unroll
                for (int word = 0; word < 4; ++word) {
                    const uint2 q = w.q[half * 2 + word / 2];
                    const unsigned v = word % 2 ? q.y : q.x;
                    s = __dp4a(int(v), 0x01010101, s);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        wmat[r][stream * 16 + word * 4 + k] = __float2half_rn(float(int8_t(v >> (k * 8))));
                }
                int hi = stream >= 2 ? -s : s;
                s += __shfl_xor_sync(VTQ_WARP, s, 8);
                hi += __shfl_xor_sync(VTQ_WARP, hi, 8);
                s += __shfl_xor_sync(VTQ_WARP, s, 16);
                hi += __shfl_xor_sync(VTQ_WARP, hi, 16);
                if (stream == 0) corr[0][r] = s, corr[1][r] = hi;
                for (int i = tid; i < 2 * 16 * 64; i += 128) {
                    const int term = i / (16 * 64), t = (i / 64) % 16, col = i % 64;
                    __half v = __float2half_rn(0.f);
                    if (t < n && unsigned(u + term) < unsigned(nu)) {
                        const int row = DOWN ? job.out[j0 + t] : job.y[j0 + t];
                        const VtqEven& act = x[size_t(row) * nu + u + term];
                        v = act.q[col % 32];
                        if (term && col >= 32) v = __hneg(v);
                        if (col == 0) parity[term][t] = act.parity, xd[term][t] = act.scale;
                    }
                    xmat[term][t][col] = v;
                }
                __syncthreads();
                const int term = warp / 2, rg = warp & 1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.f);
                #pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> m;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> z;
                    wmma::load_matrix_sync(m, &wmat[rg * 16][k], LD);
                    wmma::load_matrix_sync(z, &xmat[term][0][k], LD);
                    wmma::mma_sync(acc, m, z, acc);
                }
                wmma::store_matrix_sync(dot[warp], acc, 16, wmma::mem_col_major);
                __syncthreads();
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int index = tid + i * 128, t = index / 32, rr = index % 32;
                    if (t >= n) continue;
                    #pragma unroll
                    for (int d = 0; d < 2; ++d)
                        if (unsigned(u + d) < unsigned(nu)) {
                            const int sum = int(dot[d * 2 + rr / 16][t * 16 + rr % 16]) + parity[d][t] * corr[d][rr];
                            total[i] = fmaf(float(sum), wd[rr] * xd[d][t], total[i]);
                        }
                }
                __syncthreads();
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int index = tid + i * 128, t = index / 32, row = r0 + index % 32;
            if (t >= n) continue;
            const size_t pick = job.out[j0 + t];
            if constexpr (DOWN) a.out[pick * a.os + row] = total[i];
            else {
                const size_t at = pick * 2 * a.ffs + row;
                gu[at] = total[i];
                if (a.gu) a.gu[at] = total[i];
            }
        }
    }
}
