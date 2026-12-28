// Bulk candidates share the original-coordinate, once-rounded fp16 weights.
constexpr int WIDE_BULK_ROWS = 32, WIDE_BULK_THREADS = 256, WIDE_BULK_LD = 144, WIDE_TOKEN_LD = 48;

// Sixteen lanes cooperate on a row. The preceding base word determines
// the incoming state, so each lane can decode its four values directly.
template <int HALF>
__device__ __forceinline__ void vtq_decode_four(const VtqStream& src, const VtqBook* books, int lane,
                                               __half* dst, int col0, int cols) {
    const unsigned cur = HALF ? src.base.y : src.base.x;
    const int step = (lane / 2) & 1;
    const unsigned prev = step ? cur : HALF ? src.base.x >> 16 : 0;
    int state = (prev >> 1 & 1u) | (prev >> 2 & 2u);
    const unsigned word = cur >> (16 * step);
    const uint2 decoded = vtq_step(word, src.high >> (HALF * 8 + 4 * step), state, books);
    const unsigned q = (lane & 1) ? decoded.y : decoded.x;
    const int v0 = int(int8_t(q)), v1 = int(int8_t(q >> 8)), v2 = int(int8_t(q >> 16)), v3 = int(int8_t(q >> 24));
    int v[] = {v0 + v1 + v2 + v3, v0 - v1 + v2 - v3, v0 + v1 - v2 - v3, v0 - v1 - v2 + v3};
    #pragma unroll
    for (int s = 1; s < 16; s *= 2) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int other = __shfl_xor_sync(VTQ_WARP, v[k], s);
            v[k] = other + ((lane & s) ? -v[k] : v[k]);
        }
    }
    const float d = vtq::unit_scale(src.scale);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = lane * 4 + k, col = col0 + HALF * 64 + i;
        if (unsigned(col) < unsigned(cols)) dst[col] = __float2half_rn(float(vtq::negative(i) ? -v[k] : v[k]) * d);
    }
}

struct VtqBulkGroup {
    int expert, job, tokens;  // all jobs except the last have PF_JOB tokens
};

__global__ void k_vtq_group_jobs(const BigJob* src, const int* njobs, int first, int count, bool gathered,
                                 const char* const* ep, BigJob* dst, int* live, unsigned* active) {
    const int i = blockIdx.x;
    if (i >= *njobs) return;
    const int expert = src[i].w;
    if (expert < first || expert >= first + count || (gathered && !ep[expert])) return;
    __shared__ int at;
    if (threadIdx.x == 0) {
        at = atomicAdd(live, 1);
        atomicOr(active, 1u << (expert - first));
        dst[at].w = expert - first;
    }
    __syncthreads();
    if (threadIdx.x == 0) dst[at].n = src[i].n;
    if (threadIdx.x < fnx::PF_JOB) {
        dst[at].y[threadIdx.x] = src[i].y[threadIdx.x];
        dst[at].out[threadIdx.x] = src[i].out[threadIdx.x];
    }
}

template <bool DOWN>
__global__ void k_vtq_predecode(bulk::Experts w, int first, const unsigned* active, __half* out) {
    const int slot = blockIdx.z, b = blockIdx.y;
    if (!(*active & (1u << slot))) return;
    const uint8_t* src = vtq_expert({w.base, w.stride, w.ep}, first + slot);
    if (!src) return;
    const int tid = threadIdx.x, lane = tid & 15, row = int(blockIdx.x) * 8 + tid / 16;
    const int block = (DOWN ? vtq::dn_first(w.fb0) : 0) + b;
    const int col0 = block * 128 - (DOWN ? w.fb0 * 32 : 0);
    __shared__ VtqBook books[8];
    if (tid < 8) books[tid] = VTQ_BOOKS.bank[tid];
    const VtqStream code = vtq_load(src + (DOWN ? vtq::dn_tile(b, row / 8, w.rows) : vtq::gu_tile(row / 8, b, N)), lane / 4, row % 8);
    __syncthreads();
    __half* dst = out + (size_t(slot) * w.rows + row) * w.cols;
    vtq_decode_four<0>(code, books, lane, dst, col0, w.cols);
    vtq_decode_four<1>(code, books, lane, dst, col0, w.cols);
}

template <bool DOWN, int TOKENS>
__global__ void __launch_bounds__(WIDE_BULK_THREADS) k_vtq_bulk_wide(
    bulk::Experts w, const BigJob* jobs, const VtqBulkGroup* groups, const __half* x, float* out) {
    using namespace nvcuda;
    const VtqBulkGroup group = groups[blockIdx.y];
    const uint8_t* src = vtq_expert({w.base, w.stride, w.ep}, group.expert);
    if (!src) return;
    const int start = int(blockIdx.z) * TOKENS;
    if (start >= group.tokens) return;
    const int n = min(TOKENS, group.tokens - start);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31, dlane = tid & 15;
    const int row0 = int(blockIdx.x) * WIDE_BULK_ROWS;
    const int first = DOWN ? w.fb0 : 0;
    const int b0 = vtq::dn_first(first), blocks = vtq::dn_count(first, first + w.cols / 32);
    constexpr int NT = TOKENS / 64;
    const int rg = warp & 1, t0 = warp / 2 * NT;
    __shared__ VtqBook books[8];
    __shared__ int y[TOKENS], o[TOKENS];
    __shared__ __align__(32) __half sw[WIDE_BULK_ROWS][WIDE_BULK_LD];
    __shared__ __align__(32) __half sx[TOKENS][WIDE_TOKEN_LD];
    __shared__ __align__(32) float sums[8][16 * 16];
    if (tid < 8) books[tid] = VTQ_BOOKS.bank[tid];
    if (tid < n) {
        const int token = start + tid;
        const BigJob& j = jobs[group.job + token / fnx::PF_JOB];
        y[tid] = j.y[token % fnx::PF_JOB];
        o[tid] = j.out[token % fnx::PF_JOB];
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) wmma::fill_fragment(acc[t], 0.f);
    __syncthreads();
    #pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        const int col0 = (b0 + b) * 128 - first * 32;
        // Activation padding masks the unused columns. The decoded tile
        // itself is a full disk block shared by all of the CTA's tokens.
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = tid / 16 + j * 16, row = row0 + r;
            if (row < w.rows) {
                const size_t pos = DOWN ? vtq::dn_tile(b, row / 8, w.rows) : vtq::gu_tile(row / 8, b, N);
                const auto code = vtq_load(src + pos, dlane / 4, row % 8);
                vtq_decode_four<0>(code, books, dlane, sw[r], 0, 128);
                vtq_decode_four<1>(code, books, dlane, sw[r], 0, 128);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) sw[r][dlane * 8 + k] = __float2half_rn(0.f);
            }
        }
        #pragma unroll 1
        for (int k = 0; k < 128; k += 32) {
            const int nt = ((n + 15) / 16) * 16;
            for (int i = tid; i < nt * 32; i += WIDE_BULK_THREADS) {
                const int t = i / 32, c = i % 32, from = col0 + k + c;
                sx[t][c] = t < n && unsigned(from) < unsigned(w.cols) ? x[size_t(y[t]) * w.cols + from] : __float2half_rn(0.f);
            }
            __syncthreads();
            if (unsigned(col0 + k) < unsigned(w.cols) && t0 * 16 < n) {
                #pragma unroll
                for (int p = 0; p < 32; p += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                    wmma::load_matrix_sync(a, &sw[rg * 16][k + p], WIDE_BULK_LD);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if ((t0 + t) * 16 >= n) break;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> z;
                        wmma::load_matrix_sync(z, &sx[(t0 + t) * 16][p], WIDE_TOKEN_LD);
                        wmma::mma_sync(acc[t], a, z, acc[t]);
                    }
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if ((t0 + t) * 16 >= n) break;
        wmma::store_matrix_sync(sums[warp], acc[t], 16, wmma::mem_col_major);
        __syncwarp();
        for (int i = lane; i < 16 * 16; i += 32) {
            const int token = (t0 + t) * 16 + i / 16, r = row0 + rg * 16 + i % 16;
            if (token < n && r < w.rows) out[size_t(o[token]) * w.rows + r] = sums[warp][i];
        }
        __syncwarp();
    }
}
