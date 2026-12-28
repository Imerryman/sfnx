// Once-rounded weight staging for groups of up to four experts.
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

__global__ void k_vtq_group_jobs(const BigJob* src, const int* njobs, bulk::VtqBulkBatch batch,
                                 const char* const* ep, BigJob* dst, int* live, unsigned* active) {
    const int i = blockIdx.x;
    if (njobs && i >= *njobs) return;
    const int expert = src[i].w;
    int slot = 0;
    while (slot < batch.count && batch.expert[slot] != expert) ++slot;
    if (slot == batch.count || (ep && !ep[expert])) return;
    __shared__ int at;
    if (threadIdx.x == 0) {
        at = atomicAdd(live, 1);
        atomicOr(active, 1u << slot);
        dst[at].w = slot;
    }
    __syncthreads();
    if (threadIdx.x == 0) dst[at].n = src[i].n;
    if (threadIdx.x < fnx::PF_JOB) {
        dst[at].y[threadIdx.x] = src[i].y[threadIdx.x];
        dst[at].out[threadIdx.x] = src[i].out[threadIdx.x];
    }
}

template <bool DOWN>
__global__ void k_vtq_predecode(bulk::Experts w, bulk::VtqBulkBatch batch, const unsigned* active, __half* out) {
    const int slot = blockIdx.z, b = blockIdx.y;
    if (!(*active & (1u << slot))) return;
    const uint8_t* src = vtq_expert({w.base, w.stride, w.ep}, batch.expert[slot]);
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
