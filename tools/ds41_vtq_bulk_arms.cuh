// Trial only. Dense scratch holds d times the rotated lattice, once rounded
// to fp16. Activations hold H64(D*x)/16 with zeros outside the logical slice.
__global__ void k_vtq_rotate_bulk_x(const __half* x, int tokens, int cols, int fb0, int blocks, __half* out) {
    const int i = int(blockIdx.x) * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const int nt = blocks * 2;
    if (i >= tokens * nt) return;
    const int row = i / nt, half = i % nt;
    const int col = vtq::dn_first(fb0) * 128 - fb0 * 32 + half * 64 + lane;
    const __half* src = x + size_t(row) * cols;
    float a = unsigned(col) < unsigned(cols) ? __half2float(src[col]) : 0.f;
    float b = unsigned(col + 32) < unsigned(cols) ? __half2float(src[col + 32]) : 0.f;
    if (vtq::negative(lane)) a = -a;
    if (vtq::negative(lane + 32)) b = -b;
    #pragma unroll
    for (int stripe = 1; stripe < 32; stripe *= 2) {
        const float oa = __shfl_xor_sync(VTQ_WARP, a, stripe), ob = __shfl_xor_sync(VTQ_WARP, b, stripe);
        a = oa + ((lane & stripe) ? -a : a);
        b = ob + ((lane & stripe) ? -b : b);
    }
    out[size_t(i) * 64 + lane] = __float2half_rn((a + b) * 0.0625f);
    out[size_t(i) * 64 + 32 + lane] = __float2half_rn((a - b) * 0.0625f);
}

__device__ __forceinline__ uint2 vtq_lattice_f16(unsigned q, __half2 d, __half2 bias) {
    // Half words 0x64xx hold 1024 plus an unsigned byte exactly.
    q ^= 0x80808080u;
    const unsigned a = __byte_perm(q, 0x64646464u, 0x4140), b = __byte_perm(q, 0x64646464u, 0x4342);
    const __half2 lo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a), bias), d);
    const __half2 hi = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b), bias), d);
    return make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
}

template <bool DOWN>
__global__ void k_vtq_lattice(bulk::Experts w, bulk::VtqBulkBatch batch, const unsigned* active, __half* out) {
    const int slot = blockIdx.z, b = blockIdx.y;
    if (!(*active & (1u << slot))) return;
    const auto* src = vtq_expert({w.base, w.stride, w.ep}, batch.expert[slot]);
    if (!src) return;
    const int tid = threadIdx.x, lane = tid & 31, row = int(blockIdx.x) * 32 + tid / 32 * 8 + lane % 8;
    const int stream = lane / 8, cols = int(gridDim.y) * 128;
    const size_t offset = DOWN ? vtq::dn_tile(b, row / 8, w.rows) : vtq::gu_tile(row / 8, b, N);
    __shared__ VtqBook books[8];
    if (tid < 8) books[tid] = VTQ_BOOKS.bank[tid];
    __syncthreads();
    if (row >= w.rows) return;
    const VtqStream v = vtq_load(src + offset, stream, row % 8);
    const auto weights = vtq_unpack_fast(v, books);
    const __half2 d = __half2half2(__ushort_as_half(v.scale)), bias = __float2half2_rn(1152.f);
    auto* dst = reinterpret_cast<uint2*>(out + (size_t(slot) * w.rows + row) * cols + b * 128 + stream * 16);
    #pragma unroll
    for (int code = 0; code < 4; ++code) {
        const int at = code / 2 * 16 + code % 2 * 2;
        dst[at] = vtq_lattice_f16(weights.q[code].x, d, bias);
        dst[at + 1] = vtq_lattice_f16(weights.q[code].y, d, bias);
    }
}
