// A bulk read's expert jobs of few rows (FNX_DS41_SHORT_JOBS; included by ds41_bulk_kernels.cu behind its tiles, inside its anonymous namespace): k_moe_mma's sums (moe_mma.cuh), bit for bit, for up
// to 8 x TILES of a job's rows. The idea is Astra's (C4, 2026-12-24).
//
// k_moe_mma has two warps for 32 output rows of such a job, one for the even stripes of 16 columns and one for the odd, and each works out 32 rows x 32 tokens, of which zeros fill up what is not
// there: 32 tensor-core instructions for each 64 columns, for one token as for 32. Here a quad-pair has 8 rows of its own and the same 8 tokens as the other three: 8 instructions for up to 8
// tokens, 16 for up to 16. A sum still takes its columns in the same order, in the same two parts, and adds the second to the first at the end.
//
// Loads: the rows of a tile lie 144 bytes apart, so eight in a row meet all eight groups of banks and the ninth begins again. Quad-pairs side by side would ask for rows 0-3 and 8-11, the same four:
// every other one takes its tile's rows in the order 4-7, 0-3, and its sums go back to where they belong. All quad-pairs ask for the same tokens at the same addresses, which one access serves.
template <int TILES> constexpr int SHORT_TOKENS = 8 * TILES;
template <int TILES> constexpr size_t short_smem() {
    return std::max(sizeof(__half) * (MM_BM + SHORT_TOKENS<TILES>) * MM_LD, 2 * SHORT_TOKENS<TILES> * MM_SLD<MM_BM> * sizeof(float));
}
// STEPS: how many steps of 64 columns are fetched together. With one, a block asks for 32 bytes of each of its 64 rows and comes back for the next 32 a step later; with four for a line of 128 at once
template <int TYPE, int TILES, int STEPS = 1>
__global__ void __launch_bounds__(MM_THREADS) k_moe_short(MoeW w, const BigJob* __restrict__ jobs, const __half* __restrict__ x, int ldx, float* __restrict__ out) {
    constexpr int TOK = SHORT_TOKENS<TILES>, SLD = MM_SLD<MM_BM>;
    static_assert(MM_BM == 64 && MM_PASS == MM_BM && MM_THREADS == 128 && MM_KC == 64 && TOK * (MM_KC / 8) <= MM_THREADS, "two warps for 32 rows, a pass of the threads for the weights' tile, and one for the tokens'");
    __shared__ int y[TOK], place[TOK];
    __shared__ int job[2];
    extern __shared__ __align__(32) __half smem[];   // the weights' tile, then the tokens'
    __half* sw = smem;
    __half* sx = smem + MM_BM * MM_LD;
    const BigJob* jb = jobs + blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row0 = blockIdx.x * MM_BM;
    if (tid < TOK) y[tid] = jb->y[tid], place[tid] = jb->out[tid];
    if (tid == TOK) job[0] = jb->w, job[1] = jb->n;
    __syncthreads();
    const int n = job[1];
    const int rg = warp & 1, tg = warp >> 1, q = lane >> 2 & 3, rl = (lane & 3) + (lane >> 4 & 1) * 4, turn = (q & 1) << 2;
    const __half* arow = sw + (rg * 32 + q * 8 + (rl ^ turn)) * MM_LD;
    const __half* bcol = sx + rl * MM_LD;   // + 8 MM_LD for the second tile of tokens
    float acc[TILES][8];
#pragma unroll
    for (int t = 0; t < TILES; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] = 0.f;
    const char* we = moe_expert(w, job[0]);
    // the tokens' tile, a thread eight columns of a row: zeros where the job has no row
    const int xr = tid / (MM_KC / 8), xc = tid % (MM_KC / 8) * 8;
    const bool mine = xr < TOK;
    const __half* from = mine && xr < n ? x + (size_t) y[xr] * ldx + xc : nullptr;
    MmTile<TYPE> wt[STEPS];
    uint4 xv[STEPS];
    const auto fetch = [&](int first) {   // the steps from column `first` on; past the matrix nothing is asked for
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            const int k0 = first + s * MM_KC, kc = min(MM_KC, w.ncols - k0);
            wt[s].fetch(we, w.row_a, w.nrows, row0, k0, kc);
            xv[s] = make_uint4(0, 0, 0, 0);
            if (from && xc < kc) xv[s] = *reinterpret_cast<const uint4*>(from + k0);
        }
    };
    fetch(0);
    for (int first = 0; first < w.ncols; first += STEPS * MM_KC)
#pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        const int k0 = first + s * MM_KC, kc = min(MM_KC, w.ncols - k0);
        if (STEPS > 1 && kc <= 0) break;
        wt[s].put(k0, kc, sw);
        if (mine && xc < kc) *reinterpret_cast<uint4*>(sx + xr * MM_LD + xc) = xv[s];
        __syncthreads();
        if (s == STEPS - 1 && k0 + MM_KC < w.ncols) fetch(k0 + MM_KC);
#pragma unroll
        for (int i = 0; i < MM_KC / 32; ++i) {
            const int kt = tg + 2 * i, kk = kt * 16;
            if (kt >= kc / 16) break;
            uint4 a[2], b[TILES][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) a[h] = *reinterpret_cast<const uint4*>(arow + kk + h * 8);
#pragma unroll
            for (int t = 0; t < TILES; ++t)
#pragma unroll
                for (int h = 0; h < 2; ++h) b[t][h] = *reinterpret_cast<const uint4*>(bcol + t * 8 * MM_LD + kk + h * 8);
#pragma unroll
            for (int k4 = 0; k4 < 4; ++k4)
#pragma unroll
                for (int t = 0; t < TILES; ++t) {
                    const uint4 &A = a[k4 >> 1], &B = b[t][k4 >> 1];
                    mma_884(acc[t], k4 & 1 ? A.z : A.x, k4 & 1 ? A.w : A.y, k4 & 1 ? B.z : B.x, k4 & 1 ? B.w : B.y);
                }
        }
        __syncthreads();
    }
    // the two parts of the sums over the tiles, [part][token][row]; a lane's places in an 8 x 8 tile are k_moe_mma's
    float* so = reinterpret_cast<float*>(smem);
    const int r0 = (lane & 1) + (lane >> 4 & 1) * 4, cb = lane & 2;
#pragma unroll
    for (int t = 0; t < TILES; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            so[(tg * TOK + t * 8 + cb + (j & 1) + (j >> 2 & 1) * 4) * SLD + rg * 32 + q * 8 + ((r0 + (j >> 1 & 1) * 2) ^ turn)] = acc[t][j];
    __syncthreads();
    for (int e = tid; e < n * MM_BM; e += MM_THREADS) {
        const int j = e / MM_BM, r = e % MM_BM, row = row0 + r;
        if (row < w.nrows) out[(size_t) place[j] * w.nrows + row] = so[j * SLD + r] + so[(TOK + j) * SLD + r];
    }
}
