// qsa_split_test: QSA's selection across the cards (src/qsa.cuh: each card scores its own blocks, the cards swap their
// QSA_TOP-highest lists and merge them; the prompt path gathers every card's keys onto every card) against the
// single-card selection it replaces (31998ee's kernels, kept below as the reference, every key on every card): every
// card's n_cells and cells must match exactly. Rows are built to tie (every score zero; a run of equal keys across the
// threshold, with and without higher keys above it), to sit just past QSA_TOP visible blocks (each card sends all its
// blocks) and far past it (each card selects), at every tail, one sequence's rows and lanes at their own positions on
// their own page tables, both exchange sets (attention layers and the draft layer), and the prompt path. The NCARD cards
// are simulated on one GPU: their buffers and "peer" pointers all on device 0. Exit 0 when every case matches. Needs one
// sm_70 GPU. The settings FNX_QSA_PICK=1 (qsa_pick.cuh) and FNX_QSA_SPLIT=1 (a prompt's rows dealt to the cards) have to
// pass it too. With "time" what a card's part takes, by depth,
// is said at the end: a decode window's rows (its own blocks' scores and its list; the lists' merge) and a prompt's 1,024.
//
//   bin/qsa_split_test [seed [time]]
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../src/kernels.hpp"
#include "../src/modules.hpp"

using namespace fnx;

namespace {

constexpr int QSA_POOL = 4, QSA_TOP = QSA_TOP_K / QSA_POOL, QSA_DIM = QSA_KEY;
constexpr int QSA_MAXSEL = QSA_TOP * QSA_POOL + QSA_POOL - 1;
constexpr int QSA_SEL_THREADS = 1024;

// 31998ee's layout: every card held every block's key, 48 a page
__device__ __forceinline__ size_t old_kvp_block(const KvPages& g, int b) {
    return (size_t) g.pt[b / KVP_BLOCKS] * g.page + (size_t) (b % KVP_BLOCKS) * 128;
}

// scores[t][j] for the visible blocks j of rows with more than QSA_TOP of them: a thread per block
__global__ void __launch_bounds__(256) ref_k_idx_score(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                   float* __restrict__ scores, int max_pools, const int* pos0p, LaneRows lr) {
    const int t = blockIdx.y, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    g = row_pages(g, lr, t);
    __shared__ float qs[QSA_HEADS * QSA_DIM];
    for (int k = threadIdx.x; k < QSA_HEADS * QSA_DIM; k += blockDim.x) qs[k] = q[(size_t) t * QSA_HEADS * QSA_DIM + k];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nv) return;
    const uint4* kr = reinterpret_cast<const uint4*>(pooled + old_kvp_block(g, j));
    float d[QSA_HEADS] = {};
#pragma unroll 4
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        const uint4 u = kr[c];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const int dim = c * 8 + 2 * k;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) d[h] = fmaf(qs[h * QSA_DIM + dim], kv.x, fmaf(qs[h * QSA_DIM + dim + 1], kv.y, d[h]));
        }
    }
    const float w = rsqrtf((float) QSA_DIM);
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(d[h], 0.f) * w;
    scores[(size_t) t * max_pools + j] = s;
}

// the same for a prompt's rows on the tensor cores: a block takes 16 rows (their 4 heads: 64 rows of q, in f16 high and
// low halves) against 64 blocks' keys (f16 already), f32 accumulation; each key is read once per 16 rows instead of once
// per row. Columns past a row's visible blocks get scores too (the select reads only the visible ones)
constexpr int QSC_ROWS = 16, QSC_KEYS = 64, QSC_LD = QSA_DIM + 8, QSC_SLD = 16 + 4;
__global__ void __launch_bounds__(256) ref_k_idx_score_tc(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                      float* __restrict__ scores, int max_pools, const int* pos0p, int T) {
    using namespace nvcuda;
    const int t0 = blockIdx.y * QSC_ROWS, j0 = blockIdx.x * QSC_KEYS, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tl = min(T, t0 + QSC_ROWS) - 1;   // the block's last row sees the most blocks
    const int nv_max = (*pos0p + tl + 1) / QSA_POOL;
    if (nv_max <= QSA_TOP || j0 >= nv_max) return;
    __shared__ __align__(32) __half qh[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) __half ql[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) float st[8][16][QSC_SLD];
    for (int e = tid; e < QSC_ROWS * QSA_HEADS * QSA_DIM; e += 256) {
        const int r = e / QSA_DIM, d = e % QSA_DIM;
        const float x = t0 + r / QSA_HEADS < T ? q[(size_t) t0 * QSA_HEADS * QSA_DIM + e] : 0.f;
        const __half h = __float2half_rn(x);
        qh[r][d] = h;
        ql[r][d] = __float2half_rn(x - __half2float(h));
    }
    __syncthreads();
    const float w = rsqrtf((float) QSA_DIM);
    // 16 output tiles (4 of rows x 4 of keys); warp w takes row tile w / 2, key tiles 2 (w % 2) and 2 (w % 2) + 1
    const int rt = warp / 2;
    for (int kk = 0; kk < 2; ++kk) {
        const int kt = (warp % 2) * 2 + kk, jt = j0 + kt * 16;
        if (jt >= nv_max) break;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
        wmma::fill_fragment(fs, 0.f);
#pragma unroll
        for (int d0 = 0; d0 < QSA_DIM; d0 += 16) {
            wmma::load_matrix_sync(fb, pooled + old_kvp_block(g, jt) + d0, QSA_DIM);   // 16 blocks never cross a page (48)
            wmma::load_matrix_sync(fa, &qh[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
            wmma::load_matrix_sync(fa, &ql[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
        }
        wmma::store_matrix_sync(&st[warp][0][0], fs, QSC_SLD, wmma::mem_row_major);
        __syncwarp();
        // the tile's 4 rows x 16 keys: the heads' relus summed in k_idx_score's order
        for (int e = lane; e < 4 * 16; e += 32) {
            const int r = e / 16, c = e % 16, t = t0 + rt * 4 + r, j = jt + c;
            if (t >= T || j >= max_pools) continue;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(st[warp][r * QSA_HEADS + h][c], 0.f) * w;
            scores[(size_t) t * max_pools + j] = s;
        }
        __syncwarp();
    }
}

// row t's attended positions on this card (block j owned by card kv_card(j)), as local indices kv_local_block(j) * 4 + p % 4, ascending,
// into cells[t] (n_cells[t] of them), or n_cells[t] = -1 when every visible block is kept (dense). A block per row: a radix select of the QSA_TOP-th highest score (scores >= 0: their bits
// order as unsigned), then the blocks above it and the first ties by index, in index order, then the tail.
__global__ void __launch_bounds__(QSA_SEL_THREADS) ref_k_idx_select(const float* __restrict__ scores, int* __restrict__ cells,
                                                                int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                int card, LaneRows lr) {
    const int t = blockIdx.x, tid = threadIdx.x, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = QSA_TOP;   // find the want-th largest among keys matching prefix on mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0;
        __syncthreads();
        // a warp's keys of one bin counted with one atomic (scores share their high bits: per key, the first pass's
        // atomics all hit two or three bins and queue)
        for (int j0 = 0; j0 < nv; j0 += QSA_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < nv ? key[j] : 0u;
            const bool in = j < nv && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & 255u : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
        }
        __syncthreads();
        if (tid < 32) {   // the highest bin b > 0 where the count from 255 down reaches want, else 0; acc: the count above b
            const int lane = tid, hi = 255 - 8 * lane;   // lane l: bins hi .. hi - 7
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;   // inclusive scan over the lanes (higher bins first), then exclusive
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want) {
                        b = bb;
                        break;
                    }
                    acc += hist[bb];
                }
                prefix_s = prefix | ((unsigned) b << shift);
                want_s = want - acc;
            }
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix: the threshold key; `want` ties at it are kept (the first by index). Contiguous chunks per thread
    const unsigned thr = prefix;
    const int chunk = (nv + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        n_gt += k > thr;
        n_eq += k == thr;
    }
    __shared__ int s_gt[QSA_SEL_THREADS], s_eq[QSA_SEL_THREADS];
    s_gt[tid] = n_gt;
    s_eq[tid] = n_eq;
    __syncthreads();
    // exclusive scans (Hillis-Steele over the block)
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0, e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        s_eq[tid] += e;
        __syncthreads();
    }
    // which blocks of the chunk are taken (ties: the first `want` by index), then how many of them this card owns
    const int eq_start = s_eq[tid] - n_eq;
    int own = 0;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            own += take && kv_card(j) == card;
        }
    }
    __syncthreads();
    s_gt[tid] = own;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        __syncthreads();
    }
    int out = s_gt[tid] - own;   // owned selected blocks before this chunk
    int* row = cells + (size_t) t * QSA_MAXSEL;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            if (take && kv_card(j) == card) {
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
                ++out;
            }
        }
    }
    if (tid == QSA_SEL_THREADS - 1) {   // the last chunk's thread: `out` is the card's selected-block count
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
    }
}


void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_split_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)), "cudaMalloc");
    ck(cudaMemset(p, 0, std::max<size_t>(1, n) * sizeof(T)), "cudaMemset");
    return p;
}
template <class T>
void put(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "to device"); }
template <class T>
std::vector<T> get(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "to host");
    return h;
}

constexpr int LANES = 3;
constexpr int OWN = KVP_BLOCKS / NCARD;   // keys a page on a card

// a model of the K/V pool's keys: LANES sequences of MP blocks each on shuffled pages, every key in the old layout
// (one copy) and each card's own in the new
struct Pool {
    int MP = 0, pages = 0;
    std::vector<int> pt_h;                 // [LANES][pages]
    int* pt = nullptr;                     // device, same
    __half* old_keys = nullptr;            // [LANES * pages][48][128]
    __half* own[NCARD] = {};               // [LANES * pages][OWN][128]
    std::vector<__half> keys_h;            // [LANES][MP][128]
    void make(int mp, std::mt19937& rng) {
        MP = mp;
        pages = MP / KVP_BLOCKS + 2;
        pt_h.resize((size_t) LANES * pages);
        for (int l = 0; l < LANES; ++l) {
            std::vector<int> perm(pages);
            std::iota(perm.begin(), perm.end(), l * pages);
            std::shuffle(perm.begin(), perm.end(), rng);
            std::copy(perm.begin(), perm.end(), pt_h.begin() + (size_t) l * pages);
        }
        pt = dev<int>(pt_h.size());
        put(pt, pt_h);
        old_keys = dev<__half>((size_t) LANES * pages * KVP_BLOCKS * 128);
        for (int c = 0; c < NCARD; ++c) own[c] = dev<__half>((size_t) LANES * pages * OWN * 128);
        keys_h.assign((size_t) LANES * MP * 128, __float2half(0.f));
    }
    __half& key(int l, int j, int d) { return keys_h[((size_t) l * MP + j) * 128 + d]; }
    void upload() {   // keys_h into both layouts
        std::vector<__half> o((size_t) LANES * pages * KVP_BLOCKS * 128, __float2half(0.f));
        std::vector<std::vector<__half>> w(NCARD, std::vector<__half>((size_t) LANES * pages * OWN * 128, __float2half(0.f)));
        for (int l = 0; l < LANES; ++l)
            for (int j = 0; j < MP; ++j) {
                const int phys = pt_h[(size_t) l * pages + j / KVP_BLOCKS], c = j % NCARD;
                for (int d = 0; d < 128; ++d) {
                    o[((size_t) phys * KVP_BLOCKS + j % KVP_BLOCKS) * 128 + d] = key(l, j, d);
                    w[(size_t) c][((size_t) phys * OWN + (j % KVP_BLOCKS) / NCARD) * 128 + d] = key(l, j, d);
                }
            }
        put(old_keys, o);
        for (int c = 0; c < NCARD; ++c) put(own[c], w[(size_t) c]);
    }
    KvPages old_pages(int lane) const { KvPages g; g.pt = pt + (size_t) lane * pages; g.page = (size_t) KVP_BLOCKS * 128; return g; }
    KvPages own_pages(int lane) const { KvPages g; g.pt = pt + (size_t) lane * pages; g.page = (size_t) OWN * 128; return g; }
};

struct Cards {
    QsaX qx[NCARD];
    float* ls[NCARD] = {};
    int *cells[NCARD] = {}, *ncells[NCARD] = {};
    float* pf_scores[NCARD] = {};
    cudaStream_t st[NCARD] = {};
    unsigned* err = nullptr;
    void make(int MP, int rows) {
        err = dev<unsigned>(1);
        for (int c = 0; c < NCARD; ++c) {
            QsaX& x = qx[c];
            x.card = c;
            x.in = dev<unsigned long long>(qsax_in_words());
            x.flags = dev<unsigned>(qsax_flag_words());
            x.own = dev<unsigned long long>(qsax_own_words());
            x.keys = dev<uint16_t>(qsax_keys_halves(MP));
            x.gflags = dev<unsigned>(NCARD);
            x.gcount = dev<unsigned>(1);
            x.err = err;
            ls[c] = dev<float>((size_t) MAXT * qsa_own_ld(MP));
            cells[c] = dev<int>((size_t) rows * QSA_MAXSEL);
            ncells[c] = dev<int>(rows);
            pf_scores[c] = dev<float>((size_t) rows * MP);
            ck(cudaStreamCreateWithFlags(&st[c], cudaStreamNonBlocking), "stream");
        }
        for (int c = 0; c < NCARD; ++c)
            for (int k = 0; k < NCARD; ++k) {
                qx[c].peer_in[k] = qx[k].in;
                qx[c].peer_flags[k] = qx[k].flags;
                qx[c].peer_keys[k] = qx[k].keys;
                qx[c].peer_gflags[k] = qx[k].gflags;
            }
    }
};

struct Case {
    std::string name;
    int T = 1;
    bool lanes = false;          // rows at their own lanes' positions (LaneRows), else one sequence's rows at pos0 + t
    int pos0 = 0;                // one sequence's
    std::vector<int> lane, pos;  // lanes': per row
    int call = 131;              // 128: the draft layer's (the other exchange set)
    bool prompt = false;         // the prompt path (gather + tensor-core scores), one sequence's rows
    int ahead = 0;               // 1: the blocks that were full before came with the chunk before this one (qsa_gather_send's `from`); 2: and one card's forgotten, which has to show
    bool lacks() const { return ahead == 2; }
};

int g_fail = 0, g_cases = 0;
unsigned g_tag = 1;

bool compare(const Case& cs, int card, const std::vector<int>& nr, const std::vector<int>& cr, const std::vector<int>& nn,
             const std::vector<int>& cn) {
    for (int t = 0; t < cs.T; ++t) {
        if (nr[(size_t) t] != nn[(size_t) t]) {
            if (!cs.lacks()) std::printf("FAIL %s: card %d row %d: n_cells %d, want %d\n", cs.name.c_str(), card, t, nn[(size_t) t], nr[(size_t) t]);
            return false;
        }
        for (int i = 0; i < nr[(size_t) t]; ++i)
            if (cr[(size_t) t * QSA_MAXSEL + i] != cn[(size_t) t * QSA_MAXSEL + i]) {
                if (!cs.lacks()) std::printf("FAIL %s: card %d row %d: cell %d is %d, want %d\n", cs.name.c_str(), card, t, i,
                            cn[(size_t) t * QSA_MAXSEL + i], cr[(size_t) t * QSA_MAXSEL + i]);
                return false;
            }
    }
    return true;
}

void run_case(const Case& cs, const Pool& P, Cards& C, const std::vector<float>& q_h) {
    ++g_cases;
    const int T = cs.T, MP = P.MP;
    float* q = dev<float>((size_t) T * QSA_HEADS * QSA_DIM);
    put(q, q_h);
    unsigned* tag = dev<unsigned>(1);
    ck(cudaMemcpy(tag, &g_tag, sizeof(unsigned), cudaMemcpyHostToDevice), "tag");
    ++g_tag;
    int* pos0 = dev<int>(1);
    ck(cudaMemcpy(pos0, &cs.pos0, sizeof(int), cudaMemcpyHostToDevice), "pos0");
    // lanes: a device int per row (its position) and the row's lane's page table
    LaneRows lr;
    std::vector<int*> rowpos;
    if (cs.lanes) {
        std::vector<const int*> pp, tt;
        for (int t = 0; t < T; ++t) {
            int* p = dev<int>(1);
            ck(cudaMemcpy(p, &cs.pos[(size_t) t], sizeof(int), cudaMemcpyHostToDevice), "row pos");
            rowpos.push_back(p);
            pp.push_back(p);
            tt.push_back(P.pt + (size_t) cs.lane[(size_t) t] * P.pages);
        }
        const int** dpp = dev<const int*>(T);
        const int** dtt = dev<const int*>(T);
        ck(cudaMemcpy(dpp, pp.data(), T * sizeof(int*), cudaMemcpyHostToDevice), "lane pos");
        ck(cudaMemcpy(dtt, tt.data(), T * sizeof(int*), cudaMemcpyHostToDevice), "lane pt");
        lr.pos = dpp;
        lr.pt = dtt;
    }
    const int* p0 = cs.lanes ? nullptr : pos0;
    // the reference: every key on every card, one score per block, each card's selection
    float* sref = dev<float>((size_t) T * MP);
    std::vector<std::vector<int>> nref(NCARD), cref(NCARD);
    {
        int* cr = dev<int>((size_t) T * QSA_MAXSEL);
        int* nr = dev<int>(T);
        const KvPages go = P.old_pages(0);
        if (cs.prompt)
            ref_k_idx_score_tc<<<dim3((MP + QSC_KEYS - 1) / QSC_KEYS, (T + QSC_ROWS - 1) / QSC_ROWS), 256>>>(q, P.old_keys, go, sref, MP, pos0, T);
        else
            ref_k_idx_score<<<dim3((MP + 255) / 256, T), 256>>>(q, P.old_keys, go, sref, MP, p0, lr);
        ck(cudaGetLastError(), "reference scores");
        for (int c = 0; c < NCARD; ++c) {
            ref_k_idx_select<<<T, QSA_SEL_THREADS>>>(sref, cr, nr, MP, p0 ? p0 : pos0, c, cs.lanes ? lr : LaneRows{});
            ck(cudaDeviceSynchronize(), "reference select");
            nref[(size_t) c] = get(nr, T);
            cref[(size_t) c] = get(cr, (size_t) T * QSA_MAXSEL);
        }
        cudaFree(cr);
        cudaFree(nr);
    }
    // the split path
    for (int c = 0; c < NCARD; ++c) ck(cudaMemset(C.ncells[c], 0x7f, T * sizeof(int)), "clear");
    int* before = nullptr;   // the chunk before: its position and tag
    if (cs.prompt) {   // as the prompt path: every card's send, then each card's wait and selection (one stream)
        const int full = cs.ahead ? qsa_full_blocks(cs.pos0) : 0;
        for (int c = 0; full && c < NCARD; ++c) ck(cudaMemset(C.qx[c].keys, 0x7e, qsax_keys_halves(MP) * sizeof(uint16_t)), "keys");   // (no key there: every half is a NaN)
        ck(cudaDeviceSynchronize(), "keys");   // (it runs on the default stream, which C.st does not wait for)
        if (full) put(before = dev<int>(2), std::vector<int>{cs.pos0 - MAXT, (int) g_tag++});
        for (int c = cs.lacks(); full && c < NCARD; ++c)
            qsa_gather_send(reinterpret_cast<const uint16_t*>(P.own[c]), P.own_pages(0), C.qx[c], before, MAXT, (const unsigned*) (before + 1), cs.call, C.st[0]);
        for (int c = 0; c < NCARD; ++c)
            qsa_gather_send(reinterpret_cast<const uint16_t*>(P.own[c]), P.own_pages(0), C.qx[c], pos0, T, tag, cs.call, C.st[0], full);
        if (qsa_split(cs.pos0 + T)) {   // FNX_QSA_SPLIT=1: the rows dealt to the cards, and each makes its cells of every row's blocks (Engine::prefill_pass)
            int* starts = dev<int>(T);
            std::vector<int> at((size_t) T);
            for (int t = 0; t < T; ++t) at[(size_t) t] = cs.pos0 + t;
            put(starts, at);
            uint16_t* sel = dev<uint16_t>(qsa_sel_words(T));   // (all "cards" are this one: what they would copy to each other lies here already)
            for (int c = 0; c < NCARD; ++c) {
                qsa_gather_wait(C.qx[c], pos0, T, tag, cs.call, C.st[0]);
                const int per = qsa_split_rows(T), end = std::min(T, (c + 1) * per);
                for (int r0 = c * per; r0 < end; r0 += 48)
                    qsa_select_rows(q + (size_t) r0 * QSA_HEADS * QSA_DIM, C.qx[c], C.pf_scores[c], sel + qsa_sel_words(r0), MP, starts + r0, std::min(48, end - r0), C.st[0]);
            }
            for (int c = 0; c < NCARD; ++c) qsa_own_cells(sel, C.cells[c], C.ncells[c], pos0, T, c, C.st[0]);
            ck(cudaDeviceSynchronize(), "dealt rows");
            cudaFree(starts), cudaFree(sel);
        } else {
            for (int c = 0; c < NCARD; ++c) {
                qsa_gather_wait(C.qx[c], pos0, T, tag, cs.call, C.st[0]);
                qsa_select(q, C.qx[c], C.pf_scores[c], C.cells[c], C.ncells[c], MP, pos0, T, c, C.st[0]);
            }
        }
    } else {           // every card's lists sent, then every card's merge (one stream: the sends come first)
        for (int c = 0; c < NCARD; ++c)
            qsa_pick_begin(q, reinterpret_cast<const uint16_t*>(P.own[c]), P.own_pages(0), C.ls[c], MP, p0, lr, T, C.qx[c], tag, cs.call, C.st[0]);
        for (int c = 0; c < NCARD; ++c) qsa_pick_end(C.cells[c], C.ncells[c], p0, lr, T, C.qx[c], tag, cs.call, C.st[0]);
    }
    ck(cudaDeviceSynchronize(), "split path");
    const unsigned e = get(C.err, 1)[0];
    bool ok = e == 0;
    if (!ok) std::printf("FAIL %s: the exchange timed out (err %u)\n", cs.name.c_str(), e);
    for (int c = 0; ok && c < NCARD; ++c)
        ok = compare(cs, c, nref[(size_t) c], cref[(size_t) c], get(C.ncells[c], T), get(C.cells[c], (size_t) T * QSA_MAXSEL));
    if (cs.lacks()) {
        std::printf("%s %s: %s\n", ok ? "FAIL" : "PASS", cs.name.c_str(), ok ? "nothing says so" : "other cells, as it has to be");
        g_fail += ok;
    } else if (ok) {
        int dense = 0, sel = 0;
        for (int t = 0; t < T; ++t) (nref[0][(size_t) t] < 0 ? dense : sel)++;
        std::printf("PASS %-44s %3d rows (%d selected, %d dense)\n", cs.name.c_str(), T, sel, dense);
    } else {
        ++g_fail;
    }
    cudaFree(q); cudaFree(tag); cudaFree(pos0); cudaFree(sref); cudaFree(before);
    for (int* p : rowpos) cudaFree(p);
    if (lr.pos) { cudaFree((void*) lr.pos); cudaFree((void*) lr.pt); }
    if (cs.prompt && !cs.ahead && qsa_full_blocks(cs.pos0))
        for (const int ahead : {1, 2}) {
            if (ahead == 2 && cs.name.find("zero scores") != std::string::npos) continue;   // (there every block scores 0, whatever its key)
            Case again = cs;
            again.ahead = ahead, again.name += ahead == 1 ? ", keys with the chunk before" : ", with the chunk before, one card's forgotten";
            run_case(again, P, C, q_h);
        }
}

// keys and queries: random; "zero": positive keys and negative queries, so every score is 0 (every block ties);
// "run": a run of n equal keys aligned with the queries (their score above the rest), with `above` keys higher still
void fill_random(Pool& P, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& h : P.keys_h) h = __float2half(nd(rng));
}
std::vector<float> rand_q(int T, std::mt19937& rng, float sign = 0.f) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) T * QSA_HEADS * QSA_DIM);
    for (auto& v : q) v = sign == 0.f ? nd(rng) : sign * std::fabs(nd(rng));
    return q;
}

// microseconds, the median of 15
double took(cudaStream_t st, const std::function<void()>& f) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    std::vector<float> v;
    for (int k = 0; k < 15; ++k) {
        ck(cudaEventRecord(a, st), "event");
        f();
        ck(cudaEventRecord(b, st), "event");
        ck(cudaEventSynchronize(b), "event");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, a, b), "event");
        v.push_back(ms);
    }
    std::sort(v.begin(), v.end());
    ck(cudaEventDestroy(a), "event");
    ck(cudaEventDestroy(b), "event");
    return 1e3 * v[v.size() / 2];
}
// random keys and queries
void timing(Pool& P, Cards& C, std::mt19937& rng) {
    fill_random(P, rng);
    P.upload();
    std::printf("us on one card of %d: positions, a window of 3 rows (scores and list; merge), a prompt's 1,024 rows (scores and pick)\n", NCARD);
    float* q = dev<float>((size_t) 1024 * QSA_HEADS * QSA_DIM);
    put(q, rand_q(1024, rng));
    float* scores = dev<float>((size_t) 1024 * P.MP);
    int *cells = dev<int>((size_t) 1024 * QSA_MAXSEL), *n = dev<int>(1024), *at = dev<int>(1);
    unsigned* tag = dev<unsigned>(1);
    for (const int pos : {20000, 50000, 100000, 133000, 200000, 255000}) {
        ck(cudaMemcpy(at, &pos, sizeof(int), cudaMemcpyHostToDevice), "pos");
        ck(cudaMemcpy(tag, &g_tag, sizeof(unsigned), cudaMemcpyHostToDevice), "tag");
        ++g_tag;
        double send = 0;   // every card's list first, so that the merge waits for none
        for (int c = 0; c < NCARD; ++c)
            send = took(C.st[0], [&] {
                qsa_pick_begin(q, reinterpret_cast<const uint16_t*>(P.own[c]), P.own_pages(0), C.ls[c], P.MP, at, LaneRows{}, 3, C.qx[c], tag, 131, C.st[0]);
            });
        const double merge = took(C.st[0], [&] { qsa_pick_end(cells, n, at, LaneRows{}, 3, C.qx[0], tag, 131, C.st[0]); });
        const double prompt = took(C.st[0], [&] { qsa_select(q, C.qx[0], scores, cells, n, P.MP, at, 1024, 0, C.st[0]); });
        std::printf("  %6d  %7.1f %7.1f  %8.1f\n", pos, send, merge, prompt);
    }
    for (void* p : {(void*) q, (void*) scores, (void*) cells, (void*) n, (void*) at, (void*) tag}) cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    const unsigned seed = argc > 1 ? (unsigned) std::strtoul(argv[1], nullptr, 10) : 1u;
    std::mt19937 rng(seed);
    ck(cudaSetDevice(0), "device");
    load_modules();   // before a card waits for another one's list
    std::printf("qsa_split_test: %d cards on one GPU, QSA_TOP %d, seed %u\n", NCARD, QSA_TOP, seed);
    for (int MP : {8192, 65536}) {
        Pool P;
        P.make(MP, rng);
        Cards C;
        C.make(MP, 256);
        const int maxpos = MP * QSA_POOL - 1;
        auto seq = [&](const std::string& n, int T, int pos0, int call = 131, bool prompt = false) {
            Case c; c.name = n + " (MP " + std::to_string(MP) + ")"; c.T = T; c.pos0 = std::min(pos0, maxpos - T); c.call = call; c.prompt = prompt; return c;
        };
        auto lanes = [&](const std::string& n, int T, int lo, int hi, int call = 131) {
            Case c; c.name = n + " (MP " + std::to_string(MP) + ")"; c.T = T; c.lanes = true; c.call = call;
            std::uniform_int_distribution<int> L(0, LANES - 1), Pp(lo, std::min(hi, maxpos));
            for (int t = 0; t < T; ++t) { c.lane.push_back(L(rng)); c.pos.push_back(Pp(rng)); }
            return c;
        };
        // random keys
        fill_random(P, rng);
        P.upload();
        run_case(seq("random, crossing 512 blocks", 16, 4 * QSA_TOP - 9), P, C, rand_q(16, rng));
        run_case(seq("random, just past 512 (cards send all)", 16, 4 * 600), P, C, rand_q(16, rng));
        run_case(seq("random, far past (cards select)", 16, maxpos - 40), P, C, rand_q(16, rng));
        run_case(seq("random, one row, draft layer's set", 1, maxpos / 2 + 3, 128), P, C, rand_q(1, rng));
        run_case(lanes("random, lanes", 12, 4 * QSA_TOP - 64, maxpos), P, C, rand_q(12, rng));
        run_case(lanes("random, lanes, draft layer's set", 7, 2000, maxpos, 128), P, C, rand_q(7, rng));
        for (int k = 0; k < 6; ++k) {
            std::uniform_int_distribution<int> TT(1, MAXT), PP(0, maxpos);
            const int T = TT(rng);
            run_case(lanes("random, lanes, fuzz " + std::to_string(k), T, 0, maxpos), P, C, rand_q(T, rng));
        }
        run_case(seq("prompt: random, crossing 512 blocks", 64, 4 * QSA_TOP - 40, 131, true), P, C, rand_q(64, rng));
        run_case(seq("prompt: random, far past", 256, maxpos - 300, 131, true), P, C, rand_q(256, rng));
        // every score 0: the first QSA_TOP blocks by index
        for (auto& h : P.keys_h) h = __float2half(std::fabs(__half2float(h)) + 0.01f);
        P.upload();
        run_case(seq("zero scores, far past", 16, maxpos - 40), P, C, rand_q(16, rng, -1.f));
        run_case(lanes("zero scores, lanes", 10, 4 * QSA_TOP - 30, maxpos), P, C, rand_q(10, rng, -1.f));
        run_case(seq("prompt: zero scores", 128, maxpos - 200, 131, true), P, C, rand_q(128, rng, -1.f));
        // a run of equal keys at the top, with and without higher keys above it
        for (int above : {0, 100}) {
            fill_random(P, rng);
            std::vector<float> q = rand_q(MAXT, rng);
            for (int l = 0; l < LANES; ++l) {
                // the run: blocks [b0, b0 + 700) keyed along query 0's head 0 (so above the random keys); `above`
                // blocks before them along it twice as far
                const int b0 = std::min(P.MP - 900, 1000);
                for (int j = b0; j < b0 + 700; ++j)
                    for (int d = 0; d < 128; ++d) P.key(l, j, d) = __float2half(q[(size_t) d] * 0.5f);
                for (int j = b0 - above; j < b0; ++j)
                    for (int d = 0; d < 128; ++d) P.key(l, j, d) = __float2half(q[(size_t) d] * (1.0f + 0.001f * (float) (b0 - j)));
            }
            P.upload();
            const std::string n = above ? "a run of ties under 100 higher keys" : "a run of 700 tied keys";
            run_case(seq(n, MAXT, maxpos - 40), P, C, q);
            Case c = lanes(n + ", lanes", MAXT, 4 * 1800, maxpos);
            run_case(c, P, C, q);
            run_case(seq("prompt: " + n, MAXT, maxpos - 40, 131, true), P, C, q);
        }
        // scores in runs along the text, most blocks under a few places: how a sample could miss the best ones
        for (const int run : {3, 40, 511, 4000}) {
            fill_random(P, rng);
            std::vector<float> q = rand_q(MAXT, rng);
            std::uniform_int_distribution<int> where(0, P.MP - 1);
            for (int l = 0; l < LANES; ++l)
                for (int k = 0; k < 6000 / run; ++k)
                    for (int j = where(rng), i = 0; i < run && j < P.MP; ++i, ++j)
                        for (int d = 0; d < 128; ++d) P.key(l, j, d) = __float2half(__half2float(P.key(l, j, d)) * 0.3f + q[(size_t) (d + 128 * (k % 4))] * 0.4f);
            P.upload();
            const std::string n = "best blocks in runs of " + std::to_string(run);
            run_case(seq(n, MAXT, maxpos - 40), P, C, q);
            run_case(lanes(n + ", lanes", MAXT, 4 * 1800, maxpos), P, C, q);
            run_case(seq("prompt: " + n, MAXT, maxpos - 40, 131, true), P, C, q);
        }
        if (MP == 65536 && argc > 2 && std::string(argv[2]) == "time") timing(P, C, rng);
    }
    // cards whose keys (a prompt's) or lists (decode's) never come: the first wait gives up after its time, the ones after it at
    // once (src/lost_word.cuh). One after the other, so that a full time for each ends with the second
    for (const bool prompt : {true, false}) {
        const char* what = prompt ? "gathers" : "merges";
        Cards C;
        C.make(8192, 256);
        int* pos0 = dev<int>(1);
        unsigned* tag = dev<unsigned>(1);
        put(pos0, std::vector<int>{4 * QSA_TOP + 100});
        put(tag, std::vector<unsigned>{77});
        ck(cudaDeviceSynchronize(), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        double s = 0;
        int k = 0;
        for (; k < 20 && s < 5; ++k) {
            if (prompt) qsa_gather_wait(C.qx[0], pos0, 1, tag, 128 + k, C.st[0]);
            else qsa_pick_end(C.cells[0], C.ncells[0], pos0, LaneRows{}, 1, C.qx[0], tag, 128 + k, C.st[0]);
            ck(cudaStreamSynchronize(C.st[0]), "waits");
            s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        const unsigned e = get(C.err, 1)[0];
        ++g_cases;
        if (!(e & 1u) || s < 2 || s > 5) ++g_fail, std::printf("FAIL %d %s that never come: %.2f s, err %u\n", k, what, s, e);
        else std::printf("%d %s that never come: given up on in %.2f s\n", k, what, s);
    }
    std::printf("%s: %d of %d cases match\n", g_fail ? "FAIL" : "PASS", g_cases - g_fail, g_cases);
    return g_fail ? 1 : 0;
}
