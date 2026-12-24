// The indexer's scores and picks over a stage's two or four cards (FNX_DS41_SCORE_SHARE=1; included by ds41_attn.cu, inside its anonymous namespace). The
// picks of one card, bit for bit: a key's score does not hang on which others are scored beside it, and ties go to the lower id as before.
//
// Every card scored every row's key for every query, and picked among all of them: at 133,000 rows and a window of six 428 us for the scores of layer 20,
// 241 for each of three layers before it. Here a card scores a run of a query's keys, picks the best of those and sends them to the others, and each
// puts the runs' best together: they come in the order of their ids, so pick_in_order serves again.
//
// A query that sees few rows is scored whole by every card (ALONE): the exchange would cost more. That is each query's own matter, in the kernels.
constexpr int SHARE_UNIT = 256, SHARE_ALONE = 4096;   // a run is a multiple of a score block's keys; a shorter list than ALONE stays whole
constexpr int SHARE_CHUNKS = 8;                       // blocks a run of a very long list is picked by, ORDER_KEYS keys each
constexpr int SHARE_MERGE = ORDER_KEYS / 2;           // keys of the lists a block puts together: their ranks, then their ids
static_assert(SHARE_ALONE <= ORDER_KEYS && PICK_SHARE_MOST * PICK_PEERS <= SHARE_MERGE && SHARE_CHUNKS * 512 <= SHARE_MERGE && PICK_SHARE_LOCAL >= SHARE_CHUNKS * 512);
struct Run { int lo, n, step; };                      // this card's keys [lo, lo + n); step 0: all of them, and no other card's are needed
// per: keys an element of the list stands for (1, or 8 for the blocks of the candidates' choice)
__device__ __forceinline__ Run share_run(int n, const PickShare& s, int per) {
    if (n <= SHARE_ALONE / per) return {0, n, 0};
    const int unit = SHARE_UNIT / per, step = (n + s.count * unit - 1) / (s.count * unit) * unit, lo = min(n, s.card * step);
    return {lo, min(step, n - lo), step};
}

// k_scores_fast for this card's keys alone; what lies outside them is not written
template <bool CARRY = false, bool READY = false>
__global__ void __launch_bounds__(SCORE_KEYS) k_scores_share(const float* qi, const float* w, const Row* rows, int ratio, const int* entries, const int* counts, float* scores, int stride, PickShare s) {
    const int t = blockIdx.y, vis = (rows[t].pos + 1) / ratio;
    const Run r = share_run(min(entries ? counts[t] : vis, stride), s, 1);
    if (int(blockIdx.x) * SCORE_KEYS < r.n) score_block<true, CARRY, READY>(qi, w, rows, ratio, entries, counts, scores, stride, r.lo + blockIdx.x * SCORE_KEYS);
}
// k_candidates for the blocks of this card's keys
__global__ void k_candidates_share(const float* scores, const Row* rows, float* bs, int* nb, int stride, int blocks, PickShare s) {
    const int t = blockIdx.y, n = rows[t].pos + 1, all = (n + 7) / 8, N = min(all, blocks), i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) nb[t] = N;
    const Run r = share_run(N, s, 8);
    if (i >= r.n) return;
    const int b = r.lo + i;
    float v = -INFINITY;
    for (int j = b * 8; j < min(n, (b + 1) * 8); ++j) v = fmaxf(v, scores[size_t(t) * stride + j]);
    bs[size_t(t) * blocks + b] = b == N - 1 && N == all ? INFINITY : v;
}

// a list's words (ds41_words.cuh): rank and id, inverted; all ones: the list ended before. No rank is all ones (a score that is not a number is no pick), no id has its top bit
__device__ __forceinline__ unsigned long long list_word(unsigned rank, int id) { return ~((unsigned long long) rank << 32 | unsigned(id)); }
__device__ __forceinline__ unsigned long long take_listed(unsigned long long* p, ds41::Patience& patience) {
    const unsigned long long x = ds41::take_word(p, patience);
    return x ? x : ~0ull;
}
// pick_in_order over the run (blockIdx.x: a part of ORDER_KEYS of it), then over the parts' lists, then over the cards'. set: which of the two sets of words;
// two picks with no sum between them need one each
__global__ void __launch_bounds__(256) k_pick_share(const float* scores, const int* ids, const int* n, int stride, int k, int* out, PickShare s, int set, int per, int use) {
    extern __shared__ unsigned order_room[];   // [ORDER_KEYS]
    __shared__ int chosen[PICK_SHARE_MOST];
    const int t = blockIdx.y, part = blockIdx.x, tid = threadIdx.x;
    if (!t && !part) ds41::put_turns(s.turns, s.card, s.count, use);   // this card is through with the words of its last picks
    const Run r = share_run(min(n[t], stride), s, per);
    const int parts = max(1, (r.n + ORDER_KEYS - 1) / ORDER_KEYS), mine = min(ORDER_KEYS, r.n - part * ORDER_KEYS);
    if (part >= parts) return;
    scores += size_t(t) * stride + r.lo + size_t(part) * ORDER_KEYS, out += size_t(t) * k;
    if (ids) ids += size_t(t) * stride + r.lo + size_t(part) * ORDER_KEYS;
    const auto id_of = [&](int j) { return ids ? ids[j] : r.lo + part * ORDER_KEYS + j; };
    const auto keep = [&](int i, int j) { chosen[i] = j; };
    ds41::Patience patience(s.err);
    bool no_number = false;   // a score that is none: k_pick would order it by its bits; here it fails the window (error bit 2)
    for (int j = tid; j < (mine + 255) / 256 * 256; j += 256) {
        const float v = j < mine ? scores[j] : -INFINITY;
        const int id = j < mine ? id_of(j) : -1;
        no_number |= v != v && id >= 0;
        order_room[j] = v == v ? rank_of(order(v, id)) : 0u;
    }
    if (no_number) atomicOr(s.err, 2u);
    __syncthreads();
    int got = pick_in_order(order_room, mine, k, keep);
    __syncthreads();
    if (!r.step) {   // a short list, whole on every card
        for (int i = tid; i < k; i += 256) out[i] = i < got ? id_of(chosen[i]) : -1;
        return;
    }
    // a list of L words: a run has no more than its keys. (Whole rows of 256: thread i has the words i, i + 256 ...)
    const int L = min(k, (r.step + 255) / 256 * 256);
    unsigned long long list[PICK_SHARE_MOST / 256];
    const auto read = [&](int len, auto id) {
#pragma unroll
        for (int q = 0; q < PICK_SHARE_MOST / 256; ++q) {
            const int i = q * 256 + tid;
            if (i < len) list[q] = i < got ? list_word(order_room[chosen[i]], id(chosen[i])) : ~0ull;
        }
    };
    const auto lay = [&](int at, unsigned long long word) { order_room[at] = unsigned(~word >> 32), order_room[SHARE_MERGE + at] = unsigned(~word); };
    unsigned long long* here = s.local + (size_t(set) * s.rows + t) * PICK_SHARE_LOCAL;
    read(k, id_of);
    if (parts > 1) {   // (picks of 512 alone come to lists as long as that)
        if (part) {
            for (int i = tid; i < k; i += 256) *static_cast<volatile unsigned long long*>(here + part * k + i) = list[i / 256];
            return;
        }
        __syncthreads();
        for (int i = tid; i < parts * k; i += 256) lay(i, i < k ? list[i / 256] : take_listed(here + i, patience));
        __syncthreads();
        got = pick_in_order(order_room, parts * k, k, keep);
        __syncthreads();
        read(L, [&](int j) { return int(order_room[SHARE_MERGE + j]); });
    }
    ds41::take_turns(s.turns, s.card, s.count, use, patience);
    const size_t at = (size_t(set) * s.rows + t) * SHARE_MERGE;
    for (int i = tid; i < L; i += 256)
#pragma unroll
        for (int c = 1; c < PICK_PEERS; ++c)
            if (c < s.count) *static_cast<volatile unsigned long long*>(s.peer[(s.card + c) % s.count] + at + s.card * L + i) = list[i / 256];
    __syncthreads();
    for (int i = tid; i < s.count * L; i += 256) {
        const int c = i / L, j = i % L;
        lay(i, c == s.card ? list[j / 256] : take_listed(s.in + at + i, patience));
    }
    __syncthreads();
    got = pick_in_order(order_room, s.count * L, k, [&](int i, int j) { out[i] = int(order_room[SHARE_MERGE + j]); });
    for (int i = got + tid; i < k; i += 256) out[i] = -1;
}
