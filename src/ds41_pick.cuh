// The best k of a query's scores, k_top's answer bit for bit (FNX_DS41_TOP_FAST=1; included by ds41_attn.cu, inside its anonymous
// namespace).
//
// k_top finds the k-th best key one bit at a time in one block, and past 8,192 rows reads the scores again for each of the 64 bits. Here
// it is a digit of four bits at a time, and it stops where the keys at or above the prefix are as many as wanted. A list longer than a
// block can hold is thinned first: the best score, how many lie how far below it, then those down to the bin the k-th is in, some hundreds
// of them. Scores that tie by the thousand fill more than their room, and that query goes the long way.

constexpr int PICK_KEYS = 8192;        // keys a block holds (64 KiB)
constexpr int PICK_BINS = 4096, PICK_SHIFT = 14;   // a bin is 2^14 steps of a float, 1/512 of the score or less; they reach 8 halvings down
constexpr int PICK_KEPT = 4096, PICK_BLOCKS = 64;
struct PickScratch {                   // a query's; ds41_attn::PICK_SCRATCH holds it
    unsigned best[PICK_BLOCKS];
    unsigned count[PICK_BINS];
    unsigned kept, pad[63];
    unsigned long long key[PICK_KEPT];
};
static_assert(sizeof(PickScratch) <= PICK_SCRATCH);
__device__ __forceinline__ PickScratch& pick_scratch(void* s, int t) { return *reinterpret_cast<PickScratch*>(static_cast<char*>(s) + size_t(t) * PICK_SCRATCH); }
__device__ __forceinline__ unsigned rank_of(unsigned long long key) { return unsigned(key >> 32); }
__device__ __forceinline__ int pick_bin(unsigned best, unsigned rank) { return int(min((best - rank) >> PICK_SHIFT, unsigned(PICK_BINS - 1))); }

template <class V, class F>
__device__ __forceinline__ V lanes_fold(V v, F f) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = f(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Block b of a query's has its columns [b * width, (b + 1) * width), and as large a part of the counts to clear for the next kernel.
__global__ void __launch_bounds__(256) k_pick_best(const float* scores, const int* n, int stride, int width, void* scratch) {
    __shared__ unsigned part[8];
    const int t = blockIdx.y, b = blockIdx.x, tid = threadIdx.x, end = min(min(n[t], stride), (b + 1) * width);
    auto& s = pick_scratch(scratch, t);
    const float* v = scores + size_t(t) * stride;
    if (n[t] <= PICK_KEYS) return;   // (k_pick takes it whole; so below)
    unsigned best = 0;
    for (int j = b * width + tid; j < end; j += 256) best = max(best, rank_of(order(v[j], j)));
    best = lanes_fold(best, [](unsigned x, unsigned y) { return max(x, y); });
    if (!(tid & 31)) part[tid >> 5] = best;
    __syncthreads();
    if (!tid) {
        for (int i = 1; i < 8; ++i) best = max(best, part[i]);
        s.best[b] = best;
        if (!b) s.kept = 0;
    }
    for (int i = b * PICK_BINS / int(gridDim.x) + tid, to = (b + 1) * PICK_BINS / int(gridDim.x); i < to; i += 256) s.count[i] = 0;
}
__device__ __forceinline__ unsigned pick_best(const PickScratch& s, int blocks) {   // (every warp for itself)
    unsigned best = 0;
    for (int i = threadIdx.x & 31; i < blocks; i += 32) best = max(best, s.best[i]);
    return lanes_fold(best, [](unsigned x, unsigned y) { return max(x, y); });
}
__global__ void __launch_bounds__(256) k_pick_count(const float* scores, const int* n, int stride, int width, void* scratch) {
    __shared__ unsigned bins[PICK_BINS];
    const int t = blockIdx.y, b = blockIdx.x, tid = threadIdx.x, end = min(min(n[t], stride), (b + 1) * width);
    auto& s = pick_scratch(scratch, t);
    if (n[t] <= PICK_KEYS || b * width >= end) return;
    const unsigned best = pick_best(s, gridDim.x);
    for (int i = tid; i < PICK_BINS; i += 256) bins[i] = 0;
    __syncthreads();
    const float* v = scores + size_t(t) * stride;
    for (int j = b * width + tid; j < end; j += 256)
        if (const unsigned r = rank_of(order(v[j], j))) atomicAdd(&bins[pick_bin(best, r)], 1u);
    __syncthreads();
    for (int i = tid; i < PICK_BINS; i += 256)
        if (bins[i]) atomicAdd(&s.count[i], bins[i]);
}
__global__ void __launch_bounds__(256) k_pick_keep(const float* scores, const int* n, int stride, int width, int k, void* scratch) {
    __shared__ unsigned part[8];
    __shared__ int last;
    const int t = blockIdx.y, b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, end = min(min(n[t], stride), (b + 1) * width);
    auto& s = pick_scratch(scratch, t);
    if (n[t] <= PICK_KEYS || b * width >= end) return;
    const unsigned best = pick_best(s, gridDim.x);
    // the bin the k-th best is in, or the last one: thread i has bins 16 i ..
    unsigned mine = 0;
    for (int i = 0; i < 16; ++i) mine += s.count[tid * 16 + i];
    unsigned upto = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned x = __shfl_up_sync(0xffffffffu, upto, o);
        if (lane >= o) upto += x;
    }
    if (lane == 31) part[warp] = upto;
    if (!tid) last = PICK_BINS - 1;
    __syncthreads();
    for (int i = 0; i < warp; ++i) upto += part[i];
    unsigned before = upto - mine;
    if (before < unsigned(k) && upto >= unsigned(k)) {
        int i = tid * 16;
        for (;; ++i) {
            before += s.count[i];
            if (before >= unsigned(k)) break;
        }
        last = i;
    }
    __syncthreads();
    const int down = last;
    const float* v = scores + size_t(t) * stride;
    for (int j = b * width + warp * 32; j < end; j += 256) {
        const auto key = j + lane < end ? order(v[j + lane], j + lane) : 0ull;
        const bool keep = key && pick_bin(best, rank_of(key)) <= down;
        const unsigned who = __ballot_sync(0xffffffffu, keep);
        if (!who) continue;
        unsigned at = 0;
        if (!lane) at = atomicAdd(&s.kept, unsigned(__popc(who)));
        at = __shfl_sync(0xffffffffu, at, 0) + __popc(who & ((1u << lane) - 1u));
        if (keep && at < PICK_KEPT) s.key[at] = key;
    }
}

// scratch: a long list, thinned (null: as it is)
__global__ void __launch_bounds__(256) k_pick(const float* scores, const int* ids, const int* n, int stride, int k, int* out, void* scratch) {
    extern __shared__ unsigned long long held[];
    __shared__ int part[2][8][16], chosen[2048], used;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    scores += size_t(t) * stride;
    if (ids) ids += size_t(t) * stride;
    int N = min(n[t], stride);
    const PickScratch* s = scratch ? &pick_scratch(scratch, t) : nullptr;
    if (s && N > PICK_KEYS && s->kept <= PICK_KEPT) N = int(s->kept);
    else s = nullptr;
    const bool fits = N <= PICK_KEYS;
    if (fits)
        for (int j = tid; j < N; j += 256) held[j] = s ? s->key[j] : order(scores[j], ids ? ids[j] : j);
    __syncthreads();
    const auto key = [&](int j) { return fits ? held[j] : order(scores[j], ids ? ids[j] : j); };
    unsigned long long prefix = 0;
    int want = 0;   // of the keys that share the prefix so far, how many are to come
    for (int d = 60, turn = 0; d >= -4; d -= 4, turn ^= 1) {
        // by digit: four counts of 16 bits a word. The first round (d of 60) also finds how many keys there are.
        unsigned long long c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        unsigned none = 0;
        for (int j = tid; j < N; j += 256) {
            const auto x = key(j);
            none += !x;
            if (d < 60 && (x ^ prefix) >> (d + 4)) continue;
            const unsigned v = unsigned(x >> d) & 15u;
            const unsigned long long one = 1ull << (v & 3u) * 16;
            const unsigned w = v >> 2;
            c0 += w == 0 ? one : 0, c1 += w == 1 ? one : 0, c2 += w == 2 ? one : 0, c3 += w == 3 ? one : 0;
        }
        const auto sum = [](unsigned long long x, unsigned long long y) { return x + y; };
        c0 = lanes_fold(c0, sum), c1 = lanes_fold(c1, sum), c2 = lanes_fold(c2, sum), c3 = lanes_fold(c3, sum);
        if (d == 60) none = lanes_fold(none, [](unsigned x, unsigned y) { return x + y; });
        if (lane < 16) part[turn][warp][lane] = int(((lane < 8 ? lane < 4 ? c0 : c1 : lane < 12 ? c2 : c3) >> (lane & 3) * 16) & 0xffffu);
        if (d == 60 && !lane) chosen[warp] = int(none);
        __syncthreads();
        if (d == 60) {
            int empty = 0;
            for (int i = 0; i < 8; ++i) empty += chosen[i];
            want = min(k, N - empty);
            if (!want) break;
        }
        // from here on every warp finds the same for itself: how many keys have digit `lane` or a higher one
        int up = 0;
        if (lane < 16)
            for (int i = 0; i < 8; ++i) up += part[turn][i][lane];
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int x = __shfl_down_sync(0xffffffffu, up, o);
            if (lane + o < 16) up += x;
        }
        const int v = 31 - __clz(int(__ballot_sync(0xffffffffu, lane < 16 && up >= want)));
        const int at = __shfl_sync(0xffffffffu, up, v), above = v < 15 ? __shfl_sync(0xffffffffu, up, v + 1) : 0;
        prefix |= (unsigned long long) v << d;
        if (at == want || !d) break;
        want -= above;
    }
    if (!tid) used = 0;
    __syncthreads();
    for (int j = tid; j < 2048; j += 256) chosen[j] = INT_MAX;
    __syncthreads();
    if (want)
        for (int j = tid; j < N; j += 256) {
            const auto x = key(j);
            if (x && x >= prefix) {
                const int at = atomicAdd(&used, 1);
                if (at < k) chosen[at] = INT_MAX - int(unsigned(x));
            }
        }
    __syncthreads();
    int padded = 1;
    while (padded < k) padded *= 2;
    for (int size = 2; size <= padded; size *= 2)
        for (int step = size / 2; step; step /= 2) {
            for (int j = tid; j < padded; j += 256) {
                const int other = j ^ step;
                if (other > j) {
                    const int a = chosen[j], b = chosen[other];
                    if ((a > b) == ((j & size) == 0)) chosen[j] = b, chosen[other] = a;
                }
            }
            __syncthreads();
        }
    for (int j = tid; j < k; j += 256) out[size_t(t) * k + j] = chosen[j] == INT_MAX ? -1 : chosen[j];
}

// ---- Picks without a sort (FNX_DS41_SCORE_SHARE). The keys of a run come in the order of their ids, holes apart, so what is taken only has to close up. That also lets the ids
// go from the keys: ORDER_KEYS of them fit a block's shared memory.
constexpr int ORDER_KEYS = 16384;
// The best k of room's N ranks (0: a hole), which stand in the order of their ids: put(i, j), the i-th of them is at j; how many there are. For a block of 256
// threads; room has whole rows of 256, holes at the end
template <class Put>
__device__ __forceinline__ int pick_in_order(const unsigned* room, int N, int k, Put put) {
    __shared__ int digit[2][8][16], none[8];
    __shared__ unsigned short taken[ORDER_KEYS / 32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rows = (N + 255) / 256;   // of 256 keys side by side, a thread each
    // k_pick's search, four bits at a time: with `exact` all keys from prefix on are wanted, else those above it and the first `rest` of its equals
    unsigned prefix = 0;
    int want = 0, all = 0, rest = 0;
    bool exact = false;
    for (int d = 28, turn = 0; d >= 0; d -= 4, turn ^= 1) {
        unsigned long long c[4] = {0, 0, 0, 0};
        int empty = 0;
        for (int i = 0; i < rows; ++i) {
            const unsigned x = room[i * 256 + tid];
            empty += !x && i * 256 + tid < N;
            if (i * 256 + tid >= N || (d < 28 && (x ^ prefix) >> (d + 4))) continue;
            const unsigned v = x >> d & 15u;
            const unsigned long long one = 1ull << (v & 3u) * 16;
#pragma unroll
            for (unsigned w = 0; w < 4; ++w) c[w] += v >> 2 == w ? one : 0ull;
        }
        const auto sum = [](unsigned long long a, unsigned long long b) { return a + b; };
#pragma unroll
        for (int w = 0; w < 4; ++w) c[w] = lanes_fold(c[w], sum);
        if (d == 28) {
            empty = lanes_fold(empty, [](int a, int b) { return a + b; });
            if (!lane) none[warp] = empty;
        }
        if (lane < 16) digit[turn][warp][lane] = int((lane < 8 ? lane < 4 ? c[0] : c[1] : lane < 12 ? c[2] : c[3]) >> (lane & 3) * 16 & 0xffffu);
        __syncthreads();
        if (d == 28) {
            int gone = 0;
            for (int i = 0; i < 8; ++i) gone += none[i];
            all = want = min(k, N - gone);
            if (!want) break;
        }
        int up = 0;   // every warp for itself: how many keys have digit `lane` or a higher one
        if (lane < 16)
            for (int i = 0; i < 8; ++i) up += digit[turn][i][lane];
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int x = __shfl_down_sync(0xffffffffu, up, o);
            if (lane + o < 16) up += x;
        }
        const int v = 31 - __clz(int(__ballot_sync(0xffffffffu, lane < 16 && up >= want)));
        const int at = __shfl_sync(0xffffffffu, up, v), above = v < 15 ? __shfl_sync(0xffffffffu, up, v + 1) : 0;
        prefix |= unsigned(v) << d;
        if (at == want) {
            exact = true;
            break;
        }
        want -= above;
        rest = want;
    }
    // Where each warp's 32 keys of a row go: how many are taken before them. Lane i / 2 has it for row i
    const auto places = [&](auto takes, int (&before)[2]) {
        for (int i = 0; i < rows; ++i) {
            const unsigned who = __ballot_sync(0xffffffffu, takes(i));
            if (!lane) taken[i * 8 + warp] = (unsigned short) __popc(who);
        }
        __syncthreads();
        int mine = 0;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            if ((q & 7) == warp) before[q >> 3] = mine;
            if (lane * 16 + q < rows * 8) mine += taken[lane * 16 + q];
        }
        int upto = mine;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, upto, o);
            if (lane >= o) upto += x;
        }
        before[0] += upto - mine, before[1] += upto - mine;
        __syncthreads();
    };
    const auto place = [&](const int (&before)[2], int i, unsigned who) { return __shfl_sync(0xffffffffu, before[i & 1], i >> 1) + __popc(who & ((1u << lane) - 1u)); };
    int equals[2] = {0, 0}, at[2] = {0, 0};
    const auto equal = [&](int i) { return all && !exact && room[i * 256 + tid] == prefix; };
    if (all && !exact) places(equal, equals);
    const auto wanted = [&](int i) {
        const unsigned x = room[i * 256 + tid];
        if (!all || exact) return all && x && x >= prefix;
        const bool same = x == prefix;
        const int order = place(equals, i, __ballot_sync(0xffffffffu, same));
        return x > prefix || (same && order < rest);
    };
    places(wanted, at);
    for (int i = 0; i < rows; ++i) {
        const bool take = wanted(i);
        const int to = place(at, i, __ballot_sync(0xffffffffu, take)), j = i * 256 + tid;
        if (take) put(to, j);
    }
    return all;
}
