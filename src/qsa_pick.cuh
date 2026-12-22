// A row's QSA_TOP best blocks from a sample of its scores (FNX_QSA_PICK=1; included by qsa.cuh): the blocks qsa_radix finds in
// four passes over the scores in the card's memory, each a read of all of them, here in one. 1,024 scores, one a thread,
// say about where the QSA_TOP-th best lies; the pass keeps those from a little below that on, some hundreds, in the block's
// shared memory, and the rest is done there. Where that fails (a row whose scores tie by the thousand, as blocks with no
// positive head do; a sample that misled), qsa_pick says so and the row goes the long way.

constexpr int PICK_KEPT = 3072;    // candidates a block has room for
constexpr int PICK_BINS = 512;
constexpr int PICK_WORDS = 2048;   // a bit a block, up to 262,144 positions
struct PickRoom {                  // 30 KB of shared memory: two blocks of QSA_SEL_THREADS an SM
    unsigned key[PICK_KEPT];
    unsigned short at[PICK_KEPT];
    unsigned bits[PICK_WORDS];
    int bins[PICK_BINS];
    unsigned part[QSA_SEL_THREADS / 32];
    int kept, bin, upto, above;
};

// f over every thread's v: its warp's lanes, then the warps' results
template <class F> __device__ __forceinline__ unsigned pick_fold(PickRoom& R, unsigned v, F f) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 16; o; o >>= 1) v = f(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) R.part[warp] = v;
    __syncthreads();
    v = R.part[lane];   // as many warps as lanes
#pragma unroll
    for (int o = 16; o; o >>= 1) v = f(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    return v;
}
static_assert(QSA_SEL_THREADS == 32 * 32, "pick_fold and pick_before take a warp's lanes for the warps");
// the sum of c over the threads before this one
__device__ __forceinline__ int pick_before(PickRoom& R, int c) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, own = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, c, o);
        if (lane >= o) c += x;
    }
    if (lane == 31) R.part[warp] = (unsigned) c;
    __syncthreads();
    int w = lane < warp ? (int) R.part[lane] : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
    __syncthreads();
    return w + c - own;
}
// the highest bin with `want` keys in it and above (-1: fewer in all), how many those are, and how many above it alone;
// the first warp finds them, every thread has them after
__device__ __forceinline__ void pick_bin(PickRoom& R, int want, int& bin, int& upto, int& above) {
    if (threadIdx.x < 32) {
        constexpr int EACH = PICK_BINS / 32;
        const int lane = threadIdx.x, hi = PICK_BINS - 1 - EACH * lane;   // lane l: bins hi .. hi - EACH + 1
        int own = 0;
#pragma unroll
        for (int i = 0; i < EACH; ++i) own += R.bins[hi - i];
        int up = own;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, up, o);
            if (lane >= o) up += x;
        }
        const unsigned hit = __ballot_sync(0xffffffffu, up >= want);
        if (!hit) {
            if (lane == 0) R.bin = -1;
        } else if (lane == __ffs(hit) - 1) {
            int before = up - own, b = hi;
            while (before + R.bins[b] < want) before += R.bins[b--];
            R.bin = b, R.above = before, R.upto = before + R.bins[b];
        }
    }
    __syncthreads();
    bin = R.bin, upto = R.upto, above = R.above;
    __syncthreads();
}
__device__ __forceinline__ void pick_clear(PickRoom& R) {
    if (threadIdx.x < PICK_BINS) R.bins[threadIdx.x] = 0;
    __syncthreads();
}

// sel: the k best of the n keys key(j) >= 0, k < n, by their j in order, as qsa_radix's threshold and its ties give them.
// False (every thread alike): not found this way
template <class Key> __device__ __forceinline__ bool qsa_pick(PickRoom& R, const Key& key, int n, int k, int* sel) {
    const int tid = threadIdx.x, lane = tid & 31;
    if (n > PICK_WORDS * 32) return false;
    // the sample in bins over the eight halvings under its best
    const unsigned mine = key((int) ((unsigned) tid * (unsigned) n / QSA_SEL_THREADS));
    const unsigned best = pick_fold(R, mine, [](unsigned a, unsigned b) { return max(a, b); });
    if (best == 0) return false;
    constexpr int WIDTH = 17;   // a bin is 2^17 steps of a float, a 64th of a halving
    const unsigned low = best > ((unsigned) PICK_BINS << WIDTH) ? best - (((unsigned) PICK_BINS << WIDTH) - 1u) : 0u;
    unsigned from = 0;          // where the pass starts to keep
    int bin, upto, above;
    if (n > PICK_KEPT) {
        pick_clear(R);
        if (mine >= low) atomicAdd(&R.bins[(mine - low) >> WIDTH], 1);
        __syncthreads();
        const float share = (float) k * QSA_SEL_THREADS / (float) n;
        pick_bin(R, (int) (share + 4.f * sqrtf(share) + 8.f), bin, upto, above);
        if (bin < 0) return false;
        from = low + ((unsigned) bin << WIDTH);
    }
    if (tid == 0) R.kept = 0;
    for (int w = tid; w < (n + 31) / 32; w += QSA_SEL_THREADS) R.bits[w] = 0;
    __syncthreads();
    for (int j0 = 0; j0 < n; j0 += QSA_SEL_THREADS) {
        const int j = j0 + tid;
        const unsigned v = j < n ? key(j) : 0u;
        const bool keep = j < n && v >= from;
        const unsigned who = __ballot_sync(0xffffffffu, keep);
        if (!who) continue;
        int at = lane == 0 ? atomicAdd(&R.kept, __popc(who)) : 0;
        at = __shfl_sync(0xffffffffu, at, 0) + __popc(who & ((1u << lane) - 1u));
        if (keep && at < PICK_KEPT) R.key[at] = v, R.at[at] = (unsigned short) j;
    }
    __syncthreads();
    const int m = R.kept;
    if (m < k || m > PICK_KEPT) return false;
    // the k-th best of the kept: its bin, then the bin's own steps, until those from a value on are k
    unsigned base = max(low, from);
    int want = k, width = WIDTH;
    for (bool first = true;; first = false) {
        pick_clear(R);
        for (int i = tid; i < m; i += QSA_SEL_THREADS) {
            const unsigned v = R.key[i];
            if (v < base) continue;
            const unsigned b = (v - base) >> width;
            if (b < PICK_BINS) atomicAdd(&R.bins[b], 1);
            else if (first) atomicAdd(&R.bins[PICK_BINS - 1], 1);
        }
        __syncthreads();
        pick_bin(R, want, bin, upto, above);
        if (bin < 0 || (first && bin == PICK_BINS - 1)) return false;   // below the bins, or among those past them
        base += (unsigned) bin << width;
        if (base == 0u) return false;   // 0 marks a key that is done with, below
        if (upto == want) break;
        if (width == 0) return false;   // more keys of the k-th's own value than there is room for: the lowest of them, the long way
        want -= above;
        const int next = max(0, width - 9);
        // only this bin's keys are looked at from here on: those above it are taken already
        for (int i = tid; i < m; i += QSA_SEL_THREADS)
            if (const unsigned v = R.key[i]; v >= base && (v - base) >> width) {
                const unsigned j = R.at[i];
                atomicOr(&R.bits[j >> 5], 1u << (j & 31u));
                R.key[i] = 0u;
            }
        __syncthreads();
        width = next;
    }
    for (int i = tid; i < m; i += QSA_SEL_THREADS)
        if (R.key[i] >= base) {
            const unsigned j = R.at[i];
            atomicOr(&R.bits[j >> 5], 1u << (j & 31u));
        }
    __syncthreads();
    // the bits in order
    const int w = 2 * tid, words = (n + 31) / 32;
    unsigned a = w < words ? R.bits[w] : 0u, b = w + 1 < words ? R.bits[w + 1] : 0u;
    int out = pick_before(R, __popc(a) + __popc(b));
    for (; a; a &= a - 1u) sel[out++] = w * 32 + __ffs(a) - 1;
    for (; b; b &= b - 1u) sel[out++] = (w + 1) * 32 + __ffs(b) - 1;
    __syncthreads();
    return true;
}
