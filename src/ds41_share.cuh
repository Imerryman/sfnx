// A stage's cards share the hyper-connections and the router (FNX_DS41_SHARE=1; included by ds41_kernels.cu, inside its anonymous namespace). The
// numbers are k_hc's and k_route's, sum for sum: the same bits.
//
// Every card made all of both, since each held a row's four streams whole: 25 and 21 us a layer for the two boundaries and 33 to 59 for the
// router, whatever the cards. Here a card has the streams' own N / count columns, those whose sums it makes anyway (RING_PAIRS):
//   the sum stops half way: a sublayer's output is added up on its columns' card and goes no further;
//   that card folds it into its columns, and tells the others what they add to the row's sums: z^2 for the norm, the mixing numbers' dots;
//   with every card's z^2 it has its columns of the next sublayer's input and sends those: the split q8 row for attention, which reads nothing
//   else, fp32 for the FFN, whose router does;
//   the router's rows are dealt out too, and the logits meet on every card.
// The mixing numbers are read at the next boundary only: their Sinkhorn rounds run in spare blocks of a later launch (share_mix), in nobody's way.
//
// Words: ds41_words.cuh. A row's z^2 are read by all of a card's shares and stay until the launch behind clears them (share_mix).
constexpr int SH_THREADS = 256, SH_SLOTS = SH_THREADS / 64;   // rows side by side in a block: two warps (64 columns) a row
constexpr int SH_WORKERS = NEXP / 4;                          // on four cards a logit row each
constexpr int SH_TASKS = 2;                                   // tasks (a share, four rows) a block has at most: two cards' 160 of 16 rows
static_assert((HC_SHARES / 2) * ((MAXT + SH_SLOTS - 1) / SH_SLOTS) <= SH_TASKS * SH_WORKERS, "a block's tasks");
enum { SH_ATTN = 0, SH_FFN = 1, SH_EITHER = 2 };              // what reads the row: the split q8 row alone; the router and the experts, after this kernel's own sum
// SH_EITHER (FNX_DS41_SHARE_ONE): told by ShareArgs::ffn as it runs. A layer's two boundaries as two programs of 27 and 65 KB are each gone from the SM before the next layer has them; what they
// have in common, once, is used again after half as much other code
template <int KIND, class A, class B>
__device__ __forceinline__ void by_kind(bool ffn, A attention, B experts) {
    if constexpr (KIND == SH_ATTN) attention();
    else if constexpr (KIND == SH_FFN) experts();
    else if (ffn) experts();
    else attention();
}
struct ShareArgs {
    StageShare s;
    HcArgs h;
    RouteArgs r;
    int set;
    bool ffn;   // (SH_EITHER)
};
__device__ __forceinline__ unsigned long long* share_row(unsigned long long* words, const StageShare& s, int set, int t, int kind) {
    return words + ((size_t) set * s.rows + t) * ShareAt::WORDS + kind;
}
// what the other cards have of a pair of neighbouring columns, the even lane's word for both
__device__ __forceinline__ float take_mine(unsigned long long* p, Patience& patience) {
    float2 v = make_float2(0.0f, 0.0f);
    if (!(threadIdx.x & 1)) v = take_pair(p, patience);
    const float second = __shfl_xor_sync(FULL, v.y, 1);
    return threadIdx.x & 1 ? second : v.x;
}
// eight codes of a split q8 row a word; -128 is no code, so that no byte of one that is there is zero
__device__ __forceinline__ unsigned long long take_codes(unsigned long long* p, Patience& patience) {
    const unsigned long long bits = take_word(p, patience);
    return bits ? bits ^ 0x8080808080808080ull : 0ull;
}
__device__ __forceinline__ unsigned long long code_word(int8_t q) {
    const int lane = threadIdx.x & 31;
    unsigned lo = (lane & 7) < 4 ? (unsigned) (uint8_t) (q ^ 0x80) << 8 * (lane & 3) : 0u, hi = (lane & 7) >= 4 ? (unsigned) (uint8_t) (q ^ 0x80) << 8 * (lane & 3) : 0u;
#pragma unroll
    for (int o = 4; o; o >>= 1) lo |= __shfl_xor_sync(FULL, lo, o), hi |= __shfl_xor_sync(FULL, hi, o);
    return (unsigned long long) hi << 32 | lo;
}

template <int COUNT, int KIND>
__global__ void __launch_bounds__(SH_THREADS) k_share(ShareArgs a) {
    constexpr int OWN = HC_SHARES / COUNT, LEN = N / 2 / COUNT, STEPS = COUNT - 1, ROWS = NEXP / COUNT;
    using At = ShareAt;
    const StageShare& s = a.s;
    const HcArgs& h = a.h;
    const int T = h.T, b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, slot = warp >> 1, half = warp & 1, nt = SH_WORKERS * SH_THREADS;
    Patience patience(s.err);
    if (s.apart && b == (int) gridDim.x - 1) return witness_apart(s.turns, s.card, COUNT, KIND == SH_FFN || a.ffn ? WITNESS_FFN : WITNESS_ATTENTION, s.use, patience);
    if constexpr (KIND != SH_ATTN)
        if (b == SH_WORKERS) {   // the router's last part, as k_route's last block has it (and attention's boundary has no such block)
            __shared__ bool missing;
            if (!tid) missing = false;
            __syncthreads();
            for (int i = tid; i < T * NEXP; i += SH_THREADS) {   // a logit and the first term of its choice (RouteArgs::soft) a word
                // (this card's own of the first row say that some of the request is written: release and acquire)
                const bool writes = a.r.base && i < NEXP && i / ROWS == s.card;
                const float2 v = take_pair<AT_REQUEST>(share_row(s.words, s, a.set, i / NEXP, At::LOGIT) + i % NEXP, patience, writes);
                a.r.logits[i] = v.x, a.r.soft[i] = v.y;
            }
            if (patience.lost || *static_cast<const volatile unsigned*>(s.err)) missing = true;   // (or one of the other blocks', which flagged it before its first logit)
            __threadfence();
            __syncthreads();
            RouteArgs r = a.r;
            if (missing) r.base = nullptr;   // no request to the CPU from a row that is not whole; the wait for its answer sees the flag (k_tier_wait_add)
            route_block<NEXP, TOPK, true>(r);
            return;
        }
    __shared__ float fs[HC_MIX * HC * HC_COLS];              // a share's columns of fn: [mix][stream][column]
    __shared__ float red[SH_TASKS][SH_SLOTS][2][HC_V];       // the sums of a task's rows, by half
    __shared__ float zsum[SH_SLOTS][2];
    const bool mixing = h.fn != nullptr, writing = h.y != nullptr;
    const int tasks = OWN * ((T + SH_SLOTS - 1) / SH_SLOTS), col0 = s.card * (N / COUNT);
    // ---------------- ahead of the words: the first task's columns of fn, and my part of the others' chunks (pairs' first loop)
    static_assert(HC * HC_COLS == SH_THREADS, "a thread has one column of one stream, for every mixing number");
    const float* fn = h.fn + (size_t) (tid / HC_COLS) * N + col0 + tid % HC_COLS;   // (its 24 lie D apart: one address)
    float f[HC_MIX];
    if (mixing && b < tasks) {
        const float* from = fn + b % OWN * HC_COLS;
#pragma unroll
        for (int m = 0; m < HC_MIX; ++m) f[m] = matrix(from + (size_t) m * D, h.once);
    }
    const size_t in0 = (size_t) a.set * STEPS * s.in_rows * LEN;
    const bool ffn = KIND == SH_FFN || (KIND == SH_EITHER && a.ffn);
    if (ffn) {
        const float2* y = reinterpret_cast<const float2*>(h.y);
        for (int e = b * SH_THREADS + tid; e < STEPS * T * LEN; e += nt) {
            const int row = e / LEN, j = e - row * LEN, k = row / T, t = row - k * T, c = (s.card + STEPS - k) % COUNT;
            const float2 v = y[(size_t) t * (N / 2) + c * LEN + j];
            put_pair(s.peer_in[c] + in0 + ((size_t) k * s.in_rows + t) * LEN + j, v.x, v.y, s.err);
        }
    }
    // ---------------- my shares: the write, the row's sums, and with all of them my columns of what the next sublayer reads
    for (int q = b, n = 0; q < tasks; q += SH_WORKERS, ++n) {
        const int share = q % OWN, t = q / OWN * SH_SLOTS + slot, c = half * 32 + lane, e = col0 + share * HC_COLS + c;
        const bool on = t < T;
        if (mixing) {
            if (n) {
                const float* from = fn + share * HC_COLS;
#pragma unroll
                for (int m = 0; m < HC_MIX; ++m) f[m] = matrix(from + (size_t) m * D, h.once);
            }
#pragma unroll
            for (int m = 0; m < HC_MIX; ++m) fs[m * SH_THREADS + tid] = f[m];
        }
        const float* mix = h.mix + (size_t) t * HC_MIX;
        float X[HC], z = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) X[k] = 0.0f;
        if (on) {
            float* Rt = h.R + (size_t) t * D;
#pragma unroll
            for (int k = 0; k < HC; ++k) X[k] = Rt[k * N + e];
            if (writing) {
                float y = h.y[(size_t) t * h.ys + e];
                if (ffn) {
#pragma unroll
                    for (int k = 0; k < STEPS; ++k) y += take_mine(s.in + in0 + ((size_t) k * s.in_rows + t) * LEN + (share * HC_COLS + c) / 2, patience);
                }
                hc_fold(X, mix, y);
#pragma unroll
                for (int k = 0; k < HC; ++k) Rt[k * N + e] = X[k];
            }
            z = hc_collapse(mix + MIX_PRE, X);
            const float zz = wsum(__fmul_rn(z, z));   // (k_hc's square is rounded before its sum too)
            if (lane == 0) zsum[slot][half] = zz;
        }
        __syncthreads();
        if (on && half == 0 && lane < COUNT) put_pair<AT_BOUNDARY>(share_row(s.peer[lane], s, a.set, t, At::Z) + s.card * OWN + share, zsum[slot][0] + zsum[slot][1], 0.0f, s.err, !s.apart && !t && !share);   // (the witness, ds41_words.cuh)
        if (mixing && on) {   // while the z^2 of the others are on their way
            float v[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = 0.0f;
            float sq = 0.0f;
#pragma unroll
            for (int k = 0; k < HC; ++k) sq += X[k] * X[k];
            v[HC_SQ] = sq;
#pragma unroll
            for (int m = 0; m < HC_MIX; ++m) {
                float d = 0.0f;
#pragma unroll
                for (int k = 0; k < HC; ++k) d += fs[(m * HC + k) * HC_COLS + c] * X[k];
                v[HC_DOT + m] = d;
            }
            const float tot = wsum_scatter32(v);
            if (lane < HC_V) red[n][slot][half][lane] = tot;
        }
        if (on) {
            float zs = 0.0f;
            for (int i = lane; i < HC_SHARES; i += 32) zs += pair_of(peek_word<AT_BOUNDARY>(share_row(s.words, s, a.set, t, At::Z) + i, patience, !s.apart && !t && i % OWN == 0)).x;
            zs = wsum(zs);
            const float x = z * (rsqrtf(zs / (float) N + h.eps) * h.norm[e]);
            const size_t qb = (size_t) t * (N / 32) + e / 32, at = (size_t) t * N + e;
            by_kind<KIND>(ffn, [&] {
                const float amax = wmax(fabsf(x)), d = amax / 127.0f, scale = __half2float(__float2half(d));
                const int8_t code = amax == 0.0f ? 0 : (int8_t) roundf(x / d);
                h.tq[at] = code;
                if (lane == 0) h.td[qb] = scale;
                const unsigned long long w = code_word(code);
#pragma unroll
                for (int k = 1; k < COUNT; ++k) {
                    unsigned long long* to = share_row(s.peer[(s.card + k) % COUNT], s, a.set, t, At::X);
                    if ((lane & 7) == 0) *(volatile unsigned long long*) (to + e / 8) = w;
                    if (lane == 0) put_pair(to + N / 8 + e / 32, scale, 0.0f, s.err);
                }
            }, [&] {
                h.x[at] = x;
                q8_put(x, h.xq + qb, h.tq + (at - lane), h.td + qb);
                const float second = __shfl_xor_sync(FULL, x, 1);
                if (!(lane & 1)) {
#pragma unroll
                    for (int k = 1; k < COUNT; ++k) put_pair(share_row(s.peer[(s.card + k) % COUNT], s, a.set, t, At::X) + e / 2, x, second, s.err);
                }
            });
        }
        __syncthreads();   // fs, red and zsum are free
    }
    // ---------------- the other cards' columns, a warp 32 of them
    for (int i = b * (SH_THREADS / 32) + warp; i < T * (N / 32); i += nt / 32) {
        const int t = i / (N / 32), q = i % (N / 32);
        if (q * 32 >= col0 && q * 32 < col0 + N / COUNT) continue;
        unsigned long long* from = share_row(s.words, s, a.set, t, At::X);
        by_kind<KIND>(ffn, [&] {
            if (lane < 4) reinterpret_cast<unsigned long long*>(h.tq + (size_t) t * N + q * 32)[lane] = take_codes(from + q * 4 + lane, patience);
            if (lane == 4) h.td[(size_t) t * (N / 32) + q] = take_pair(from + N / 8 + q, patience).x;
        }, [&] {
            const float x = take_mine(from + (q * 32 + lane) / 2, patience);
            h.x[(size_t) t * N + q * 32 + lane] = x;
            q8_put(x, h.xq + (size_t) t * (N / 32) + q, h.tq + (size_t) t * N + q * 32, h.td + (size_t) t * (N / 32) + q);
        });
    }
    if constexpr (KIND != SH_ATTN) if (ffn) {
        // the whole row is here. (A block that needs no other card's words comes at once and waits for those that wait for a late card.) If not, nobody reads it: its
        // logits go out as zeros (the other cards have given up on them by then and flagged themselves), and the router's last block finds this card flagged and asks the CPU for nothing
        const bool whole = grid_sync(s.bar, s.err, SH_WORKERS, Patience::ALL + 2000000000LL);
        const RouteArgs& r = a.r;
        // the request's rows on their way to the host; fenced below, before a word that the router's last block waits for. Not once this card has flagged anything: the host may still be at a request
        // that it has given up on, and a later one falls into the same slot. The wait that gives up has flagged it before anything behind it starts, in this window or in those that follow; a flag that
        // comes from elsewhere while the rows are on their way does not stop them, and need not: nobody has given up on this request (k_route has the same)
        if (r.base && whole && !*static_cast<const volatile unsigned*>(s.err)) {
            const uint32_t seq = *r.tag * 64u + (uint32_t) r.call;
            int4* to = reinterpret_cast<int4*>(r.L.q8(r.L.req(r.base, r.L.slot_of(seq))));
            for (int i = b * SH_THREADS + tid; i < T * (int) (r.L.q8_row() / 16); i += nt) to[i] = __ldcg(r.xq + i);
        }
        // my rows of the logits: route_logits' sums, two warps a row of weights and four rows of x side by side
        __shared__ float part[MAXT][2];
        static_assert(SH_WORKERS <= ROWS, "every block that writes some of the request has a row of logits to release it with (docs/ds41-one-fence.md)");
        for (int row = b; row < ROWS; row += SH_WORKERS) {
            const int e = s.card * ROWS + row;
            const auto* w4 = static_cast<const uint2*>(r.W) + (size_t) e * (N / 4) + half * RT_NC * 32;
            uint2 wv[RT_NC];
#pragma unroll
            for (int i = 0; i < RT_NC; ++i) wv[i] = r.once ? weight8(w4 + i * 32 + lane, true) : __ldg(w4 + i * 32 + lane);
            for (int t = slot; t < T; t += SH_SLOTS) {
                const float4* x4 = reinterpret_cast<const float4*>(h.x + (size_t) t * N) + half * RT_NC * 32;
                float p = 0.0f;
                if (whole)
#pragma unroll
                for (int i = 0; i < RT_NC; ++i) {
                    const float4 v = __ldcg(x4 + i * 32 + lane), w = weights4(wv[i]);   // (other blocks have just written it)
                    p += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
                }
                p = wsum(p);
                if (lane == 0) part[t][half] = p;
            }
            if (r.base && row == b && !r.one_fence) __threadfence_system();   // every thread that wrote some of the request, before its block says that a row of logits is done (one_fence: the word below is a release behind the barrier)
            __syncthreads();
            if (tid < T * COUNT) {
                const float v = part[tid / COUNT][0] + part[tid / COUNT][1];
                put_pair<AT_REQUEST>(share_row(s.peer[tid % COUNT], s, a.set, tid / COUNT, At::LOGIT) + e, v, sqrt_softplus(v), s.err, r.base && tid == s.card);   // (behind this block's part of the request)
            }
            __syncthreads();
        }
    }
    // ---------------- last, since nobody waits for them yet: what my shares add to the mixing numbers
    if (mixing)
        for (int q = b, n = 0; q < tasks; q += SH_WORKERS, ++n) {
            const int share = q % OWN, t0 = q / OWN * SH_SLOTS;
            for (int i = tid; i < SH_SLOTS * SHARE_DOTS; i += SH_THREADS) {
                const int k = i / SHARE_DOTS, j = i % SHARE_DOTS * 2;
                if (t0 + k >= T) continue;
                const float x = red[n][k][0][j] + red[n][k][1][j], y = red[n][k][0][j + 1] + red[n][k][1][j + 1];
#pragma unroll
                for (int c = 0; c < COUNT; ++c) put_pair(share_row(s.peer[c], s, a.set, t0 + k, At::DOT) + (s.card * OWN + share) * SHARE_DOTS + i % SHARE_DOTS, x, y, s.err);
            }
        }
}

// ---- the mixing numbers of row t from every share's sums: k_hc's last part, by a block of 256 threads of the next launch or a later one; the row's z^2 go with them
struct ShareMix {
    StageShare s;
    const float *scale = nullptr, *base = nullptr;
    float* mix = nullptr;
    float eps = 0.0f, hc_eps = 0.0f;
    int set = 0, T = 0;
};
__device__ __forceinline__ void share_mix(const ShareMix& a, int t) {
    __shared__ float msum[HC_THREADS / 32][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    Patience patience(a.s.err);
    unsigned long long *dots = share_row(a.s.words, a.s, a.set, t, ShareAt::DOT), *z = share_row(a.s.words, a.s, a.set, t, ShareAt::Z);
    for (int i = threadIdx.x; i < HC_SHARES; i += SH_THREADS) *static_cast<volatile unsigned long long*>(z + i) = 0ull;
    for (int g = warp; g < HC_THREADS / 32; g += SH_THREADS / 32) {   // k_hc's warp g: shares 5 g .. 5 g + 4
        float acc = 0.0f;
#pragma unroll
        for (int q = HC_SPW * g; q < HC_SPW * (g + 1); ++q) {
            float2 v = make_float2(0.0f, 0.0f);   // (take_mine's, for the lanes that have a word)
            if (lane < 2 * SHARE_DOTS && !(lane & 1)) v = take_pair(dots + q * SHARE_DOTS + lane / 2, patience);
            const float second = __shfl_xor_sync(FULL, v.y, 1);
            if (lane < HC_V) acc += lane & 1 ? second : v.x;
        }
        msum[g][lane] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = 0.0f;
        if (lane < HC_V)
            for (int w = 0; w < HC_THREADS / 32; ++w) tot += msum[w][lane];
        const float sq = __shfl_sync(FULL, tot, HC_SQ);
        const float mv = __shfl_sync(FULL, tot, (HC_DOT + lane) & 31) * rsqrtf(sq / (float) D + a.eps);
        const float v = hc_split<true>(mv, a.scale, a.base, a.hc_eps);
        if (lane < HC_MIX) a.mix[(size_t) t * HC_MIX + lane] = v;
    }
}

__global__ void __launch_bounds__(SH_THREADS) k_share_mixes(ShareMix m) { share_mix(m, blockIdx.x); }

// ---- a sublayer's output added up on its columns' card, and no further (pairs' first two loops); then the mixing numbers of the boundary before
template <int COUNT, bool FROM>   // FROM: the sublayer's output is not in x yet but as moe_combine finds it
__global__ void __launch_bounds__(SH_THREADS) k_share_sum(StageShare s, float* x, int T, int set, int workers, ShareMix m, Combine f) {
    constexpr int LEN = N / 2 / COUNT, STEPS = COUNT - 1;
    const int b = blockIdx.x, tid = threadIdx.x, nt = workers * SH_THREADS;
    Patience patience(s.err);
    if (s.apart && b == (int) gridDim.x - 1) return witness_apart(s.turns, s.card, COUNT, WITNESS_SUM, s.use, patience);
    if (b >= workers) return share_mix(m, b - workers);
    const size_t in0 = (size_t) set * STEPS * s.in_rows * LEN;
    float2* v = reinterpret_cast<float2*>(x);
    const auto own = [&](int t, int w) {   // k_combine's sum for two columns
        if constexpr (!FROM) return v[(size_t) t * (N / 2) + w];
        else {
            float2 acc = *reinterpret_cast<const float2*>(f.sh + (size_t) t * f.shs + 2 * w);
            const unsigned has = f.gmask[t];
#pragma unroll
            for (int k = 0; k < TOPK; ++k)
                if (has >> k & 1u) {
                    const float2 p = *reinterpret_cast<const float2*>(f.part + ((size_t) t * TOPK + k) * f.ps + 2 * w);
                    acc.x += p.x, acc.y += p.y;
                }
            return acc;
        }
    };
    for (int e = b * SH_THREADS + tid; e < STEPS * T * LEN; e += nt) {
        const int row = e / LEN, j = e - row * LEN, k = row / T, t = row - k * T, c = (s.card + STEPS - k) % COUNT;
        const float2 mine = own(t, c * LEN + j);
        put_pair<AT_SUM>(s.peer_in[c] + in0 + ((size_t) k * s.in_rows + t) * LEN + j, mine.x, mine.y, s.err, !s.apart && !t && !j);
    }
    for (int e = b * SH_THREADS + tid; e < T * LEN; e += nt) {
        const int t = e / LEN, j = e - t * LEN;
        float2 sum = own(t, s.card * LEN + j);
#pragma unroll
        for (int k = 0; k < STEPS; ++k) {
            const float2 other = take_pair<AT_SUM>(s.in + in0 + ((size_t) k * s.in_rows + t) * LEN + j, patience, !s.apart && !t && !j);
            sum.x += other.x, sum.y += other.y;
        }
        v[(size_t) t * (N / 2) + s.card * LEN + j] = sum;
    }
}

// ---- where a layer of the other kind follows (Engram's, those whose rows the draft taps), or the window's end: every card's columns of the streams on
// all of them
template <int COUNT>
__global__ void __launch_bounds__(SH_THREADS) k_share_streams(StageShare s, float* R, int T) {
    constexpr int LEN = N / 2 / COUNT;
    const int data = gridDim.x - s.apart, tid = blockIdx.x * SH_THREADS + threadIdx.x, nt = data * SH_THREADS;
    float2* r = reinterpret_cast<float2*>(R);
    Patience patience(s.err);
    if ((int) blockIdx.x == data) return witness_apart(s.turns, s.card, COUNT, WITNESS_STREAMS, s.use, patience);
    for (int e = tid; e < T * HC * LEN; e += nt) {
        const size_t at = (size_t) (e / LEN) * (N / 2) + s.card * LEN + e % LEN;
        const float2 v = r[at];
#pragma unroll
        for (int k = 1; k < COUNT; ++k) put_pair<AT_STREAMS>(s.peer_streams[(s.card + k) % COUNT] + at, v.x, v.y, s.err, !s.apart && !e);   // (a witness too: no boundary follows before the next one writes its z^2 again)
    }
    for (int e = tid; e < T * HC * (N / 2); e += nt) {
        const int j = e % (N / 2);
        if (j < s.card * LEN || j >= (s.card + 1) * LEN) r[e] = take_pair<AT_STREAMS>(s.streams + e, patience, !s.apart && e < N / 2 && j % LEN == 0);
    }
}
