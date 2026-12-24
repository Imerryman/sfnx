// A layer's sum over a stage's four cards with the CPU's part in it (FNX_DS41_ANSWER_SHARE=1), for a launch of one kernel in place of two.
//
// Without it the ring gives every card the whole sum of the cards' parts (ds41_ring.cuh, mode 3), and then each of the four fetches the whole of the CPU's answer over its line to the host and adds it. But each card
// has a quarter of that sum finished before anybody else does, and hands it to the others: here it adds the CPU's part to its quarter first, so it fetches a quarter of the answer, and the sum that goes round is the
// layer's. The numbers and their order are the same: ((the cards' parts) + the first socket's) + the second's.
//
// The words between the cards are the ring's, by its rules (ds41_words.cuh), with the witness in a block of its own. While a card waits for the CPU the others wait for its quarter: as long as the pool's own limit
// (2 s), which is less than their patience (10 s). A card without an answer flags itself as ever and sends its quarter all the same, so nobody is left standing; the window fails by its error word.
// Included by one source that has the pool's kernels (ds41_tier.cu), and by the test.
#pragma once
#include "ds41_ring.cuh"
#include "tier_kernels.cuh"

namespace fnx::ds41 {
namespace ring_detail {
constexpr int POLLS = tier::WAIT_BLOCKS;   // blocks that look at the host's memory; the others wait for what the first one saw, in the card's own
// Whether the answer of call `seq` is there. seen: a word of this card; the first block leaves `seq` there, or ~seq if there will be none
__device__ __forceinline__ int answer_state(const tier::CallDev& c, const cpu::MbRespHead* a, uint32_t seq, unsigned* seen, unsigned* err, unsigned long long limit_ns) {
    const bool first = blockIdx.x == 0, look = blockIdx.x < POLLS;
    const auto now = [&]() -> int {
        if (look) return tier::wait_state(tier::ld_acquire_sys(&a->seq), seq);
        unsigned got;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(got) : "l"(seen) : "memory");
        return got == seq ? tier::W_DONE : got == ~seq ? tier::W_ABORT : tier::W_PENDING;
    };
    const unsigned long long t0 = tier::tier_clock();
    int s = now();
    const bool waited = s == tier::W_PENDING;
    while (s == tier::W_PENDING) {
        __nanosleep(64);
        s = now();
        if (s == tier::W_PENDING && (tier::tier_clock() - t0 > limit_ns || *static_cast<const volatile unsigned*>(err))) s = -1;
    }
    if (s != tier::W_DONE) {
        atomicOr(err, s == tier::W_ABORT ? tier::ERR_ABORT : tier::ERR_TIMEOUT);
        if (first && c.stats) atomicExch(&c.stats[tier::S_LAST_ERR], s == tier::W_ABORT ? (unsigned long long) *(const volatile uint32_t*) &a->err : 0xffffull);
    }
    if (first) {
        const unsigned word = s == tier::W_DONE ? seq : ~seq;
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(seen), "r"(word) : "memory");
        if (c.stats) {
            const unsigned long long dt = tier::tier_clock() - t0;
            atomicAdd(&c.stats[tier::S_WAIT_NS], dt);
            if (waited) atomicAdd(&c.stats[tier::S_WAITS], 1ull);
            if (c.lstats) atomicAdd(&c.lstats[tier::L_WAIT_NS], dt);
        }
    }
    return s;
}
// pairs<4> of ds41_ring.cuh, T = 3 .. MAXT rows: a thread has one word of its card's own quarter at most, and that one waits for the CPU
static __global__ void __launch_bounds__(256) pairs_answer(StageRing r, float* x, int T, int call, tier::CallDev c, unsigned long long limit_ns, unsigned* seen) {
    constexpr int COUNT = 4, WORDS = N / 2, LEN = WORDS / COUNT, STEPS = COUNT - 1;
    __shared__ int state;
    __shared__ uint32_t shown;
    const size_t in0 = size_t(call & 1) * STEPS * r.pitch * LEN, ag0 = size_t(call & 1) * r.pitch * WORDS;
    const int data = gridDim.x - 1, tid = blockIdx.x * blockDim.x + threadIdx.x, nt = data * blockDim.x, lo = r.card * LEN;
    float2* v = reinterpret_cast<float2*>(x);
    Patience patience(r.err);
    if ((int) blockIdx.x == data) return witness_apart(r.turns, r.card, COUNT, call & 1, call, patience);
    for (int e = tid; e < STEPS * T * LEN; e += nt) {   // my part of the others' chunks
        const int row = e / LEN, j = e - row * LEN, s = row / T, t = row - s * T, to = (r.card + STEPS - s) % COUNT;
        const float2 mine = v[size_t(t) * WORDS + to * LEN + j];
        put_pair(r.peer_in[to] + in0 + (size_t(s) * r.pitch + t) * LEN + j, mine.x, mine.y, r.err);
    }
    if (int(blockIdx.x * blockDim.x) < T * LEN) {   // (the same for a whole block) my chunk, for everybody
        const bool own = tid < T * LEN;
        const int t = own ? tid / LEN : 0, j = own ? tid - t * LEN : 0;
        const size_t at = size_t(t) * WORDS + lo + j;
        float2 sum = make_float2(0.f, 0.f);
        if (own) {
            sum = v[at];
#pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                const float2 other = take_pair(r.in + in0 + (size_t(s) * r.pitch + t) * LEN + j, patience);
                sum.x += other.x, sum.y += other.y;
            }
        }
        const int asked = *c.nent;
        if (asked < 0) {   // (the request did not fit: nobody was asked)
            if (tid == 0) atomicOr(r.err, tier::ERR_ABORT);
        } else if (asked) {
            const uint32_t seq = tier::call_seq((uint32_t) c.ctl[1], c.call);
            const cpu::MbRespHead* a = c.L.resp(c.box, c.L.slot_of(seq));
            if (threadIdx.x == 0) {
                state = answer_state(c, a, seq, seen, r.err, limit_ns);
                shown = state == tier::W_DONE ? *(const volatile uint32_t*) &a->rows : 0u;
            }
            __syncthreads();
            if (state == tier::W_DONE && own && (shown >> t & 1u))
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const float2 q = __ldcv(reinterpret_cast<const float2*>(c.L.part(const_cast<cpu::MbRespHead*>(a), p, t)) + lo + j);
                    sum.x += q.x, sum.y += q.y;
                }
        }
        if (own) {
            v[at] = sum;
#pragma unroll
            for (int k = 1; k < COUNT; ++k) put_pair(r.peer_ag[(r.card + k) % COUNT] + ag0 + at, sum.x, sum.y, r.err);
        }
    }
    for (int e = tid; e < T * WORDS; e += nt) {   // a word is here once its card has had my part of it: x is free to take it
        const int j = e % WORDS;
        if (j < lo || j >= lo + LEN) v[e] = take_pair(r.ag + ag0 + e, patience);
    }
}
}  // namespace ring_detail
constexpr int ANSWER_ROWS = 3;   // from so many rows on; below them the shared layers have a way of their own (FNX_DS41_SHARE)
inline bool answer_shared(const StageRing& r, int T) { return r.count == 4 && r.mode == RING_PAIRS && r.apart && T >= ANSWER_ROWS && T <= MAXT; }
// stage_sum(r, x, T, tag, call) and then c's answer added to all of x, on every card of the stage. seen: [1] on this card, nobody else's
inline void stage_sum_answer(const StageRing& r, float* x, int T, const unsigned* tag, int call, const tier::CallDev& c, unsigned long long limit_ns, unsigned* seen, cudaStream_t st) {
    if (!answer_shared(r, T) || r.card < 0 || r.card >= r.count || T > r.pitch || call < 0 || call >= 255 || !r.in || !r.ag || !r.err || !tag || !x || !seen || !c.nent || !c.ctl || !c.box || (c.parts ? c.parts : c.L.parts) != 2 ||
        c.L.n_out != N)
        throw std::runtime_error("ds41 stage ring with the CPU's answer: invalid geometry or buffers");
    for (int k = 0; k < r.count; ++k)
        if (!r.peer_in[k] || !r.peer_ag[k]) throw std::runtime_error("ds41 stage ring with the CPU's answer: a peer's buffers missing");
    StageRing q = r;
    q.turns.tag = tag;
    ring_detail::pairs_answer<<<std::min(40, T * (N / 2) / 256) + 1, 256, 0, st>>>(q, x, T, call, c, limit_ns, seen);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
}  // namespace fnx::ds41
