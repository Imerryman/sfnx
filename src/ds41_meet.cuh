// The comparison behind each step of the drafter's chain when it runs over a stage's cards (ds41_draft_cards.hpp; included by ds41_dspark.cu inside its namespace, and by tools/ds41_meet_test.cpp, which runs this text for
// four cards at once without one). Needs draft_key and its like, Patience (ds41_words.cuh).
__device__ __forceinline__ unsigned take_tagged(const unsigned long long* p, unsigned tag, Patience& patience) {
    for (;;) {
        const unsigned long long w = *static_cast<const volatile unsigned long long*>(p);
        if ((unsigned) (w >> 32) == tag) return (unsigned) w;
        if (patience.out()) return 0u;
    }
}
// A block a lane. best: [L][blocks], this card's keys of step i. conf, conf_h, drafts, confo: on the drafter's card, null on the others. The confidence is k_ds_pick's, sum for sum: it hangs on the word before this step
__global__ void __launch_bounds__(MEET_ROW) k_ds_meet(DsMeet m, const unsigned long long* best, int blocks, int i, const float* conf, const float* conf_h, int* drafts, float* confo) {
    __shared__ unsigned long long own[MEET_ROW / 32];
    __shared__ unsigned said[MEET_CARDS][3];
    const int l = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint16_t* const row = m.e + (size_t) l * 256;
    if (conf && warp == 0) {
        float c = 0.0f;
        for (int r = lane; r < 256; r += 32) c += conf[N + r] * bf16f(row[r]);
        c = wsum(c);
        if (lane == 0) confo[l * DS_BLOCK + i] = conf_h[l * DS_BLOCK + i] + c;
    }
    unsigned long long b = 0ull;
    for (int k = tid; k < blocks; k += MEET_ROW) b = max(b, best[(size_t) l * blocks + k]);
#pragma unroll
    for (int o = 16; o; o >>= 1) b = max(b, __shfl_xor_sync(FULL, b, o));
    if (lane == 0) own[warp] = b;
    __syncthreads();
    for (int w = 0; w < MEET_ROW / 32; ++w) b = max(b, own[w]);
    const unsigned mine = reinterpret_cast<const unsigned*>(m.w1 + (size_t) (draft_word(b) - m.v0) * 256)[tid];   // (two of the row's values)
    const unsigned tag = meet_tag(*m.pass, i);
    const unsigned head[3] = {(unsigned) (b >> 32), (unsigned) b, *static_cast<const volatile unsigned*>(m.err)};
    for (int c = 1; c < m.count; ++c) {
        const int to = (m.card + c) % m.count;
        volatile unsigned long long* p = m.peer[to] + meet_at(i, l, m.card);
        if (tid < 3) p[tid] = (unsigned long long) tag << 32 | head[tid];
        p[3 + tid] = (unsigned long long) tag << 32 | mine;
    }
    Patience patience(m.err);
    if (tid < m.count * 3) said[tid / 3][tid % 3] = tid / 3 == m.card ? head[tid % 3] : take_tagged(m.box + meet_at(i, l, tid / 3) + tid % 3, tag, patience);
    __syncthreads();
    int win = m.card;
    unsigned wrong = 0u;
    for (int c = 0; c < m.count; ++c) {
        const unsigned long long k = (unsigned long long) said[c][0] << 32 | said[c][1];
        if (k > b) b = k, win = c;
        wrong |= said[c][2];
    }
    if (tid == 0 && wrong) atomicOr(m.err, 1u);   // (somebody has given up on somebody: nobody's word counts any more)
    reinterpret_cast<unsigned*>(row)[tid] = win == m.card ? mine : take_tagged(m.box + meet_at(i, l, win) + 3 + tid, tag, patience);
    if (tid == 0 && drafts) drafts[l * DS_BLOCK + i] = draft_word(b);
}
// Behind the last step, one block on every card: the others are through and say so to the drafter's card, with their error word as their last step has left it; that one waits for them all. A launch of its own, so all that the
// steps wrote on that card comes before the word (the stream's order, and the fence), and what the drafter's card sends to it in a later launch comes behind
__global__ void k_ds_meet_end(DsMeet m) {
    const int c = threadIdx.x;
    const unsigned tag = meet_tag(*m.pass, DS_BLOCK);
    if (m.card) {
        if (c) return;
        const unsigned err = *static_cast<const volatile unsigned*>(m.err);
        __threadfence_system();
        *static_cast<volatile unsigned long long*>(m.peer[0] + meet_end_at(m.card)) = (unsigned long long) tag << 32 | err;
        return;
    }
    if (!c || c >= m.count) return;
    Patience patience(m.err);
    if (take_tagged(m.box + meet_end_at(c), tag, patience)) atomicOr(m.err, 1u);
    __threadfence_system();
}
