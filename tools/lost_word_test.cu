// lost_word_test [N [there]]: what a card that never launches costs the others (src/lost_word.cuh), on NCARD cards, without a model.
// Four exchanges as a window (or a prompt chunk) makes them: sums around the ring in fp16 and in fp32 words, a chunk's ring
// with a flag a block, and attention's merge. For each:
//   there    every card: no error, and the sums the same bits on every card
//   missing  N in a row (default 96, a window's sums) with one card out, the first and then the last: the card behind it says
//            so (err's bit 1), and they are over in the time one lost word takes and not in that of every word
//   again    after a clear with every card: the bits there were before
// "there": that part alone, 40 times: the median time and a hash of the sums, to set beside another build's
// The direct sums have their own such test (sum_direct_test), the selection's gather qsa_split_test. Exit 1 at the first
// that is not so. At the full time for every word one exchange alone takes some 20 s, and N of them an hour: one is tried first.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/kernels.hpp"

using namespace fnx;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
template <class T> T* dmake(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "memset");
    return p;
}

constexpr int CHUNK = 64;   // the chunk ring's rows: more than a window's
enum Kind { FP16, FP32, FLAGS, MERGE, KINDS };
const char* const NAME[KINDS] = {"the ring, fp16 words", "the ring, fp32 words", "a chunk's ring", "attention's merge"};

struct Card {
    cudaStream_t st = nullptr;
    Ring ring[3];
    AttRing att;
    RingMoe m;
    float *x = nullptr, *qg = nullptr, *scratch = nullptr, *out = nullptr;
    unsigned *tag = nullptr, *err = nullptr;
};
std::vector<Card> cards(NCARD);
int rows_of(Kind k) { return k == FLAGS ? CHUNK : k == MERGE ? std::min(4, attn_rows()) : 1; }

void on(int c) { ck(cudaSetDevice(c), "set"); }
// what was copied or set outside the cards' streams is there: their kernels do not wait for the default stream
void there() { ck(cudaDeviceSynchronize(), "sync"); }

void random(float* to, size_t n, float lo, float hi, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n);
    for (float& f : v) f = u(rng);
    ck(cudaMemcpy(to, v.data(), n * 4, cudaMemcpyHostToDevice), "random");
}

void clear() {
    static unsigned tag = 0;
    tag += 2;
    for (int c = 0; c < NCARD; ++c) {
        Card& k = cards[(size_t) c];
        on(c);
        for (Ring& r : k.ring) {
            ck(cudaMemset(r.in, 0, ring_in_words(r.rows) * 8), "clear");
            ck(cudaMemset(r.ag, 0, ring_ag_words(r.rows) * 8), "clear");
            if (r.flags) ck(cudaMemset(r.flags, 0, ring_flag_words() * 4), "clear");
        }
        ck(cudaMemset(k.att.in, 0, att_ring_words() * 8), "clear");
        ck(cudaMemset(k.err, 0, 4), "clear");
        ck(cudaMemcpy(k.tag, &tag, 4, cudaMemcpyHostToDevice), "tag");
        there();
    }
}

// n exchanges in a row on every card but `out`; the seconds until all of them are through
double run(Kind kind, int n, int out) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int call = 0; call < n; ++call)
        for (int c = 0; c < NCARD; ++c) {
            if (c == out) continue;
            Card& k = cards[(size_t) c];
            on(c);
            if (kind == MERGE) attn_finish(k.qg, k.out, k.att, k.tag, call, rows_of(kind), k.scratch, k.st);
            else ring_sum(k.ring[kind], k.x, rows_of(kind), k.tag, call, k.st, k.m);
        }
    for (int c = 0; c < NCARD; ++c)
        if (c != out) on(c), ck(cudaStreamSynchronize(cards[(size_t) c].st), "wait");
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
unsigned err(int c) {
    unsigned e = 0;
    ck(cudaMemcpy(&e, cards[(size_t) c].err, 4, cudaMemcpyDeviceToHost), "err");
    return e;
}
// what each card has of it
std::vector<std::vector<float>> results(Kind kind) {
    std::vector<std::vector<float>> v;
    for (int c = 0; c < NCARD; ++c) {
        const size_t n = kind == MERGE ? (size_t) rows_of(kind) * (qhead_hi(NCARD, c) - qhead_lo(NCARD, c)) * HD : (size_t) rows_of(kind) * N;
        v.emplace_back(n);
        ck(cudaMemcpy(v.back().data(), kind == MERGE ? cards[(size_t) c].out : cards[(size_t) c].x, n * 4, cudaMemcpyDeviceToHost), "result");
        check(err(c) == 0, "card " + std::to_string(c) + ": error bits " + std::to_string(err(c)) + " with every card there");
        if (kind != MERGE) check(!std::memcmp(v[0].data(), v.back().data(), n * 4), "card " + std::to_string(c) + " has another sum");
    }
    return v;
}

void there_alone(Kind kind, int n) {
    std::vector<double> took;
    unsigned long long h = 1469598103934665603ull;
    for (int i = 0; i < 40; ++i) {
        clear();
        took.push_back(run(kind, n, -1));
        for (const auto& card : results(kind))
            for (float f : card) {
                unsigned u;
                std::memcpy(&u, &f, 4);
                h = (h ^ u) * 1099511628211ull;
            }
    }
    std::sort(took.begin(), took.end());
    std::printf("%-22s %d in a row in %.3f ms (%.3f to %.3f), sums %016llx\n", NAME[kind], n, 1e3 * took[20], 1e3 * took[2], 1e3 * took[37], h);
}

void test(Kind kind, int n) {
    clear();
    const double well = run(kind, n, -1);
    const auto want = results(kind);
    double worst = 0;
    clear();
    if (const double s = run(kind, 1, 0); s > 8) throw std::runtime_error("card 0 out: one alone took " + std::to_string(s) + " s, " + std::to_string(n) + " are not tried");
    for (int out = 0; out < NCARD; out += NCARD - 1) {
        clear();
        const double s = run(kind, n, out);
        const int behind = (out + 1) % NCARD;
        check(err(behind) & 1u, "card " + std::to_string(out) + " out: card " + std::to_string(behind) + " does not say that a word never came");
        check(s > 2, "card " + std::to_string(out) + " out: given up on after " + std::to_string(s) + " s");
        check(s < 8, "card " + std::to_string(out) + " out: " + std::to_string(n) + " took " + std::to_string(s) + " s");
        worst = std::max(worst, s);
        clear();
        run(kind, n, -1);
        check(results(kind) == want, "after card " + std::to_string(out) + " was out and a clear: other bits than before");
    }
    std::printf("%-22s %d in a row in %.2f ms; with a card out at most %.2f s, then right again: ok\n", NAME[kind], n, 1e3 * well, worst);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const int n = argc > 1 ? std::atoi(argv[1]) : 96;
        check(n >= 1 && n < RING_CALLS, "1 to " + std::to_string(RING_CALLS - 1) + " in a row");
        int nd = 0;
        ck(cudaGetDeviceCount(&nd), "count");
        check(nd >= NCARD, std::to_string(nd) + " cards visible, " + std::to_string(NCARD) + " needed");
        std::mt19937 rng(11);
        for (int c = 0; c < NCARD; ++c) {
            Card& k = cards[(size_t) c];
            on(c);
            for (int p = 0; p < NCARD; ++p)
                if (p != c) ck(cudaDeviceEnablePeerAccess(p, 0), "peer access");
            ck(cudaStreamCreateWithFlags(&k.st, cudaStreamNonBlocking), "stream");
            k.err = dmake<unsigned>(1), k.tag = dmake<unsigned>(1);
            for (int i = 0; i < 3; ++i) {
                Ring& r = k.ring[i];
                r.card = c, r.err = k.err, r.f32 = i == FP32, r.rows = i == FLAGS ? CHUNK : MAXT;
                r.in = dmake<unsigned long long>(ring_in_words(r.rows));
                r.ag = dmake<unsigned long long>(ring_ag_words(r.rows));
                if (i == FLAGS) r.flags = dmake<unsigned>(ring_flag_words());
            }
            k.att.card = c, k.att.err = k.err, k.att.in = dmake<unsigned long long>(att_ring_words());
            k.x = dmake<float>((size_t) CHUNK * N);
            float *part = dmake<float>((size_t) CHUNK * (TOPK + 1) * N), *w = dmake<float>((size_t) CHUNK * TOPK), *l = dmake<float>((size_t) CHUNK * (NEXP + 1));
            random(part, (size_t) CHUNK * (TOPK + 1) * N, -1, 1, rng);
            random(w, (size_t) CHUNK * TOPK, 0, 1, rng);
            random(l, (size_t) CHUNK * (NEXP + 1), -1, 1, rng);
            k.m.part = part, k.m.topw = w, k.m.logits = l;   // a sum's addend, and not x: that is where the sum goes, and the next starts from the same
            k.qg = dmake<float>((size_t) attn_rows() * NQH * 2 * HD);
            random(k.qg, (size_t) attn_rows() * NQH * 2 * HD, -1, 1, rng);
            k.scratch = dmake<float>(attn_scratch_floats(NQH));
            random(k.scratch, attn_scratch_floats(NQH), 0.1f, 1, rng);
            k.out = dmake<float>((size_t) attn_rows() * NQH * HD);
            there();
        }
        for (int c = 0; c < NCARD; ++c) {
            Card &k = cards[(size_t) c], &next = cards[(size_t) ((c + 1) % NCARD)];
            for (int i = 0; i < 3; ++i) k.ring[i].next_in = next.ring[i].in, k.ring[i].next_ag = next.ring[i].ag, k.ring[i].next_flags = next.ring[i].flags;
            k.att.next_in = next.att.in;
        }
        for (int k = 0; k < KINDS; ++k) argc > 2 ? there_alone((Kind) k, n) : test((Kind) k, n);
        std::printf("lost_word_test: %d cards: ok\n", NCARD);
    } catch (const std::exception& e) {
        std::printf("lost_word_test: FAILED: %s\n", e.what());
        return 1;
    }
    return 0;
}
