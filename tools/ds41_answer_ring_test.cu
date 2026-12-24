// A layer's sum over a stage's four cards with the CPU's part in it (FNX_DS41_ANSWER_SHARE, src/ds41_answer_ring.cuh), without a model: against the ring's sum and the fetch of the whole answer behind it, as the
// engine launches them without it. A host thread is the pool.
//   1. every byte of every card's rows the same as the parent's, and as the host adds them up: three layers behind each other, 3 to 16 rows; the answer there before the cards, or long after them; a card that comes
//      late; a layer without a cold expert; a row without one; mailbox slots and ring tags that come round
//   2. us from the answer's number to the last card's end, and of the whole when the answer is there already
//   3. an answer that is refused, and one that never comes: every card flags it, none is left standing, and what goes round is finite
//   ds41_answer_ring_test     four visible cards of one socket
#include "../src/cpu_mailbox.hpp"
#include "../src/model.hpp"
#include "../src/ds41_answer_ring.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
using namespace fnx;
namespace {
constexpr int CARDS = 4, LAYERS = 3, SLOTS = 8;
constexpr unsigned long long LIMIT = 2000000000ull;
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
__device__ __forceinline__ unsigned long long card_ns() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void k_part(const float* x, float* out, int T, float plus, unsigned wait_us) {   // a card's part of a layer
    for (const unsigned long long t0 = card_ns(); card_ns() - t0 < wait_us * 1000ull;);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < T * N; i += gridDim.x * 256) out[i] = x[i] + plus;
}
float value(int l, int p, int t, int j, int tag) { return float((j * 7 + t * 131 + (tag * LAYERS + l) * 29 + p * 517) % 4093 - 2046) * (p ? .0017f : .0031f); }
struct Card {
    float *x = nullptr, *out = nullptr, *kept[2] = {};
    int *ctl = nullptr, *nent = nullptr;
    unsigned *err = nullptr, *seen = nullptr;
    ds41::StageRing ring;
    cudaStream_t st = nullptr;
};
template <class T> T* dev(size_t n) { T* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T))), ck(cudaMemset(p, 0, n * sizeof(T))), ck(cudaDeviceSynchronize()); return p; }
struct Test {
    std::vector<Card> c{size_t(CARDS)};
    std::vector<std::vector<float>> x{size_t(CARDS)};
    cpu::MbLayout L;
    void* box = nullptr;
    int tag = 0;
    long rows = 0;

    tier::CallDev call(int k, int l) const {
        tier::CallDev d;
        d.box = box, d.L = L, d.ctl = c[size_t(k)].ctl, d.call = l, d.layer = l, d.nent = c[size_t(k)].nent + l;
        return d;
    }
    cpu::MbRespHead* resp(int l) const { return L.resp(box, L.slot_of(tier::call_seq(uint32_t(tag), l))); }
    void write(int l, int T, uint32_t mask) {
        auto* a = resp(l);
        for (int p = 0; p < 2; ++p) for (int t = 0; t < T; ++t) for (int j = 0; j < N; ++j) L.part(a, p, t)[j] = value(l, p, t, j, tag);
        a->rows = mask, a->err = cpu::MB_ERR_LIMIT;
    }
    void show(int l, uint32_t flip = 0) { __atomic_store_n(&resp(l)->seq, tier::call_seq(uint32_t(tag), l) ^ flip, __ATOMIC_RELEASE); }
    void begin(const int* nent) {
        for (int k = 0; k < CARDS; ++k) {
            const Card& d = c[size_t(k)];
            const int ctl[2] = {0, tag};
            ck(cudaSetDevice(k)), ck(cudaMemcpy(d.ctl, ctl, 8, cudaMemcpyHostToDevice)), ck(cudaMemcpy(d.nent, nent, 4 * LAYERS, cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize());
        }
    }
    // one layer on every card. now: in one launch; else the ring, then the whole answer
    void layer(bool now, int l, int T, int late) {
        for (int k = 0; k < CARDS; ++k) {
            const Card& d = c[size_t(k)];
            ck(cudaSetDevice(k));
            k_part<<<20, 256, 0, d.st>>>(d.x, d.out, T, float(l + k), late == k ? 200u : 0u);
            const unsigned* tags = reinterpret_cast<const unsigned*>(d.ctl + 1);
            if (now) ds41::stage_sum_answer(d.ring, d.out, T, tags, 2 * l + 1, call(k, l), LIMIT, d.seen, d.st);
            else ds41::stage_sum(d.ring, d.out, T, tags, 2 * l + 1, d.st), tier::wait_add(call(k, l), T, d.out, N, d.err, LIMIT, d.st);
            ck(cudaGetLastError());
            ck(cudaMemcpyAsync(d.kept[now] + size_t(l) * MAXT * N, d.out, size_t(T) * N * 4, cudaMemcpyDeviceToDevice, d.st));
        }
    }
    unsigned flags(int k) const {
        unsigned e = 0;
        ck(cudaSetDevice(k)), ck(cudaStreamSynchronize(c[size_t(k)].st)), ck(cudaMemcpy(&e, c[size_t(k)].err, 4, cudaMemcpyDeviceToHost));
        return e;
    }
    // early: the answers are there before the cards; else each comes a millisecond after the last. empty: a layer that asks for nothing. late: a card whose own part takes 200 us. -1: none
    void window(int T, bool early, int late, int empty) {
        const int nent[LAYERS] = {empty != 0, empty != 1, empty != 2};
        const uint32_t mask = ~2u;   // (row 1 has nothing from the CPU)
        std::vector<float> want(size_t(LAYERS) * MAXT * N);
        const std::string what = "T=" + std::to_string(T) + (early ? ", the answer first" : ", the cards first") + ", card " + std::to_string(late) + " late, layer " + std::to_string(empty) + " without a cold expert: ";
        for (const bool now : {false, true}) {
            ++tag, begin(nent);
            for (int l = 0; l < LAYERS; ++l) write(l, T, mask);
            if (early) for (int l = 0; l < LAYERS; ++l) if (l != empty) show(l);
            for (int l = 0; l < LAYERS; ++l) layer(now, l, T, late);
            if (!early) for (int l = 0; l < LAYERS; ++l) if (l != empty) { for (const double t0 = now_us(); now_us() - t0 < 1000;); show(l); }
            const int wrote = tag;
            for (int k = 0; k < CARDS; ++k) if (const unsigned e = flags(k)) throw std::runtime_error(what + "card " + std::to_string(k) + " flagged " + std::to_string(e));
            for (int l = 0; l < LAYERS; ++l)   // by the ring's order: a quarter's own card first, then the cards behind it around the ring
                for (int t = 0; t < T; ++t)
                    for (int j = 0; j < N; ++j) {
                        const int own = j / (N / CARDS);
                        float v = x[size_t(own)][size_t(t) * N + size_t(j)] + float(l + own);
                        for (int s = 0; s < CARDS - 1; ++s) { const int from = (own + 1 + s) % CARDS; v += x[size_t(from)][size_t(t) * N + size_t(j)] + float(l + from); }
                        if (l != empty && (mask >> t & 1u)) v = (v + value(l, 0, t, j, wrote)) + value(l, 1, t, j, wrote);
                        want[(size_t(l) * MAXT + size_t(t)) * N + size_t(j)] = v;
                    }
            for (int k = 0; k < CARDS; ++k) {
                std::vector<float> got(size_t(LAYERS) * MAXT * N);
                ck(cudaSetDevice(k)), ck(cudaMemcpy(got.data(), c[size_t(k)].kept[now], got.size() * 4, cudaMemcpyDeviceToHost));
                for (int l = 0; l < LAYERS; ++l)
                    for (int t = 0; t < T; ++t, ++rows) {
                        const size_t at = (size_t(l) * MAXT + size_t(t)) * N;
                        for (int j = 0; j < N; ++j)
                            if (std::memcmp(&want[at + size_t(j)], &got[at + size_t(j)], 4))
                                throw std::runtime_error(what + (now ? "in one launch" : "as without it") + ", card " + std::to_string(k) + ", layer " + std::to_string(l) + ", row " + std::to_string(t) + ", column " + std::to_string(j) + ": " +
                                                         std::to_string(got[at + size_t(j)]) + ", not " + std::to_string(want[at + size_t(j)]));
                    }
            }
        }
    }
    // us, median of 40. early: the whole of both, behind a start that all cards wait for; else from the number to the last card's end
    double us(bool now, int T, bool early) {
        const int nent[LAYERS] = {1, 1, 1};
        std::vector<double> took;
        for (int rep = 0; rep < 44; ++rep) {
            ++tag, begin(nent), write(0, T, ~0u);
            if (early) show(0);
            for (int k = 0; k < CARDS; ++k) ck(cudaSetDevice(k)), k_part<<<20, 256, 0, c[size_t(k)].st>>>(c[size_t(k)].x, c[size_t(k)].out, T, 0.f, early ? 150u : 0u);   // (a sum of its own sum grows past all numbers. early: every launch is in before the first begins)
            for (int k = 0; k < CARDS; ++k) {
                const Card& d = c[size_t(k)];
                const unsigned* tags = reinterpret_cast<const unsigned*>(d.ctl + 1);
                ck(cudaSetDevice(k));
                if (now) ds41::stage_sum_answer(d.ring, d.out, T, tags, 1, call(k, 0), LIMIT, d.seen, d.st);
                else ds41::stage_sum(d.ring, d.out, T, tags, 1, d.st), tier::wait_add(call(k, 0), T, d.out, N, d.err, LIMIT, d.st);
                ck(cudaGetLastError());
            }
            if (!early) for (const double t0 = now_us(); now_us() - t0 < 250;);
            const double t0 = now_us();
            if (!early) show(0);
            for (const Card& d : c) while (cudaStreamQuery(d.st) == cudaErrorNotReady);
            if (rep >= 4) took.push_back(now_us() - t0);
        }
        for (int k = 0; k < CARDS; ++k) if (const unsigned e = flags(k)) throw std::runtime_error("times: card " + std::to_string(k) + " flagged " + std::to_string(e));
        std::nth_element(took.begin(), took.begin() + 20, took.end());
        return took[20];
    }
    void refused(bool abort) {   // the second layer's answer: refused, or never
        const int nent[LAYERS] = {1, 1, 1}, T = 6;
        for (int k = 0; k < CARDS; ++k) ck(cudaSetDevice(k)), ck(cudaMemset(c[size_t(k)].err, 0, 4)), ck(cudaDeviceSynchronize());
        ++tag, begin(nent);
        for (int l = 0; l < LAYERS; ++l) write(l, T, ~0u);
        show(0), show(2);
        if (abort) show(1, cpu::MB_ABORT);
        const double t0 = now_us();
        for (int l = 0; l < LAYERS; ++l) layer(true, l, T, -1);
        std::string said;
        for (int k = 0; k < CARDS; ++k) {
            const unsigned e = flags(k);
            said += " " + std::to_string(e);
            if (!(e & unsigned(abort ? tier::ERR_ABORT : tier::ERR_TIMEOUT)) || (e & 3u)) throw std::runtime_error(std::string(abort ? "a refused answer" : "an answer that never comes") + ": card " + std::to_string(k) + " flagged " + std::to_string(e));
            std::vector<float> got(size_t(T) * N);
            ck(cudaMemcpy(got.data(), c[size_t(k)].out, got.size() * 4, cudaMemcpyDeviceToHost));
            for (const float v : got) if (!std::isfinite(v)) throw std::runtime_error("a card that was flagged holds a value that is not finite");
        }
        const double s = (now_us() - t0) * 1e-6;
        std::printf("  %s: every card flags it, after %.1f s, error words%s\n", abort ? "an answer that is refused" : "an answer that never comes", s, said.c_str());
        if (abort ? s > 1 : s < 1.5 || s > 6) throw std::runtime_error("that took " + std::to_string(s) + " s");
    }
    void run() {
        int n = 0;
        ck(cudaGetDeviceCount(&n));
        if (n != CARDS) throw std::runtime_error("four visible cards of one socket");
        L.k_in = N, L.n_out = N, L.parts = 2, L.max_ent = 96, L.slots = SLOTS;
        ck(cudaHostAlloc(&box, L.bytes(), cudaHostAllocPortable | cudaHostAllocMapped)), std::memset(box, 0, L.bytes());
        for (int k = 0; k < CARDS; ++k) {
            Card& d = c[size_t(k)];
            for (size_t i = 0; i < size_t(MAXT) * N; ++i) x[size_t(k)].push_back(float(((i + 1) * 48271 + size_t(k) * 7919) % 9973) * .0007f - 3.f);
            ck(cudaSetDevice(k));
            for (int p = 0; p < CARDS; ++p) if (p != k) { const auto e = cudaDeviceEnablePeerAccess(p, 0); if (e != cudaErrorPeerAccessAlreadyEnabled) ck(e); cudaGetLastError(); }
            d.x = dev<float>(size_t(MAXT) * N), d.out = dev<float>(size_t(MAXT) * N), d.kept[0] = dev<float>(size_t(LAYERS) * MAXT * N), d.kept[1] = dev<float>(size_t(LAYERS) * MAXT * N);
            d.ctl = dev<int>(2), d.nent = dev<int>(LAYERS), d.err = dev<unsigned>(1), d.seen = dev<unsigned>(1);
            ck(cudaMemcpy(d.x, x[size_t(k)].data(), x[size_t(k)].size() * 4, cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize());
            ck(cudaStreamCreateWithFlags(&d.st, cudaStreamNonBlocking));
            auto& r = d.ring;
            r.card = k, r.count = CARDS, r.err = d.err, r.pitch = MAXT, r.mode = ds41::RING_PAIRS, r.apart = true;
            r.in = dev<unsigned long long>(ds41::ring_in_words(CARDS)), r.ag = dev<unsigned long long>(ds41::ring_ag_words()), r.turns.in = dev<unsigned long long>(size_t(2) * ds41::TURN_PEERS);
        }
        for (Card& d : c)
            for (int p = 0; p < CARDS; ++p) d.ring.peer_in[p] = c[size_t(p)].ring.in, d.ring.peer_ag[p] = c[size_t(p)].ring.ag, d.ring.turns.peer[p] = c[size_t(p)].ring.turns.in;
        for (Card& d : c) d.ring.next_in = c[size_t((d.ring.card + 1) % CARDS)].ring.in, d.ring.next_ag = c[size_t((d.ring.card + 1) % CARDS)].ring.ag;
        for (int T = ds41::ANSWER_ROWS; T <= MAXT; ++T)
            for (const bool early : {false, true})
                for (int late = -1; late < CARDS; ++late) window(T, early, late, late < 0 ? -1 : late % LAYERS);
        std::printf("four cards: %ld rows, every byte as without it and as the host adds them\n  us, median of 40:%24s %10s %30s %10s\n", rows, "from the answer on", "one launch", "the answer there already", "one launch");
        for (const int T : {3, 4, 6, 8, 12, 16}) {
            const double a = us(false, T, false), b = us(true, T, false), p = us(false, T, true), q = us(true, T, true);
            std::printf("  T=%-2d %36.1f %10.1f %30.1f %10.1f\n", T, a, b, p - 150, q - 150);
        }
        std::printf("  a card's bytes of an answer over its line to the host, a row: %d, and %d without it\n", 2 * N, 8 * N);
        refused(true), refused(false);
        std::printf("ds41_answer_ring_test: PASS (%ld rows)\n", rows);
    }
};
}  // namespace
int main() {
    try {
        Test().run();
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_answer_ring_test: FAILED: %s\n", e.what());
        return 1;
    }
}
