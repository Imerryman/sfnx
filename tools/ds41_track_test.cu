// Two tracks on a stage's cards, without a model (FNX_DS41_BULK_TRACK, src/ds41_bulk_plan.hpp). One stream a card has windows, as graphs: boundaries whose blocks wait for each other,
// sums whose kernels wait for the other cards', kernels that wait for the CPU. Another has a read: its boundaries cut, its work in large launches, its sums from card to card, at every
// hop a kernel and a copy behind it, a few rows handed to the windows' stream and back at its end. A thread launches each, the cards in any order and at any moment. Neither may stand
// still for ever, and both have to compute what they do alone.
//
//   ds41_track_test CARDS [SECONDS [HOW]]     CARDS: a stage's, 0,1,2,3
//   HOW, the setting's other forms: cut (3: the windows' boundaries cut, too), first (5: their streams first), both (7)
//   or with a rule broken, and then it passes when it has stood still:
//     shared        all streams of a card in one hardware queue
//     crowded       in the driver's 8, the read's stream made as the ninth of its card
//     whole         the read's boundaries wait for all of their own blocks, as the windows' do. On V100s that does not stand still, 170,000 windows' boundaries beside 38,000 of a read's:
//                   a card gives out all blocks of one kernel before it begins with the next one's
//     whole-first   the same with the windows' streams first, which may come in between
#include "../src/ds41_kernels.hpp"
#include "../src/ds41_ring.cuh"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace fnx::ds41;
using Clock = std::chrono::steady_clock;
void ck(cudaError_t e, const char* what) { if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e)); }
constexpr int ROWS = 4, LAYERS = 27, KINDS = 4;       // a window's
constexpr int CHUNK = 2 * TMAX, DEEP = 6;             // a read's rows, its layers
constexpr int WIN = ROWS * N, BULK = CHUNK * N;
constexpr unsigned ASKED_IN_VAIN = 8;                 // the CPU's answer never came (1, 2: the ring's; 4: a boundary's)

struct Ctl { unsigned pass, kind, compare; };         // pass counts from 1: the ring's tag, and with the layer the CPU's

__global__ void k_begin(const float* emb, const Ctl* c, float* now, int n) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) now[e] = emb[size_t(c->kind) * n + e];
}
__global__ void k_turn(const float* x, float* y, int n, float a) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) y[e] = x[e] * a;
}
__global__ void k_ask(const Ctl* c, int l, volatile unsigned* asked) {
    *asked = c->pass * LAYERS + l;
    __threadfence_system();
}
__global__ void k_await(const Ctl* c, int l, const volatile unsigned* answered, unsigned* err) {
    if (threadIdx.x == 0) {
        const unsigned want = c->pass * LAYERS + l;
        const long long t0 = clock64();
        while (int(*answered - want) < 0) {
            if (clock64() - t0 > 8000000000LL) { atomicOr(err, ASKED_IN_VAIN); break; }
            __nanosleep(512);
        }
    }
    __syncthreads();
}
// the first time a kind of input comes by, its result is kept; then it is held to that
__global__ void k_end(const float* y, float* kept, const Ctl* c, unsigned* wrong, int n) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) {
        float* k = kept + size_t(c->kind) * n + e;
        if (!c->compare) *k = y[e];
        else if (__float_as_uint(*k) != __float_as_uint(y[e])) atomicAdd(wrong, 1u);
    }
}
__global__ void k_heavy(const float* x, float* y, int n, int loops) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) {
        float v = x[e];
        for (int i = 1; i <= loops; ++i) v = v * 0.75f + 0.25f * x[(e + i * 4099) % n];
        y[e] = v;
    }
}
__global__ void k_add(const float* own, const float* come, float* y, int n, float by, float more) {   // come: what the card before sent, or null
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) y[e] = (own[e] + (come ? come[e] : 0.f)) * by + more;
}

struct Track {   // one stream's things on a card
    cudaStream_t st = nullptr;
    float *emb = nullptr, *now = nullptr, *R = nullptr, *mix = nullptr, *x = nullptr, *y = nullptr, *hc = nullptr, *kept = nullptr;
    unsigned *err = nullptr, *wrong = nullptr;
    Ctl* ctl = nullptr;
    Ctl* said = nullptr;   // page-locked: what goes to ctl
};
struct Card {
    int dev = 0;
    float *fn = nullptr, *scale = nullptr, *base = nullptr, *norm = nullptr;
    Track win, read;
    StageRing ring;
    cudaGraphExec_t graph = nullptr;
    float *own = nullptr, *in[RING_PEERS - 1] = {}, *on_way[RING_PEERS - 1] = {}, *spare = nullptr;
    cudaEvent_t passed[RING_PEERS] = {}, dealt = nullptr, handed = nullptr, back = nullptr, done[2] = {};
};
template <class T> T* room(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "room");
    ck(cudaMemset(p, 0, n * sizeof(T)), "room");
    return p;
}
float* filled(std::mt19937& g, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& f : v) f = d(g);
    auto* p = room<float>(n);
    ck(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice), "values");
    return p;
}

struct Stage {
    std::vector<Card> cards;
    const bool whole, cut, first;
    volatile unsigned *asked = nullptr, *answered = nullptr;
    std::mutex gate;                       // the engine's: whoever launches on the windows' streams holds it
    std::atomic<bool> stop{false}, over{false};
    std::atomic<unsigned> trouble{0};      // the first error word of either track
    std::string failed;                    // or what a thread threw
    std::atomic<long> passes{0}, layers{0};
    unsigned pass = 0, chunk = 0;

    Stage(const std::vector<int>& devs, const std::string& how) : cards(devs.size()), whole(how == "whole" || how == "whole-first"), cut(how == "cut" || how == "both"), first(how == "first" || how == "both" || how == "whole-first") {
        const int G = int(devs.size());
        void* p = nullptr;
        ck(cudaHostAlloc(&p, 256, cudaHostAllocPortable | cudaHostAllocMapped), "the CPU's words");
        std::memset(p, 0, 256);
        asked = static_cast<unsigned*>(p), answered = asked + 32;
        for (int c = 0; c < G; ++c) {
            auto& k = cards[size_t(c)];
            k.dev = devs[size_t(c)];
            ck(cudaSetDevice(k.dev), "device");
            for (const int o : devs)
                if (o != k.dev) {
                    const auto e = cudaDeviceEnablePeerAccess(o, 0);
                    if (e != cudaErrorPeerAccessAlreadyEnabled) ck(e, "peer access");
                    cudaGetLastError();
                }
            std::mt19937 g(17);   // (every card the same mixes and embeddings, as in a stage)
            k.fn = filled(g, size_t(HC_MIX) * D, -.02f, .02f), k.scale = filled(g, 3, .5f, 1.f), k.base = filled(g, HC_MIX, -.5f, .5f), k.norm = filled(g, N, .5f, 1.5f);
            for (Track* t : {&k.win, &k.read}) {
                const bool w = t == &k.win;
                const size_t rows = size_t(w ? ROWS : CHUNK);
                if (!w && how == "crowded")
                    for (int i = 0; i < 7; ++i) {   // (a stream has its queue from its first work on)
                        cudaStream_t other;
                        ck(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), "stream");
                        k_turn<<<1, 256, 0, other>>>(k.win.y, k.win.y, N, 1.f);
                    }
                ck(cudaStreamCreateWithPriority(&t->st, cudaStreamNonBlocking, w && first ? -1 : 0), "stream");
                if (how == "crowded") k_turn<<<1, 256, 0, t->st>>>(k.norm, k.norm, N, 1.f);
                t->emb = filled(g, rows * N * KINDS, -1.f, 1.f), t->now = room<float>(rows * N), t->R = room<float>(rows * D), t->mix = room<float>(rows * HC_MIX);
                t->x = room<float>(rows * N), t->y = room<float>(rows * N), t->kept = room<float>(rows * N * KINDS);
                t->hc = room<float>(hc_scratch_floats(TMAX)), t->err = room<unsigned>(1), t->wrong = room<unsigned>(1), t->ctl = room<Ctl>(1);
                ck(cudaHostAlloc(&t->said, sizeof(Ctl), cudaHostAllocPortable), "page-locked words");
                hc_prepare(t->hc, w ? (cut ? HC_APART : 0) : whole ? 0 : HC_APART);
            }
            k.ring.card = c, k.ring.count = G, k.ring.mode = RING_VOLATILE;
            k.ring.in = room<unsigned long long>(ring_in_words(G)), k.ring.ag = room<unsigned long long>(ring_ag_words()), k.ring.err = k.win.err;
            k.own = room<float>(BULK), k.spare = room<float>(WIN);
            for (int h = 0; h + 1 < G; ++h) k.in[h] = room<float>(BULK), k.on_way[h] = room<float>(BULK);
            for (auto* e : {&k.passed[0], &k.passed[1], &k.passed[2], &k.passed[3], &k.handed, &k.back}) ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
            for (auto* e : {&k.dealt, &k.done[0], &k.done[1]}) ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming | cudaEventBlockingSync), "event");
        }
        for (int c = 0; c < G; ++c) cards[size_t(c)].ring.next_in = cards[size_t((c + 1) % G)].ring.in, cards[size_t(c)].ring.next_ag = cards[size_t((c + 1) % G)].ring.ag;
        for (int c = 0; c < G; ++c) {   // a window's pass, the same graph for every kind
            auto& k = cards[size_t(c)];
            ck(cudaSetDevice(k.dev), "device");
            ck(cudaDeviceSynchronize(), "before the capture");
            ck(cudaStreamBeginCapture(k.win.st, cudaStreamCaptureModeThreadLocal), "capture");
            window(c);
            cudaGraph_t made;
            ck(cudaStreamEndCapture(k.win.st, &made), "capture's end");
            ck(cudaGraphInstantiate(&k.graph, made, nullptr, nullptr, 0), "graph");
            ck(cudaGraphDestroy(made), "graph");
        }
    }
    HcRead reads(const Card& k, float* x) const { HcRead r; r.norm = k.norm, r.x = x; return r; }
    void window(int c) {
        auto& k = cards[size_t(c)];
        auto& w = k.win;
        k_begin<<<4, 256, 0, w.st>>>(w.emb, w.ctl, w.now, WIN);
        hc_init(w.now, w.R, w.mix, ROWS, w.st);
        for (int l = 0; l < LAYERS; ++l) {
            hc_boundary(w.R, w.mix, {l ? w.y : nullptr, N}, {k.fn, k.scale, k.base}, reads(k, w.x), nullptr, w.hc, w.err, ROWS, 1e-6f, 1e-6f, w.st);
            k_turn<<<8, 256, 0, w.st>>>(w.x, w.y, WIN, 1.f / float(c + 2));
            stage_sum(k.ring, w.y, ROWS, &w.ctl->pass, l, w.st);
            if (!c) k_ask<<<1, 1, 0, w.st>>>(w.ctl, l, asked);
            k_await<<<4, 256, 0, w.st>>>(w.ctl, l, answered, w.err);
        }
        k_end<<<8, 256, 0, w.st>>>(w.y, w.kept, w.ctl, w.wrong, WIN);
        ck(cudaGetLastError(), "a window");
    }
    std::vector<int> any_order(std::mt19937& g) const {
        std::vector<int> v(cards.size());
        for (size_t i = 0; i < v.size(); ++i) v[i] = int(i);
        std::shuffle(v.begin(), v.end(), g);
        return v;
    }
    static void nap(std::mt19937& g, int most_us) {
        const auto until = Clock::now() + std::chrono::microseconds(g() % unsigned(most_us));
        while (Clock::now() < until) __asm__ volatile("pause");
    }
    unsigned word(Card& k, Track& t) {
        unsigned e = 0;
        ck(cudaSetDevice(k.dev), "device");
        ck(cudaMemcpyAsync(&e, t.err, 4, cudaMemcpyDeviceToHost, t.st), "error word");
        ck(cudaStreamSynchronize(t.st), "a track's end");
        return e;
    }
    void say(Track& t, unsigned n, unsigned kind, bool compare) {
        *t.said = {n, kind, compare};
        ck(cudaMemcpyAsync(t.ctl, t.said, sizeof(Ctl), cudaMemcpyHostToDevice, t.st), "a pass's words");
    }
    void one_window(std::mt19937& g, bool compare) {
        ++pass;
        {
            std::lock_guard<std::mutex> l(gate);
            for (const int c : any_order(g)) {
                auto& k = cards[size_t(c)];
                ck(cudaSetDevice(k.dev), "device");
                say(k.win, pass, pass % KINDS, compare);
                ck(cudaGraphLaunch(k.graph, k.win.st), "a window's launch");
                ck(cudaEventRecord(k.done[0], k.win.st), "event");
                if (compare) nap(g, 20);
            }
        }
        for (auto& k : cards) ck(cudaEventSynchronize(k.done[0]), "a window's end");
        ++passes;
    }
    void one_read(std::mt19937& g, bool compare) {
        const int G = int(cards.size());
        const unsigned kind = ++chunk % KINDS;
        const auto each = [&](auto f) {
            for (const int c : any_order(g)) ck(cudaSetDevice(cards[size_t(c)].dev), "device"), f(c, cards[size_t(c)], cards[size_t(c)].read);
        };
        each([&](int, Card&, Track& r) {
            say(r, chunk, kind, compare);
            k_begin<<<64, 256, 0, r.st>>>(r.emb, r.ctl, r.now, BULK);
            for (int t = 0; t < CHUNK; t += TMAX) hc_init(r.now + size_t(t) * N, r.R + size_t(t) * D, r.mix + size_t(t) * HC_MIX, TMAX, r.st);
        });
        for (int l = 0; l < DEEP && !stop; ++l) {
            const int blocks = 80 << g() % 5;
            each([&](int, Card& k, Track& r) {
                for (int t = 0; t < CHUNK; t += TMAX)
                    hc_boundary(r.R + size_t(t) * D, r.mix + size_t(t) * HC_MIX, {l ? r.y + size_t(t) * N : nullptr, N}, {k.fn, k.scale, k.base}, reads(k, r.x + size_t(t) * N), nullptr, r.hc,
                                r.err, TMAX, 1e-6f, 1e-6f, r.st);
                ck(cudaEventRecord(k.dealt, r.st), "event");
            });
            for (auto& k : cards) ck(cudaEventSynchronize(k.dealt), "a layer's picks");   // the host waits for the cards (and nobody adds up the last layer's parts any more)
            each([&](int c, Card& k, Track& r) { k_heavy<<<blocks, 256, 0, r.st>>>(r.x, k.own, BULK, 48 + 16 * c); });
            // The sum as BulkStage::sum has it: hop h of a card adds its own part to what has come and sends that on. A kernel, a copy behind it, and the next card's kernel behind that
            // copy: where such a kernel stands in one hardware queue with a window's, the window's stands in its way
            for (int h = 0; h + 1 < G; ++h)
                for (int c = 0; c < G; ++c) {
                    auto &k = cards[size_t(c)], &to = cards[size_t((c + 1) % G)], &from = cards[size_t((c + G - 1) % G)];
                    ck(cudaSetDevice(k.dev), "device");
                    if (h) ck(cudaStreamWaitEvent(k.read.st, from.passed[h - 1], 0), "a hop");
                    k_add<<<80, 256, 0, k.read.st>>>(k.own, h ? k.in[h - 1] : nullptr, k.on_way[h], BULK, 1.f, 0.f);
                    ck(cudaMemcpyPeerAsync(to.in[h], to.dev, k.on_way[h], k.dev, size_t(BULK) * 4, k.read.st), "a hop's copy");
                    ck(cudaEventRecord(k.passed[h], k.read.st), "event");
                    if (compare) nap(g, 20);
                }
            if (g() % 2) nap(g, 300);   // the CPU's part
            each([&](int c, Card& k, Track& r) {
                ck(cudaStreamWaitEvent(r.st, cards[size_t((c + G - 1) % G)].passed[G - 2], 0), "the last hop");
                k_add<<<blocks, 256, 0, r.st>>>(k.own, k.in[G - 2], r.y, BULK, 1.f / float(G), .01f * float(l));
            });
            ++layers;
        }
        // the draft's seeds: to the windows' stream of the last card, and back
        auto& k = cards.back();
        ck(cudaSetDevice(k.dev), "device");
        ck(cudaEventRecord(k.handed, k.read.st), "event");
        {
            std::lock_guard<std::mutex> l(gate);
            ck(cudaStreamWaitEvent(k.win.st, k.handed, 0), "the seeds");
            k_turn<<<8, 256, 0, k.win.st>>>(k.read.y, k.spare, WIN, 2.f);
            ck(cudaEventRecord(k.back, k.win.st), "event");
        }
        ck(cudaStreamWaitEvent(k.read.st, k.back, 0), "the seeds' end");
        each([&](int, Card& k, Track& r) {
            if (!stop) k_end<<<64, 256, 0, r.st>>>(r.y, r.kept, r.ctl, r.wrong, BULK);
            ck(cudaGetLastError(), "a read");
            ck(cudaEventRecord(k.done[1], r.st), "event");
        });
        for (auto& c : cards) ck(cudaEventSynchronize(c.done[1]), "a read's end");
    }
    // The tracks that are wanted, for so long; how many windows' passes and read's layers a second. The first trouble ends both.
    std::pair<double, double> run(bool windows, bool read, double seconds, unsigned seed, bool compare = true) {
        stop = false, over = false, passes = 0, layers = 0;
        const auto t0 = Clock::now();
        const auto since = [&] { return std::chrono::duration<double>(Clock::now() - t0).count(); };
        const auto track = [&](bool win) {
            try {
                std::mt19937 g(seed + win);
                for (long n = 0; compare ? !stop && since() < seconds : n < KINDS; ++n) {
                    win ? one_window(g, compare) : one_read(g, compare);
                    for (auto& k : cards)
                        if (const unsigned e = word(k, win ? k.win : k.read)) trouble = trouble ? trouble.load() : e, stop = true;
                    if (g() % 8 == 0) nap(g, 2000);
                }
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> l(gate);
                if (failed.empty()) failed = e.what();
                stop = true;
            }
        };
        std::thread cpu([&] {   // answers what the first card asked, now and then late
            std::mt19937 g(seed + 5);
            while (!over) {
                const unsigned a = *asked;
                if (a == *answered) { __asm__ volatile("pause"); continue; }
                nap(g, g() % 64 ? 150 : 3000);
                *answered = a;
            }
        });
        std::vector<std::thread> v;
        if (windows) v.emplace_back(track, true);
        if (read) v.emplace_back(track, false);
        for (auto& t : v) t.join();
        const double s = since();
        over = true, cpu.join();
        for (auto& k : cards)
            for (Track* t : {&k.win, &k.read})
                if (const unsigned e = word(k, *t)) trouble = trouble ? trouble.load() : e;
        return {double(passes) / s, double(layers) / s};
    }
    unsigned other_bits() {
        unsigned n = 0;
        for (auto& k : cards)
            for (Track* t : {&k.win, &k.read}) {
                unsigned w = 0;
                ck(cudaSetDevice(k.dev), "device");
                ck(cudaMemcpy(&w, t->wrong, 4, cudaMemcpyDeviceToHost), "other bits");
                n += w;
            }
        return n;
    }
};
}  // namespace

int main(int argc, char** argv) {
    try {
        std::vector<int> devs;
        std::stringstream list(argc > 1 ? argv[1] : "");
        for (std::string d; std::getline(list, d, ',');) devs.push_back(std::atoi(d.c_str()));
        const double seconds = argc > 2 ? std::atof(argv[2]) : 20;
        const std::string how = argc > 3 ? argv[3] : "";
        const bool breaks = how == "whole" || how == "whole-first" || how == "shared" || how == "crowded";
        if ((devs.size() != 2 && devs.size() != 4) || !(seconds > 0) || argc > 4 || (!how.empty() && !breaks && how != "cut" && how != "first" && how != "both"))
            throw std::runtime_error("usage: ds41_track_test CARDS [SECONDS [cut|first|both|shared|crowded|whole|whole-first]], two or four cards of a stage");
        ::setenv("CUDA_DEVICE_MAX_CONNECTIONS", how == "shared" ? "1" : how == "crowded" ? "8" : "32", 1);   // (before the first call of CUDA)
        Stage s(devs, how);
        s.run(true, false, 0, 1, false), s.run(false, true, 0, 2, false);   // what every kind of input comes to
        const auto alone_w = s.run(true, false, std::min(seconds / 4, 5.), 3).first, alone_r = s.run(false, true, std::min(seconds / 4, 5.), 4).second;
        if (s.trouble || !s.failed.empty() || s.other_bits()) throw std::runtime_error("a track alone went wrong: error word " + std::to_string(s.trouble) + ", " + std::to_string(s.other_bits()) + " other values " + s.failed);
        const auto both = s.run(true, true, seconds, 5);
        std::printf("ds41_track_test %s on %zu cards: alone %.0f windows a second, %.0f layers of a read; together %.0f and %.0f, which is %.2f times one after the other\n", how.empty() ? "as it is" : how.c_str(),
                    devs.size(), alone_w, alone_r, both.first, both.second, both.first / alone_w + both.second / alone_r);
        const bool stood = s.trouble != 0;
        std::printf("ds41_track_test: %ld windows and %ld layers beside each other, error word %u, %u other values%s%s\n", s.passes.load(), s.layers.load(), s.trouble.load(), s.other_bits(),
                    s.failed.empty() ? "" : ", ", s.failed.c_str());
        const bool good = breaks ? stood : !stood && s.failed.empty() && !s.other_bits();
        std::printf("ds41_track_test: %s\n", good ? (breaks ? "PASS (a rule was broken, and it stood still)" : "PASS") : breaks ? "a rule was broken, and nothing stood still" : "FAIL");
        return !good;
    } catch (const std::exception& e) {
        std::printf("ds41_track_test: FAIL: %s\n", e.what());
        return 1;
    }
}
