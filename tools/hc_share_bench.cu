// hc_share_bench: the hyper-connection read by every card for itself (hc_read) against the read the cards share
// (src/hc_share.hpp), without a model. For 1 to 16 rows: the shared one's outputs on every card bit for bit those of the whole
// one (residual, mix, inject rows, q8_1 rows, bf16 inject rows and Q8_0 ones), then what each takes, 72 in a captured graph as
// a window of 36 layers has them, a sum between the cards after each. Exit 1 on a bit that differs. Needs NCARD visible cards,
// peers of each other, with 80 SMs
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "../src/hc_share.hpp"
#include "../src/sum_direct.hpp"

using namespace fnx;

static void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class T> static T* up(const std::vector<T>& h) {
    T* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    return p;
}
template <class T> static std::vector<T> down(const T* p, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy");
    return h;
}
struct Card {
    cudaStream_t st = nullptr;
    cudaEvent_t a = nullptr, b = nullptr;
    float *R = nullptr, *bo = nullptr, *inj = nullptr, *norm = nullptr, *mixed = nullptr, *out_inj = nullptr, *scratch = nullptr, *x = nullptr;
    uint16_t* w_inj = nullptr;
    Q8S dn, dn_inj, upw;
    unsigned* err = nullptr;
    int* tag = nullptr;
    char* q8 = nullptr;
    HcShare share;
    SumDirect sum;
};
static std::vector<Card> cards((size_t) NCARD);
static std::vector<float> R0;

static void read(Card& k, int T, bool shared, bool inj_q8, int call) {
    const Q8S& d = inj_q8 ? k.dn_inj : k.dn;
    const uint16_t* wi = inj_q8 ? nullptr : k.w_inj;
    if (shared) hc_read_shared(k.R, k.bo, k.inj, k.norm, d, k.upw, wi, inj_q8, 1e-6f, k.mixed, k.out_inj, k.scratch, k.err, T, k.share, (const unsigned*) k.tag, call, k.st, k.q8);
    else hc_read(k.R, k.bo, k.inj, k.norm, d, k.upw, wi, inj_q8, 1e-6f, k.mixed, k.out_inj, k.scratch, k.err, T, k.st, k.q8);
}
static void each(const std::function<void(Card&, int)>& f) {
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(c), "set");
        f(cards[(size_t) c], c);
    }
}
static int tag_now = 0;
static void next_tag() {
    ++tag_now;
    each([&](Card& k, int) { ck(cudaMemcpy(k.tag, &tag_now, 4, cudaMemcpyHostToDevice), "tag"); });
}

static int differ(int T, bool inj_q8) {
    struct Out {
        std::vector<float> R, mixed, inj;
        std::vector<char> q8;
        unsigned err;
    };
    std::vector<Out> got[2];
    for (int shared = 0; shared < 2; ++shared) {
        next_tag();
        each([&](Card& k, int) {
            ck(cudaMemcpy(k.R, R0.data(), R0.size() * 4, cudaMemcpyHostToDevice), "R");
            ck(cudaMemset(k.mixed, 0, (size_t) MAXT * N * 4), "clear"), ck(cudaMemset(k.q8, 0, (size_t) MAXT * q8_1_bytes(N)), "clear"), ck(cudaMemset(k.out_inj, 0, MAXT * HC * 4), "clear");
        });
        each([&](Card& k, int) { read(k, T, shared, inj_q8, 7); });
        each([&](Card& k, int) {
            ck(cudaStreamSynchronize(k.st), "sync");
            got[shared].push_back({down(k.R, (size_t) T * D), down(k.mixed, (size_t) T * N), down(k.out_inj, (size_t) T * HC), down(k.q8, (size_t) T * q8_1_bytes(N)), down(k.err, 1)[0]});
        });
    }
    int bad = 0;
    const Out& w = got[0][0];
    for (int s = 0; s < 2; ++s)
        for (const Out& o : got[s])
            bad += (o.err != 0) + (std::memcmp(o.R.data(), w.R.data(), w.R.size() * 4) != 0) + (std::memcmp(o.mixed.data(), w.mixed.data(), w.mixed.size() * 4) != 0) +
                   (std::memcmp(o.inj.data(), w.inj.data(), w.inj.size() * 4) != 0) + (o.q8 != w.q8);
    return bad;
}

static double us_a_read(int T, bool shared, bool sums_only) {
    constexpr int READS = 72, REPS = 21;
    std::vector<cudaGraphExec_t> g((size_t) NCARD);
    each([&](Card& k, int c) {
        ck(cudaStreamBeginCapture(k.st, cudaStreamCaptureModeRelaxed), "capture");
        for (int i = 0; i < READS; ++i) {
            if (!sums_only) read(k, T, shared, false, i);
            sum_direct(k.sum, k.x, T, i, k.st);
        }
        cudaGraph_t graph;
        ck(cudaStreamEndCapture(k.st, &graph), "capture");
        ck(cudaGraphInstantiate(&g[(size_t) c], graph, 0), "instantiate");
        ck(cudaGraphDestroy(graph), "graph");
    });
    std::vector<double> v;
    for (int rep = 0; rep < REPS; ++rep) {
        next_tag();
        each([&](Card& k, int) { ck(cudaMemset(k.x, 0, (size_t) T * N * 4), "x"), ck(cudaMemcpy(k.R, R0.data(), R0.size() * 4, cudaMemcpyHostToDevice), "R"); });
        each([&](Card& k, int c) { ck(cudaEventRecord(k.a, k.st), "event"), ck(cudaGraphLaunch(g[(size_t) c], k.st), "launch"), ck(cudaEventRecord(k.b, k.st), "event"); });
        double least = 1e30;
        each([&](Card& k, int) {
            ck(cudaEventSynchronize(k.b), "sync");
            float ms;
            ck(cudaEventElapsedTime(&ms, k.a, k.b), "elapsed");
            least = std::min(least, 1e3 * ms);
        });
        v.push_back(least / READS);
    }
    each([&](Card& k, int c) {
        ck(cudaGraphExecDestroy(g[(size_t) c]), "graph");
        if (down(k.err, 1)[0]) std::printf("card %d: error bits %x\n", c, down(k.err, 1)[0]), std::exit(1);
    });
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    int n = 0;
    ck(cudaGetDeviceCount(&n), "devices");
    if (n < NCARD) return std::printf("needs %d cards, sees %d\n", NCARD, n), 1;
    std::mt19937 rng(11);
    std::normal_distribution<float> d(0.f, 1.f);
    auto rnd = [&](size_t m, float s) {
        std::vector<float> h(m);
        for (float& x : h) x = s * d(rng);
        return h;
    };
    R0 = rnd((size_t) MAXT * D, 1.f);
    const auto bo = rnd((size_t) MAXT * N, 1.f), inj = rnd(MAXT * HC, 1.f), norm = rnd(D, 1.f);
    auto q8 = [&](size_t rows, size_t cols) {
        std::vector<int8_t> q(rows * cols);
        for (int8_t& x : q) x = (int8_t) ((int) (rng() % 255) - 127);
        std::vector<uint16_t> s(rows * cols / 32);
        for (uint16_t& x : s) x = (uint16_t) (0x1000 + rng() % 0x800);   // fp16, about 5e-4 to 2e-3
        return std::pair(q, s);
    };
    const auto dn = q8(LR + HC, D), uw = q8(D, LR);
    std::vector<uint16_t> wi((size_t) HC * D);
    for (uint16_t& x : wi) {
        const float f = 0.01f * d(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        x = (uint16_t) (u >> 16);
    }
    each([&](Card& k, int c) {
        for (int p = 0; p < NCARD; ++p)
            if (p != c) ck(cudaDeviceEnablePeerAccess(p, 0), "peer access");
        if (!hc_share_fits()) std::printf("card %d has fewer than 80 SMs\n", c), std::exit(1);
        ck(cudaStreamCreate(&k.st), "stream"), ck(cudaEventCreate(&k.a), "event"), ck(cudaEventCreate(&k.b), "event");
        k.R = up(R0), k.bo = up(bo), k.inj = up(inj), k.norm = up(norm), k.w_inj = up(wi);
        k.dn.q = k.dn_inj.q = up(dn.first), k.dn.d = k.dn_inj.d = up(dn.second), k.upw.q = up(uw.first), k.upw.d = up(uw.second);
        k.mixed = up(std::vector<float>((size_t) MAXT * N)), k.out_inj = up(std::vector<float>(MAXT * HC)), k.x = up(std::vector<float>((size_t) MAXT * N));
        k.scratch = up(std::vector<float>(hc_scratch_floats(MAXT))), k.err = up(std::vector<unsigned>(1)), k.tag = up(std::vector<int>(1));
        k.q8 = up(std::vector<char>((size_t) MAXT * q8_1_bytes(N)));
        k.share.card = k.sum.card = c, k.share.in = up(std::vector<unsigned long long>(hc_share_words()));
        k.sum.in = up(std::vector<unsigned long long>(sum_direct_in_words(), ~0ull)), k.sum.ag = up(std::vector<unsigned long long>(sum_direct_ag_words(), ~0ull)), k.sum.err = k.err;
        hc_prepare(k.scratch);
    });
    each([&](Card& k, int) {
        for (int p = 0; p < NCARD; ++p) k.share.peer[p] = cards[(size_t) p].share.in, k.sum.peer_in[p] = cards[(size_t) p].sum.in, k.sum.peer_ag[p] = cards[(size_t) p].sum.ag;
    });
    int bad = 0;
    for (int T = 1; T <= MAXT; ++T)
        for (bool q : {false, true})
            for (int rep = 0; rep < 3; ++rep)
                if (const int w = differ(T, q)) bad += w, std::printf("%d rows, inject rows %s: %d outputs differ or errors\n", T, q ? "Q8_0" : "bf16", w);
    std::printf("%s\n", bad ? "WRONG" : "the shared read's bits are the whole read's on every card, 1 to 16 rows");
    if (bad) return 1;
    std::printf("a read, us (of 72 in a graph, a sum behind each, the sums' time taken off):\n");
    for (int T : {1, 2, 3, 4, 5, 6, 8, 12, 16}) {
        const double s = us_a_read(T, false, true), w = us_a_read(T, false, false) - s, h = us_a_read(T, true, false) - s;
        std::printf("  %2d rows: whole %6.1f, shared %6.1f  (a sum %.1f)\n", T, w, h, s);
    }
    std::puts("ok");
}
