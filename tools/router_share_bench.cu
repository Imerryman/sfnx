// router_share_bench: a decode window's router and routing (kernels.hpp router_route), without a model: the weights as floats,
// as BF16, and as BF16 with the logit rows shared by the cards. For 1 to 16 rows: every card's logits, picks, weights and
// jobs bit for bit those of the first; then what each takes, 36 in a captured graph as a window of 36 layers has them, a sum
// between the cards after each, with the shared expert's rows in the same launch. Exit 1 on a bit that differs. Needs NCARD
// visible cards, peers of each other
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../src/kernels.hpp"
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
    ck(cudaDeviceSynchronize(), "copy");
    return p;
}
template <class T> static std::vector<T> down(const T* p, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy");
    return h;
}
constexpr int LOGITS = NEXP + 1, SH = 2 * FF_SH / NCARD;   // the shared expert's gate|up rows a card has
struct Card {
    cudaStream_t st = nullptr;
    cudaEvent_t a = nullptr, b = nullptr;
    float *W = nullptr, *x = nullptr, *logits = nullptr, *topw = nullptr, *sh_out = nullptr, *sum_x = nullptr;
    uint16_t* W16 = nullptr;
    int *topi = nullptr, *njobs = nullptr, *tag = nullptr;
    Job *gu = nullptr, *dn = nullptr;
    unsigned *err = nullptr, *flags = nullptr;
    char* xq = nullptr;
    Q8S sh;
    RouterShare share;
    SumDirect sum;
};
static std::vector<Card> cards((size_t) NCARD);
enum Way { FLOATS, BF16, SHARED };

static void route(Card& k, int T, Way way, int call) {
    router_route(way == FLOATS ? k.W : nullptr, k.x, k.logits, T, k.topi, k.topw, k.gu, k.dn, k.njobs, k.st, nullptr, -1, nullptr, &k.sh, SH, k.xq, k.sh_out,
                 way == FLOATS ? nullptr : k.W16, way == SHARED ? &k.share : nullptr, (const unsigned*) k.tag, call);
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
    each([&](Card& k, int) { ck(cudaMemcpy(k.tag, &tag_now, 4, cudaMemcpyHostToDevice), "tag"), ck(cudaDeviceSynchronize(), "tag"); });
}

struct Out {
    std::vector<float> logits, topw, sh;
    std::vector<int> topi;
    std::vector<std::vector<int>> jobs;   // each job's expert and its pairs in order (their order in a job is any)
    unsigned err = 0;
    bool operator==(const Out& o) const {
        return !err && !o.err && logits.size() == o.logits.size() && !std::memcmp(logits.data(), o.logits.data(), logits.size() * 4) &&
               !std::memcmp(topw.data(), o.topw.data(), topw.size() * 4) && !std::memcmp(sh.data(), o.sh.data(), sh.size() * 4) && topi == o.topi && jobs == o.jobs;
    }
};
static std::vector<Out> made(int T, Way way) {
    next_tag();
    each([&](Card& k, int) {
        ck(cudaMemset(k.logits, 0x7f, (size_t) MAXT * LOGITS * 4), "clear"), ck(cudaMemset(k.topi, 0xff, (size_t) MAXT * TOPK * 4), "clear");
        ck(cudaMemset(k.sh_out, 0, (size_t) MAXT * SH * 4), "clear"), ck(cudaDeviceSynchronize(), "clear");
    });
    each([&](Card& k, int) { route(k, T, way, 7); });
    std::vector<Out> all;
    each([&](Card& k, int) {
        ck(cudaStreamSynchronize(k.st), "sync");
        Out o{down(k.logits, (size_t) T * LOGITS), down(k.topw, (size_t) T * TOPK), down(k.sh_out, (size_t) T * SH), down(k.topi, (size_t) T * TOPK), {}, down(k.err, 1)[0]};
        const int n = down(k.njobs, 1)[0];
        for (const std::vector<Job>& jobs : {down(k.gu, (size_t) std::max(1, n)), down(k.dn, (size_t) std::max(1, n))})
            for (int j = 0; j < n; ++j) {
                const Job& J = jobs[(size_t) j];
                std::vector<std::pair<int, int>> rows;
                for (int i = 0; i < J.n && i < MAXT; ++i) rows.emplace_back(J.y[i], J.out[i]);
                std::sort(rows.begin(), rows.end());
                std::vector<int> v{(int) J.w, J.n};
                for (const auto& r : rows) v.push_back(r.first), v.push_back(r.second);
                o.jobs.push_back(v);
            }
        all.push_back(std::move(o));
    });
    return all;
}

static double us_each(int T, int way) {   // way 3: the sums alone
    constexpr int LAYERS = 36, REPS = 21;
    std::vector<cudaGraphExec_t> g((size_t) NCARD);
    each([&](Card& k, int c) {
        ck(cudaStreamBeginCapture(k.st, cudaStreamCaptureModeRelaxed), "capture");
        for (int i = 0; i < LAYERS; ++i) {
            if (way < 3) route(k, T, (Way) way, 2 * i + 1);
            sum_direct(k.sum, k.sum_x, T, 2 * i + 1, k.st);
        }
        cudaGraph_t graph;
        ck(cudaStreamEndCapture(k.st, &graph), "capture");
        ck(cudaGraphInstantiate(&g[(size_t) c], graph, 0), "instantiate");
        ck(cudaGraphDestroy(graph), "graph");
    });
    std::vector<double> v;
    for (int rep = 0; rep < REPS; ++rep) {
        next_tag();
        each([&](Card& k, int) { ck(cudaMemset(k.sum_x, 0, (size_t) T * N * 4), "x"), ck(cudaDeviceSynchronize(), "x"); });
        each([&](Card& k, int c) { ck(cudaEventRecord(k.a, k.st), "event"), ck(cudaGraphLaunch(g[(size_t) c], k.st), "launch"), ck(cudaEventRecord(k.b, k.st), "event"); });
        double least = 1e30;
        each([&](Card& k, int) {
            ck(cudaEventSynchronize(k.b), "sync");
            float ms;
            ck(cudaEventElapsedTime(&ms, k.a, k.b), "elapsed");
            least = std::min(least, 1e3 * ms);
        });
        v.push_back(least / LAYERS);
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
    std::mt19937 rng(12);
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<uint16_t> w16((size_t) LOGITS * N);
    std::vector<float> w(w16.size()), x((size_t) MAXT * N);
    for (size_t i = 0; i < w.size(); ++i) {   // BF16 values, and the same as floats
        const float f = 0.03f * d(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        w16[i] = (uint16_t) (u >> 16), u &= 0xffff0000u;
        std::memcpy(&w[i], &u, 4);
    }
    for (float& v : x) v = d(rng);
    std::vector<int8_t> q((size_t) SH * N);
    for (int8_t& v : q) v = (int8_t) ((int) (rng() % 255) - 127);
    std::vector<uint16_t> s((size_t) SH * N / 32);
    for (uint16_t& v : s) v = (uint16_t) (0x1000 + rng() % 0x800);   // fp16, about 5e-4 to 2e-3
    each([&](Card& k, int c) {
        for (int p = 0; p < NCARD; ++p)
            if (p != c) ck(cudaDeviceEnablePeerAccess(p, 0), "peer access");
        ck(cudaStreamCreate(&k.st), "stream"), ck(cudaEventCreate(&k.a), "event"), ck(cudaEventCreate(&k.b), "event");
        k.W = up(w), k.W16 = up(w16), k.x = up(x), k.sh.q = up(q), k.sh.d = up(s);
        k.logits = up(std::vector<float>((size_t) MAXT * LOGITS)), k.topw = up(std::vector<float>((size_t) MAXT * TOPK)), k.sh_out = up(std::vector<float>((size_t) MAXT * SH));
        k.sum_x = up(std::vector<float>((size_t) MAXT * N)), k.topi = up(std::vector<int>((size_t) MAXT * TOPK)), k.njobs = up(std::vector<int>(2)), k.tag = up(std::vector<int>(1));
        k.gu = up(std::vector<Job>((size_t) MAXT * TOPK + 1)), k.dn = up(std::vector<Job>((size_t) MAXT * TOPK + 1));
        k.err = up(std::vector<unsigned>(1)), k.flags = up(std::vector<unsigned>(NCARD));
        k.xq = up(std::vector<char>((size_t) MAXT * q8_1_bytes(N)));
        quantize_q8_1(k.x, k.xq, N, MAXT, k.st), ck(cudaStreamSynchronize(k.st), "rows");
        k.share.card = k.sum.card = c, k.share.err = k.sum.err = k.err;
        k.sum.in = up(std::vector<unsigned long long>(sum_direct_in_words(), ~0ull)), k.sum.ag = up(std::vector<unsigned long long>(sum_direct_ag_words(), ~0ull));
    });
    each([&](Card& k, int) {
        for (int p = 0; p < NCARD; ++p) {
            Card& o = cards[(size_t) p];
            k.share.logits[p] = o.logits, k.share.flags[p] = o.flags, k.sum.peer_in[p] = o.sum.in, k.sum.peer_ag[p] = o.sum.ag;
        }
    });
    int bad = 0;
    for (int T = 1; T <= MAXT; ++T)
        for (int rep = 0; rep < 3; ++rep) {
            const std::vector<Out> want = made(T, FLOATS);
            for (const Way way : {FLOATS, BF16, SHARED})
                for (const Out& o : made(T, way))
                    if (!(o == want[0])) ++bad, std::printf("%d rows, %s: a card's outputs differ, error bits %x\n", T, way == FLOATS ? "floats" : way == BF16 ? "BF16" : "shared", o.err);
        }
    std::printf("%s\n", bad ? "WRONG" : "BF16 weights, and rows shared by the cards: every card's logits, picks and jobs bit for bit, 1 to 16 rows");
    if (bad) return 1;
    std::printf("a router and routing, us (of 36 in a graph, a sum behind each, the sums' time taken off):\n");
    for (int T : {1, 2, 3, 4, 5, 6, 8, 9, 12, 16}) {
        const double sums = us_each(T, 3), f = us_each(T, FLOATS) - sums, h = us_each(T, BF16) - sums, sh = us_each(T, SHARED) - sums;
        std::printf("  %2d rows: floats %5.1f, BF16 %5.1f, shared %5.1f  (a sum %.1f)\n", T, f, h, sh, sums);
    }
    std::puts("ok");
}
