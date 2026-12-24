// xfer_bench: what moving rows between the cards takes, without a model. The engine's own kernels, nothing else running:
//   1. a hop: a word stored on a peer, seen there and answered, for every pair of the first NCARD cards;
//   2. a window's sums on those cards, 96 in a captured graph as a window has them: around the ring (kernels.cu k_ring) and
//      straight to every card (sum_direct.cu). Both checked first: the same bits on every card, the true sum within rounding,
//      the experts' weighted rows added as the plain rows are;
//   3. with more cards visible, two processes' hand-off (pipe.cuh) from the first NCARD to those: the send, the receive (the
//      flags already up), a copy engine in the receive's place, and a flag's way between the two, for a window's rows and a
//      prompt chunk's, the shared buffer on each socket in turn.
// Exit 1 when a sum is wrong. Needs NCARD visible cards, peers of each other
#include <cuda_runtime.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../src/kernels.hpp"
#include "../src/pipe.cuh"
#include "../src/sum_direct.hpp"

using namespace fnx;

static void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

struct Card {
    int dev = 0;
    cudaStream_t st = nullptr;
    cudaEvent_t a = nullptr, b = nullptr;
    Ring ring;
    SumDirect direct;
    float* x = nullptr;
    float *part = nullptr, *topw = nullptr, *logits = nullptr;   // RingMoe's
    int* tag = nullptr;
    unsigned* word = nullptr;    // hops: the word its peer stores
    char* rows = nullptr;        // the hand-off's, a prompt chunk's worth
    unsigned* count = nullptr;
};
template <class T> static T* dmake(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "memset");
    return p;
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
// f(card) launched on each of the cards, timed there: the slowest's microseconds (least: the quickest's, for work in which
// the cards wait for each other, whose own launches came last)
static double timed(std::vector<Card>& cards, int from, int to, bool least, const std::function<void(Card&, int)>& f) {
    for (int c = from; c < to; ++c) {
        ck(cudaSetDevice(cards[c].dev), "set");
        ck(cudaEventRecord(cards[c].a, cards[c].st), "event");
        f(cards[c], c);
        ck(cudaEventRecord(cards[c].b, cards[c].st), "event");
    }
    double us = least ? 1e30 : 0.0;
    for (int c = from; c < to; ++c) {
        ck(cudaSetDevice(cards[c].dev), "set");
        ck(cudaEventSynchronize(cards[c].b), "sync");
        float ms;
        ck(cudaEventElapsedTime(&ms, cards[c].a, cards[c].b), "elapsed");
        us = least ? std::min(us, 1e3 * ms) : std::max(us, 1e3 * ms);
    }
    return us;
}

// n words back and forth: the first card stores i, the other answers i; both words anywhere either can reach
__global__ void k_pong(volatile unsigned* mine, volatile unsigned* theirs, int n, int first) {
    const long long t0 = clock64();
    for (int i = 1; i <= n; ++i) {
        if (first) *theirs = (unsigned) i;
        while (*mine != (unsigned) i)
            if (clock64() - t0 > 6000000000LL) return;
        if (!first) *theirs = (unsigned) i;
    }
}
static double hop_us(Card& a, Card& b, unsigned* to_a, unsigned* to_b) {   // the words each of them reads
    constexpr int N_PONG = 1000;
    std::vector<double> v;
    for (int rep = 0; rep < 5; ++rep) {
        ck(cudaSetDevice(a.dev), "set");
        ck(cudaMemset(to_a, 0, 4), "clear");
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaMemset(to_b, 0, 4), "clear");
        k_pong<<<1, 1, 0, b.st>>>(to_b, to_a, N_PONG, 0);
        ck(cudaSetDevice(a.dev), "set");
        ck(cudaEventRecord(a.a, a.st), "event");
        k_pong<<<1, 1, 0, a.st>>>(to_a, to_b, N_PONG, 1);
        ck(cudaEventRecord(a.b, a.st), "event");
        ck(cudaEventSynchronize(a.b), "sync");
        float ms;
        ck(cudaEventElapsedTime(&ms, a.a, a.b), "elapsed");
        v.push_back(1e3 * ms / N_PONG / 2);
    }
    return median(v);
}

static void one_sum(Card& k, int T, bool direct, int call, const RingMoe& m = {}) {
    if (direct) sum_direct(k.direct, k.x, T, call, k.st, m);
    else ring_sum(k.ring, k.x, T, (const unsigned*) k.tag, call, k.st, m);
}

// 0 when every card holds the same bits, each the true sum within the rounding of its parts. moe: a card's part comes as one
// expert's rows of weight 1, the other nine and the shared one empty
static int check_sums(std::vector<Card>& cards, int T, bool direct, bool moe, int call) {
    const size_t n = (size_t) T * N;
    std::mt19937 rng(7 + T);
    std::normal_distribution<float> d(0.f, 2.f);
    std::vector<std::vector<float>> in(NCARD, std::vector<float>(n)), out(NCARD, std::vector<float>(n));
    for (int c = 0; c < NCARD; ++c) {
        for (float& v : in[c]) v = d(rng);
        ck(cudaSetDevice(cards[c].dev), "set");
        ck(cudaMemcpy(cards[c].x, in[c].data(), n * 4, cudaMemcpyHostToDevice), "x");
        if (!moe) continue;
        std::vector<float> part((size_t) T * (TOPK + 1) * N, 0.f), w((size_t) T * TOPK, 0.f), l((size_t) T * (NEXP + 1), 0.f);
        for (int t = 0; t < T; ++t) {
            const int e = (t + c) % TOPK;
            w[(size_t) t * TOPK + e] = 1.f;
            std::copy_n(&in[c][(size_t) t * N], N, &part[((size_t) t * TOPK + e) * N]);
        }
        ck(cudaMemcpy(cards[c].part, part.data(), part.size() * 4, cudaMemcpyHostToDevice), "part");
        ck(cudaMemcpy(cards[c].topw, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "weights");
        ck(cudaMemcpy(cards[c].logits, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "logits");
        ck(cudaMemset(cards[c].x, 0, n * 4), "x");
    }
    for (int c = 0; c < NCARD; ++c) {   // the inputs are there: the cards' streams do not wait for the default one
        ck(cudaSetDevice(cards[c].dev), "set");
        ck(cudaDeviceSynchronize(), "inputs");
    }
    timed(cards, 0, NCARD, true, [&](Card& k, int) { one_sum(k, T, direct, call, moe ? RingMoe{k.part, k.topw, k.logits} : RingMoe{}); });
    int bad = 0;
    for (int c = 0; c < NCARD; ++c) {
        unsigned err = 0;
        ck(cudaMemcpy(out[c].data(), cards[c].x, n * 4, cudaMemcpyDeviceToHost), "x");
        ck(cudaMemcpy(&err, cards[c].ring.err, 4, cudaMemcpyDeviceToHost), "err");
        bad += err != 0;
    }
    for (size_t i = 0; i < n; ++i) {
        double s = 0, size = 0;
        for (int c = 0; c < NCARD; ++c) s += in[c][i], size += std::fabs(in[c][i]);
        for (int c = 0; c < NCARD; ++c) bad += std::memcmp(&out[c][i], &out[0][i], 4) != 0 || std::fabs(out[c][i] - s) > NCARD * size / 2048;
    }
    return bad;
}

static double sums_us(std::vector<Card>& cards, int T, bool direct, int& tag) {
    constexpr int SUMS = 96, REPS = 15;
    std::vector<cudaGraphExec_t> g((size_t) NCARD);
    for (int c = 0; c < NCARD; ++c) {
        Card& k = cards[c];
        ck(cudaSetDevice(k.dev), "set");
        ck(cudaMemset(k.x, 0, (size_t) T * N * 4), "x");
        ck(cudaStreamBeginCapture(k.st, cudaStreamCaptureModeRelaxed), "capture");
        for (int i = 0; i < SUMS; ++i) one_sum(k, T, direct, i);
        cudaGraph_t graph;
        ck(cudaStreamEndCapture(k.st, &graph), "capture");
        ck(cudaGraphInstantiate(&g[c], graph, 0), "instantiate");
        ck(cudaGraphDestroy(graph), "graph");
    }
    std::vector<double> v;
    for (int rep = 0; rep < REPS; ++rep) {
        ++tag;
        for (int c = 0; c < NCARD; ++c) ck(cudaMemcpy(cards[c].tag, &tag, 4, cudaMemcpyHostToDevice), "tag");
        v.push_back(timed(cards, 0, NCARD, true, [&](Card& k, int c) { ck(cudaGraphLaunch(g[c], k.st), "launch"); }) / SUMS);
    }
    for (cudaGraphExec_t e : g) ck(cudaGraphExecDestroy(e), "graph");
    return median(v);
}

// page-locked memory on one socket: first touched by a thread on that socket's cores (as the engine's shared file is by the
// process that makes it), then registered; said, the pages the kernel put on each
static char* host_on(int node, size_t bytes, std::string& where) {
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    int cpu = -1;
    if (!(f >> cpu)) return nullptr;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    std::thread([&] {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(cpu, &s);
        if (sched_setaffinity(0, sizeof s, &s) == 0) std::memset(p, 0, bytes);
    }).join();
    ck(cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped), "register");
    std::ifstream maps("/proc/self/numa_maps");
    char at[32];
    std::snprintf(at, sizeof at, "%lx", (unsigned long) p);
    for (std::string line; std::getline(maps, line);)
        if (line.rfind(at, 0) == 0)
            for (size_t i = line.find(" N"); i != std::string::npos; i = line.find(" N", i + 1)) where += line.substr(i, line.find(' ', i + 1) - i);
    return (char*) p;
}

static void hand_off(std::vector<Card>& cards, int node) {
    constexpr int ROW = D * 4;
    const int nr = (int) cards.size() - NCARD, chunk = 4096;
    PipeLink L;
    L.slots = 1, L.rows_max = chunk, L.row_bytes = ROW, L.senders = NCARD;
    std::string where;
    L.rows = host_on(node, L.slot_bytes() + 65536, where);
    if (!L.rows) return (void) std::printf("socket %d: no such node\n", node);
    L.flags = (unsigned*) (L.rows + L.slot_bytes());
    unsigned* words = L.flags + 8192;
    std::printf("the shared buffer on socket %d (pages%s): a flag to card %d and back, a way %.2f us\n", node, where.c_str(), cards[NCARD].dev,
                hop_us(cards[0], cards[NCARD], words, words + 64));
    unsigned seq = 0;
    for (int T : {1, 3, 6, 12, 16, chunk}) {
        std::vector<double> send, recv, copy;
        for (int rep = 0; rep < (T > MAXT ? 9 : 60); ++rep) {
            ++seq;
            send.push_back(timed(cards, 0, NCARD, false, [&](Card& k, int c) {
                PipeRow r;
                r.add(k.rows, ROW, ROW);
                pipe_send(L, 0, r, c, T, nullptr, seq, k.count, k.st);
            }));
            recv.push_back(timed(cards, NCARD, NCARD + nr, false, [&](Card& k, int) {
                PipeRow r;
                r.add(k.rows, ROW, ROW);
                pipe_recv(L, 0, r, T, nullptr, seq, k.count, k.st);
            }));
            copy.push_back(timed(cards, NCARD, NCARD + nr, false, [&](Card& k, int) {
                ck(cudaMemcpyAsync(k.rows, L.rows, (size_t) T * ROW, cudaMemcpyHostToDevice, k.st), "copy");
            }));
        }
        std::printf("  %4d rows (%8.1f KB): send %8.1f us, receive %8.1f, by the copy engine %8.1f\n", T, T * ROW / 1024.0, median(send), median(recv), median(copy));
    }
    ck(cudaHostUnregister(L.rows), "unregister");
    munmap(L.rows, L.slot_bytes() + 65536);
}

int main() {
    int nd = 0;
    ck(cudaGetDeviceCount(&nd), "count");
    if (nd < NCARD) return std::printf("%d cards visible, %d needed\n", nd, NCARD), 1;
    std::vector<Card> cards((size_t) nd);
    for (int c = 0; c < nd; ++c) {
        Card& k = cards[c];
        k.dev = c;
        ck(cudaSetDevice(c), "set");
        for (int p = 0; p < NCARD && c < NCARD; ++p)
            if (p != c) ck(cudaDeviceEnablePeerAccess(p, 0), "peer access");
        ck(cudaStreamCreateWithFlags(&k.st, cudaStreamNonBlocking), "stream");
        ck(cudaEventCreate(&k.a), "event");
        ck(cudaEventCreate(&k.b), "event");
        k.word = dmake<unsigned>(16);
        k.count = dmake<unsigned>(1);
        k.rows = dmake<char>((size_t) 4096 * D * 4);
        if (c >= NCARD) continue;
        k.ring.card = c;
        k.ring.in = dmake<unsigned long long>(ring_in_words(MAXT));
        k.ring.ag = dmake<unsigned long long>(ring_ag_words(MAXT));
        k.ring.err = dmake<unsigned>(1);
        k.direct.card = c;
        k.direct.err = k.ring.err;
        k.direct.in = dmake<unsigned long long>(sum_direct_in_words());
        k.direct.ag = dmake<unsigned long long>(sum_direct_ag_words());
        sum_direct_clear(k.direct);
        k.x = dmake<float>((size_t) MAXT * N);
        k.part = dmake<float>((size_t) MAXT * (TOPK + 1) * N);
        k.topw = dmake<float>((size_t) MAXT * TOPK);
        k.logits = dmake<float>((size_t) MAXT * (NEXP + 1));
        k.tag = dmake<int>(1);
    }
    for (int c = 0; c < NCARD; ++c) {
        cards[c].ring.next_in = cards[(c + 1) % NCARD].ring.in;
        cards[c].ring.next_ag = cards[(c + 1) % NCARD].ring.ag;
        for (int k = 0; k < NCARD; ++k) cards[c].direct.peer_in[k] = cards[k].direct.in, cards[c].direct.peer_ag[k] = cards[k].direct.ag;
    }
    std::printf("a hop between peers, us:");
    for (int a = 0; a < NCARD; ++a)
        for (int b = a + 1; b < NCARD; ++b) std::printf("  %d-%d %.2f", a, b, hop_us(cards[a], cards[b], cards[a].word, cards[b].word));
    std::printf("\n");
    int tag = 1, bad = 0, call[2] = {};   // each way's sums, one after another
    for (int c = 0; c < NCARD; ++c) ck(cudaMemcpy(cards[c].tag, &tag, 4, cudaMemcpyHostToDevice), "tag");
    for (int T : {1, 5, MAXT, 3})
        for (int moe = 0; moe < 2; ++moe)
            for (int direct = 0; direct < 2; ++direct) {
                const int b = check_sums(cards, T, direct, moe, call[direct]++);
                if (b) std::printf("WRONG: %d values of a %d-row sum %s%s\n", b, T, direct ? "straight to every card" : "around the ring", moe ? ", experts" : "");
                bad += b;
            }
    std::printf("a sum over %d cards, us (of 96 in a graph):\n", NCARD);
    for (int T : {1, 2, 3, 4, 6, 8, 12, 16}) {
        const double ring = sums_us(cards, T, false, tag), direct = sums_us(cards, T, true, tag);
        std::printf("  %2d rows: ring %6.1f, direct %6.1f\n", T, ring, direct);
        std::fflush(stdout);
    }
    if (nd > NCARD)
        for (int node = 0; node < 2; ++node) hand_off(cards, node);
    std::printf("%s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
