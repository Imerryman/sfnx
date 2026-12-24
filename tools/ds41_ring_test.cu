// Real stage peers, independent of the build count. Default: pair3's two.
// Pass 4 only in the coordinator's node0 window, with four visible devices.
// "words" alone: how the rounded words hold their values, without a card. "quads" behind the count: only the pairs and the rounded quads (FNX_DS41_SUM_QUADS), and none of the cards that come late, 10 s instead of 100.
#include "../src/ds41_ring.cuh"
#include "../src/peer_probe.hpp"
#include <algorithm>
#include <chrono>
#include <cuda_fp16.h>
#include <thread>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
constexpr int ROWS = 32;   // the wide prompt windows' pitch
int checks = 0;            // sums compared, a card each
template<class T> T* alloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)));
    ck(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
// numbers in page-locked memory: a copy of them waits in its stream and not in the caller, also where the stream itself waits for a card that this thread has yet to start
struct Locked {
    float* p = nullptr;
    size_t bytes;
    explicit Locked(const std::vector<float>& v) : bytes(v.size() * 4) { ck(cudaHostAlloc(&p, bytes, cudaHostAllocPortable)); std::memcpy(p, v.data(), bytes); }
    Locked(Locked&& o) noexcept : p(std::exchange(o.p, nullptr)), bytes(o.bytes) {}
    ~Locked() { if (p) cudaFreeHost(p); }
    void to(float* d, cudaStream_t st) const { ck(cudaMemcpyAsync(d, p, bytes, cudaMemcpyHostToDevice, st)); }
};
}
// a launch's witness and nothing else (StageRing::turns, StageShare::turns)
__global__ void k_witness(fnx::ds41::Turns t, int card, int count, int which, int use, unsigned* err) {
    fnx::ds41::Patience patience(err);
    fnx::ds41::witness_apart(t, card, count, which, use, patience);
}
constexpr int RING_APART = fnx::ds41::RING_PAIRS + 1;   // in this test alone: the pairs with their witness in a block of its own (StageRing::apart)
constexpr int RING_QUADS = RING_APART + 1, RING_QUADS_APART = RING_APART + 2;   // four rounded values a word (StageRing::quads), the witness in its place and apart
// What the quads have to give: the owner's part of a word as it is, the others' as their words carry them, in the order of the slots, and the sum through a word once more
static std::vector<float> rounded(const std::vector<std::vector<float>>& v) {
    using namespace fnx::ds41;
    const size_t peers = v.size(), len = N / peers;
    std::vector<float> out(v[0].size());
    for (size_t at = 0; at < out.size(); at += 4) {
        const auto load = [&](size_t card) { float4 f; std::memcpy(&f, &v[card][at], 16); return f; };
        const size_t c = at % N / len;
        float4 sum = load(c);
        for (size_t s = 0; s + 1 < peers; ++s) {
            const float4 o = quad_of(quad_bits(load((c + 1 + s) % peers)));
            sum.x += o.x, sum.y += o.y, sum.z += o.z, sum.w += o.w;
        }
        sum = quad_of(quad_bits(sum));
        std::memcpy(&out[at], &sum, 16);
    }
    return out;
}
// The words by themselves: how far off each value is, against 2^-13 of the largest of its four; that no half is ever zero; what does not fit
static int quad_words() {
    using namespace fnx::ds41;
    unsigned seed = 12345u;
    const auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    double worst = 0, square = 0, half = 0, all = 0;   // (half: what fp16 would leave of the same values)
    long n = 0;
    const auto look = [&](float4 v) {
        const unsigned long long bits = quad_bits(v);
        const float4 r = quad_of(bits);
        const float in[4] = {v.x, v.y, v.z, v.w}, is[4] = {r.x, r.y, r.z, r.w};
        double most = 0;
        for (float f : in) most = std::max(most, double(std::fabs(f)));
        if (!unsigned(bits) || !unsigned(bits >> 32) || !quad_holds(v)) throw std::runtime_error("a word with a half of zeros, or refused");
        const unsigned long long twice = quad_bits(r);
        const float4 r2 = quad_of(twice);
        if (std::memcmp(&r, &r2, 16)) throw std::runtime_error("a rounded word that changes when it is rounded again");
        for (int k = 0; k < 4; ++k) {
            const double off = std::fabs(double(in[k]) - double(is[k]));
            if (off > std::max(most / 8192, std::ldexp(1., -45))) throw std::runtime_error("a value is off by " + std::to_string(off) + " beside " + std::to_string(most));
            if (most > 1e-9) worst = std::max(worst, off / most);
            if (most < 65000 && most > 1e-3) half += std::pow(double(in[k]) - __half2float(__float2half_rn(in[k])), 2), square += off * off, all += double(in[k]) * in[k];
            ++n;
        }
    };
    for (int k = 0; k < 400000; ++k) {   // about normal, of one scale after the other
        const auto normal = [&] { float s = 0; for (int i = 0; i < 6; ++i) s += float(next() >> 8) / 16777216.f - .5f; return std::ldexp(s * 1.4f, k % 24 - 12); };
        look({normal(), normal(), normal(), normal()});
    }
    const double noise = std::sqrt(square / all), halves = std::sqrt(half / all);
    for (const float big : {8191.f, 8191.4f, 8191.5f, 8191.6f, 8192.f, 1.f, .99999f, 2147483520.f, 1e-9f, 1e-38f, 1e-45f, 0.f})
        for (const float small : {0.f, -0.f, 1.f, -big, big * .49999f, -big * 1e-4f, 1e-30f}) if (std::fabs(small) <= big) look({big, small, -small, small}), look({small, small, small, -big});
    checks += 4;
    if (quad_holds({1.f, HUGE_VALF, 0.f, 0.f}) || quad_holds({NAN, 0.f, 0.f, 0.f}) || quad_holds({0.f, 0.f, 0.f, 2147483648.f}) || quad_holds({0.f, 0.f, -NAN, 0.f})) throw std::runtime_error("a word takes what it cannot hold");
    std::printf("quads: %ld values within 2^-13 of the largest of their four (worst 2^%.2f); the noise is 2^%.2f of the values, and 2^%.2f in fp16\n", n, std::log2(worst), std::log2(noise), std::log2(halves));
    return 0;
}
int main(int argc, char** argv) {
    using namespace fnx::ds41;
    try {
        const std::string count = argc >= 2 ? argv[1] : "2";
        if (count == "words" && argc == 2) { quad_words(); std::printf("ds41_ring_test: PASS (%d checks)\n", checks); return 0; }
        const bool quick = argc == 3 && std::string(argv[2]) == "quads";
        if (argc > 3 || (argc == 3 && !quick) || (count != "2" && count != "4")) throw std::runtime_error("usage: ds41_ring_test [2|4] [quads], or words");
        quad_words();
        const int peers = count == "2" ? 2 : 4;
        int devices;
        ck(cudaGetDeviceCount(&devices));
        if (devices != peers) throw std::runtime_error("ds41_ring_test requires exactly the requested visible device count");
        std::vector<StageRing> ring(peers);
        std::vector<cudaStream_t> st(peers);
        std::vector<cudaGraphExec_t> exec(peers);
        std::vector<float*> x(peers);
        std::vector<unsigned*> tag(peers);
        std::vector<int> devs;
        for (int c = 0; c < peers; ++c) {
            devs.push_back(c);
            ck(cudaSetDevice(c));
            for (int p = 0; p < peers; ++p) if (p != c) {
                auto e = cudaDeviceEnablePeerAccess(p, 0);
                if (e != cudaErrorPeerAccessAlreadyEnabled) ck(e);
                cudaGetLastError();
            }
            ring[c].card = c; ring[c].count = peers;
            ring[c].pitch = ROWS;
            ring[c].in = alloc<unsigned long long>(ring_in_words(peers, ROWS));
            ring[c].ag = alloc<unsigned long long>(ring_ag_words(ROWS));
            ring[c].err = alloc<unsigned>(1);
            ring[c].turns.in = alloc<unsigned long long>(2 * TURN_PEERS);
            x[c] = alloc<float>(size_t(ROWS) * N);
            tag[c] = alloc<unsigned>(1);
            ck(cudaStreamCreateWithFlags(&st[c], cudaStreamNonBlocking));
        }
        for (const auto& line : fnx::peer_report(fnx::probe_peer_stores(devs), peers)) std::puts(line.c_str());
        for (int c = 0; c < peers; ++c) {
            ring[c].next_in = ring[(c+1)%peers].in; ring[c].next_ag = ring[(c+1)%peers].ag;
            for (int p = 0; p < peers; ++p) ring[c].peer_in[p] = ring[p].in, ring[c].peer_ag[p] = ring[p].ag, ring[c].turns.peer[p] = ring[p].turns.in;
        }
        // Rounding shows the order of the additions, so the ways to move the words are held to each other bit for bit.
        std::vector<std::vector<float>> first;
        const auto way = [&](int c, int mode) { ring[c].mode = std::min(mode, int(RING_PAIRS)), ring[c].apart = mode == RING_APART || mode == RING_QUADS_APART, ring[c].quads = mode >= RING_QUADS; };
        const std::vector<int> modes = quick ? std::vector<int>{RING_PAIRS, RING_APART, RING_QUADS, RING_QUADS_APART}
                                             : std::vector<int>{RING_ORDERED, RING_VOLATILE, RING_DIRECT, RING_PAIRS, RING_APART, RING_QUADS, RING_QUADS_APART};
        for (int mode : modes) {
            std::vector<std::vector<float>> all;
            for (int c = 0; c < peers; ++c) {
                way(c, mode);
                ck(cudaSetDevice(c));
                ring_clear(ring[c]);   // a word without a tag takes whatever the way before left there
                std::vector<float> v(size_t(ROWS) * N);
                unsigned bits = 77u + unsigned(c), seq = 4096u + unsigned(mode);
                for (float& f : v) { bits = bits * 1664525u + 1013904223u; f = (float(bits >> 8) / 16777216.f - .5f) * float(1 << (bits & 7)); }
                all.push_back(v);
                ck(cudaMemcpy(x[c], v.data(), v.size() * 4, cudaMemcpyHostToDevice));
                ck(cudaMemcpy(tag[c], &seq, 4, cudaMemcpyHostToDevice));
                ck(cudaDeviceSynchronize());   // staged is not arrived, and st[c] does not wait for it
            }
            for (int c = 0; c < peers; ++c) { ck(cudaSetDevice(c)); stage_sum(ring[c], x[c], ROWS, tag[c], 0, st[c]); }
            for (int c = 0; c < peers; ++c) {
                ck(cudaSetDevice(c)); ck(cudaStreamSynchronize(st[c]));
                std::vector<float> got(size_t(ROWS) * N);
                ck(cudaMemcpy(got.data(), x[c], got.size() * 4, cudaMemcpyDeviceToHost));
                if (first.empty()) first.push_back(got);
                ++checks;
                if (mode < RING_QUADS) {
                    if (std::memcmp(got.data(), first[0].data(), got.size() * 4)) throw std::runtime_error("ring mode " + std::to_string(mode) + ": other bits");
                    continue;
                }
                const std::vector<float> want = rounded(all);   // the same on every card
                if (std::memcmp(got.data(), want.data(), got.size() * 4)) throw std::runtime_error("the quads on card " + std::to_string(c) + ": not what the host makes of the same words");
                if (c) continue;
                double off = 0, size = 0;
                for (size_t e = 0; e < got.size(); ++e) off += std::pow(double(got[e]) - first[0][e], 2), size += std::pow(double(first[0][e]), 2);
                std::printf("%d peers mode %d: a sum is off by 2^%.2f of its size\n", peers, mode, .5 * std::log2(off / size));
            }
        }
        if (peers > 1) {   // what does not fit a word flags the card that has it
            for (int c = 0; c < peers; ++c) {
                way(c, RING_QUADS_APART), ck(cudaSetDevice(c)), ring_clear(ring[c]), ck(cudaMemset(x[c], 0, size_t(ROWS) * N * 4)), ck(cudaDeviceSynchronize());
                if (c == 1) { const float big = HUGE_VALF; ck(cudaMemcpy(x[c] + 7, &big, 4, cudaMemcpyHostToDevice)); }
            }
            for (int c = 0; c < peers; ++c) ck(cudaSetDevice(c)), stage_sum(ring[c], x[c], 2, tag[c], 0, st[c]);
            for (int c = 0; c < peers; ++c, ++checks) {
                unsigned e = 0;
                ck(cudaSetDevice(c)), ck(cudaStreamSynchronize(st[c])), ck(cudaMemcpy(&e, ring[c].err, 4, cudaMemcpyDeviceToHost)), ck(cudaMemset(ring[c].err, 0, 4)), ck(cudaDeviceSynchronize());
                if (e != (c == 1 ? 2u : 0u)) throw std::runtime_error("quads: a value that is not finite: card " + std::to_string(c) + " says " + std::to_string(e));
            }
        }
        std::printf("%d peers: every mode gives the same bits on every card\n", peers);
        for (int mode : modes) {
        // The tags below repeat for every mode, and a stale word with the right tag would pass for a new one.
        for (int c = 0; c < peers; ++c) {
            way(c, mode);
            ck(cudaSetDevice(c));
            ring_clear(ring[c]);
        }
        // Tags come round: the same tag twice, other numbers under it, and the engine's clear between them
        for (int round = 0; round < 40; ++round) {
            const unsigned seq = 4242;
            std::vector<std::vector<float>> input(peers);
            for (int c = 0; c < peers; ++c) {
                input[c].resize(size_t(ROWS) * N);
                for (size_t e = 0; e < input[c].size(); ++e) input[c][e] = float((int(e) * 11 + c * 5 + round * 17) % 127 - 63) / 8;
                ck(cudaSetDevice(c));
                ring_clear(ring[c]);
                ck(cudaMemcpy(x[c], input[c].data(), input[c].size() * 4, cudaMemcpyHostToDevice));
                ck(cudaMemcpy(tag[c], &seq, 4, cudaMemcpyHostToDevice));
                ck(cudaDeviceSynchronize());
            }
            for (int c = 0; c < peers; ++c) { ck(cudaSetDevice(c)); stage_sum(ring[c], x[c], ROWS, tag[c], 0, st[c]); }
            for (int c = 0; c < peers; ++c) {
                ck(cudaSetDevice(c)); ck(cudaStreamSynchronize(st[c]));
                std::vector<float> got(size_t(ROWS) * N);
                ck(cudaMemcpy(got.data(), x[c], got.size() * 4, cudaMemcpyDeviceToHost));
                ++checks;
                for (size_t e = 0; e < got.size(); ++e) {
                    float sum = 0;
                    for (int p = 0; p < peers; ++p) sum += input[p][e];
                    if (got[e] != sum) throw std::runtime_error("ring mode " + std::to_string(mode) + ": words of the last round under the same tag passed for this one's");
                }
            }
        }
        std::printf("%d peers mode %d: a tag that comes round finds nothing of its last time\n", peers, mode);
        // Speed: 40 sums in a graph, as a window's; the slowest card's time a sum
        for (int T : {1,2,4,6,12,16,32}) {
            constexpr int CALLS = 40, REPS = 12;
            std::vector<cudaEvent_t> e0(peers), e1(peers);
            for (int c = 0; c < peers; ++c) {
                ck(cudaSetDevice(c)); ck(cudaEventCreate(&e0[c])); ck(cudaEventCreate(&e1[c]));
                ck(cudaMemset(x[c], 0, size_t(ROWS) * N * 4));
                ck(cudaStreamBeginCapture(st[c], cudaStreamCaptureModeThreadLocal));
                for (int call = 0; call < CALLS; ++call) stage_sum(ring[c], x[c], T, tag[c], call, st[c]);
                cudaGraph_t g; ck(cudaStreamEndCapture(st[c], &g)); ck(cudaGraphInstantiate(&exec[c], g, 0)); ck(cudaGraphDestroy(g));
            }
            std::vector<float> took;
            for (int rep = 0; rep < REPS; ++rep) {
                const unsigned seq = 8192u + unsigned(mode * 1000 + T * 20 + rep);
                for (int c = 0; c < peers; ++c) { ck(cudaSetDevice(c)); ck(cudaMemcpy(tag[c], &seq, 4, cudaMemcpyHostToDevice)); }
                for (int c = 0; c < peers; ++c) { ck(cudaSetDevice(c)); ck(cudaEventRecord(e0[c], st[c])); ck(cudaGraphLaunch(exec[c], st[c])); ck(cudaEventRecord(e1[c], st[c])); }
                float worst = 0;
                for (int c = 0; c < peers; ++c) { ck(cudaSetDevice(c)); ck(cudaStreamSynchronize(st[c])); float ms; ck(cudaEventElapsedTime(&ms, e0[c], e1[c])); worst = std::max(worst, ms); }
                took.push_back(worst);
            }
            std::sort(took.begin(), took.end());
            std::printf("%d peers mode %d T=%d: %.1f us a sum (median of %d)\n", peers, mode, T, took[REPS / 2] * 1000 / CALLS, REPS);
            for (int c = 0; c < peers; ++c) { ck(cudaSetDevice(c)); ck(cudaGraphExecDestroy(exec[c])); ck(cudaEventDestroy(e0[c])); ck(cudaEventDestroy(e1[c])); }
        }
        for (int T : {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16}) {
            for (int c = 0; c < peers; ++c) {
                ck(cudaSetDevice(c));
                ck(cudaStreamBeginCapture(st[c], cudaStreamCaptureModeThreadLocal));
                for (int call = 0; call < 4; ++call) stage_sum(ring[c], x[c], T, tag[c], call, st[c]);
                cudaGraph_t g;
                ck(cudaStreamEndCapture(st[c], &g));
                ck(cudaGraphInstantiate(&exec[c], g, 0));
                ck(cudaGraphDestroy(g));
            }
            for (unsigned seq : {1u,2u,127u,128u,65535u,0xffffffu}) {
                std::vector<std::vector<float>> input(peers);
                for (int c = 0; c < peers; ++c) {
                    input[c].resize(size_t(T) * N);
                    for (int e = 0; e < T * N; ++e) input[c][e] = float((e * 13 + c * 7 + int(seq % 31)) % 127 - 63) / 8;
                    ck(cudaSetDevice(c));
                    ck(cudaMemcpy(x[c], input[c].data(), input[c].size()*4, cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(tag[c], &seq, 4, cudaMemcpyHostToDevice));
                }
                for (int c = 0; c < peers; ++c) { ck(cudaSetDevice(c)); ck(cudaGraphLaunch(exec[c], st[c])); }
                for (int c = 0; c < peers; ++c) {
                    ck(cudaSetDevice(c)); ck(cudaStreamSynchronize(st[c]));
                    std::vector<float> got(input[c].size());
                    ck(cudaMemcpy(got.data(), x[c], got.size()*4, cudaMemcpyDeviceToHost));
                    unsigned err;
                    ck(cudaMemcpy(&err, ring[c].err, 4, cudaMemcpyDeviceToHost));
                    if (err) throw std::runtime_error("stage ring error bits " + std::to_string(err));
                    ++checks;
                    for (size_t e = 0; e < got.size(); ++e) {
                        float sum = 0;
                        for (int p = 0; p < peers; ++p) sum += input[p][e];
                        if (got[e] != peers*peers*peers*sum) throw std::runtime_error("stage ring sum mismatch");
                    }
                }
            }
            for (int c = 0; c < peers; ++c) { ck(cudaSetDevice(c)); ck(cudaGraphExecDestroy(exec[c])); }
            std::printf("%d peers mode %d T=%d: four sums, buffer reuse, graph replay and tag boundaries exact\n", peers, mode, T);
        }
        }
        if (quick) { std::printf("ds41_ring_test: PASS (%d checks)\n", checks); return 0; }   // (the cards' memory goes with the process)
        for (const int mode : {int(RING_VOLATILE), int(RING_PAIRS), RING_APART, RING_QUADS_APART}) {
            // One card never comes. The others find out after ten seconds, and then all the sums of a window end, not each word ten seconds later.
            constexpr int CALLS = 54;
            const unsigned seq = 777777;
            for (int c = 0; c < peers; ++c) {
                way(c, mode);
                ck(cudaSetDevice(c));
                ring_clear(ring[c]);
                ck(cudaMemset(ring[c].err, 0, 4));
                ck(cudaMemset(x[c], 0, size_t(ROWS) * N * 4));   // (sums of sums of the round before: a rounded word holds less than 2^31, and a card that has flagged a value waits for nobody)
                ck(cudaMemcpy(tag[c], &seq, 4, cudaMemcpyHostToDevice));
                ck(cudaDeviceSynchronize());
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int c = 0; c + 1 < peers; ++c) {
                ck(cudaSetDevice(c));
                for (int call = 0; call < CALLS; ++call) stage_sum(ring[c], x[c], 6, tag[c], call, st[c]);
            }
            for (int c = 0; c + 1 < peers; ++c) {
                ck(cudaSetDevice(c));
                ck(cudaStreamSynchronize(st[c]));
                unsigned err;
                ck(cudaMemcpy(&err, ring[c].err, 4, cudaMemcpyDeviceToHost));
                if (err != 1u) throw std::runtime_error("mode " + std::to_string(mode) + ": a card that never came: card " + std::to_string(c) + " says " + std::to_string(err) + ", not 1");
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("%d peers mode %d: with one that never comes the others' %d sums end after %.1f s\n", peers, mode, CALLS, s);
            if (s > 20) throw std::runtime_error("a card that never comes holds up the others for too long");
        }
        {   // The rings are cleared and the tags begin again: the same sums with the same tag. What the others released before that must not stand for this time's release; three sums a clear, so that
            // the third writes where the first was cleared, and only the second lies between
            constexpr int T = 2, SUMS = 3;
            const unsigned again = 5;
            const auto values = [&](int c, int call) { std::vector<float> v(size_t(T) * N); for (size_t i = 0; i < v.size(); ++i) v[i] = (c + 1) * (call + 1) * (float((i * 7919 + 13) % 2003) - 1001.f) / 64; return v; };
            const auto sums = [&](const char* when) {
                std::vector<std::vector<float*>> got(static_cast<size_t>(peers));
                for (int call = 0; call < SUMS; ++call)
                    for (int c = 0; c < peers; ++c) {
                        ck(cudaSetDevice(c));
                        const auto v = values(c, call);
                        ck(cudaMemcpy(x[c], v.data(), v.size() * 4, cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize());
                        if (c + 1 == peers)   // all cards' values are there: the sum, on every card
                            for (int d = 0; d < peers; ++d) ck(cudaSetDevice(d)), stage_sum(ring[d], x[d], T, tag[d], call, st[d]);
                        if (c + 1 < peers) continue;
                        for (int d = 0; d < peers; ++d) {
                            std::vector<float> s(size_t(T) * N);
                            unsigned e = 0;
                            ck(cudaSetDevice(d)), ck(cudaStreamSynchronize(st[d])), ck(cudaMemcpy(s.data(), x[d], s.size() * 4, cudaMemcpyDeviceToHost)), ck(cudaMemcpy(&e, ring[d].err, 4, cudaMemcpyDeviceToHost));
                            ++checks;
                            bool right = !e;
                            for (size_t i = 0; right && i < s.size(); ++i) { double w = 0; for (int k = 0; k < peers; ++k) w += double((k + 1) * (call + 1)) * (float((i * 7919 + 13) % 2003) - 1001.f) / 64; right = std::fabs(s[i] - w) <= 1e-4 * (1 + std::fabs(w)); }
                            if (!right) throw std::runtime_error(std::string("tags that begin again, ") + when + ": sum " + std::to_string(call) + " on card " + std::to_string(d) + ", error bits " + std::to_string(e));
                        }
                    }
            };
            // the witness of the second sum on the first card alone, while the others do nothing: does it wait for them?
            const auto waits = [&] {
                Turns t = ring[0].turns;
                t.tag = tag[0];
                ck(cudaSetDevice(0)), k_witness<<<1, 256, 0, st[0]>>>(t, 0, peers, 1, 1, ring[0].err), ck(cudaGetLastError());
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                return cudaStreamQuery(st[0]) == cudaErrorNotReady;
            };
            for (int c = 0; c < peers; ++c) way(c, RING_APART), ck(cudaSetDevice(c)), ck(cudaDeviceSynchronize()), ring_clear(ring[c]), ck(cudaMemset(ring[c].err, 0, 4)), ck(cudaMemcpy(tag[c], &again, 4, cudaMemcpyHostToDevice));
            sums("first");
            if (waits()) throw std::runtime_error("tags that begin again: the witness of a sum that has been made is not there any more, so this test shows nothing");
            for (int c = 0; c < peers; ++c) ck(cudaSetDevice(c)), ck(cudaDeviceSynchronize()), ring_clear(ring[c]);
            checks += 2;
            if (!waits()) throw std::runtime_error("tags that begin again: a card took a release from before the rings were cleared for the one it waits for");
            for (int c = 1; c < peers; ++c) { Turns t = ring[c].turns; t.tag = tag[c]; ck(cudaSetDevice(c)), k_witness<<<1, 256, 0, st[c]>>>(t, c, peers, 1, 1, ring[c].err), ck(cudaGetLastError()); }   // (now they come)
            for (int c = 0; c < peers; ++c) ck(cudaSetDevice(c)), ck(cudaDeviceSynchronize()), ring_clear(ring[c]);
            sums("again");
            std::printf("%d peers mode %d: the rings cleared and the same tag again: three sums right each time, and no release from before the clear is taken for a new one\n", peers, RING_APART);
        }
        for (const int late_mode : {int(RING_PAIRS), RING_APART, RING_QUADS_APART}) {
            // Words without a tag (mode 3, and 4 with the witness apart): a card that comes after the others have given up leaves its old words behind, and a later sum may take them for its own. So the error has to stay
            // through all that is queued, since it alone keeps a window's result from being taken (ds41_words.cuh), and nobody may wait again.
            constexpr int T = 6, LATER = 4;
            const auto values = [&](int c, int call) {
                std::vector<float> v(size_t(T) * N);
                for (size_t e = 0; e < v.size(); ++e) v[e] = float((int(e) * 7 + c * 5 + call * 23) % 127 - 63) / 8;
                return v;
            };
            std::vector<std::vector<Locked>> from(static_cast<size_t>(peers));
            for (int c = 0; c < peers; ++c) for (int call = 0; call <= LATER; ++call) from[size_t(c)].emplace_back(values(c, call));
            const auto put = [&](int c, int call) { from[size_t(c)][size_t(call)].to(x[c], st[c]); };
            const auto flag = [&](int c) { unsigned e; ck(cudaSetDevice(c)); ck(cudaStreamSynchronize(st[c])); ck(cudaMemcpy(&e, ring[c].err, 4, cudaMemcpyDeviceToHost)); return e; };
            const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
            for (int c = 0; c < peers; ++c) {
                way(c, late_mode);
                ck(cudaSetDevice(c));
                ck(cudaDeviceSynchronize());
                ring_clear(ring[c]);
                ck(cudaMemset(ring[c].err, 0, 4)), ck(cudaDeviceSynchronize());
            }
            const auto wrong = [&](int c, int call) {   // of the values of a sum that has been read back
                std::vector<float> got(size_t(T) * N);
                ck(cudaSetDevice(c)), ck(cudaStreamSynchronize(st[c])), ck(cudaMemcpy(got.data(), x[c], got.size() * 4, cudaMemcpyDeviceToHost));
                size_t n = 0;
                for (size_t e = 0; e < got.size(); ++e) {
                    float sum = 0;
                    for (int p = 0; p < peers; ++p) sum += from[size_t(p)][size_t(call)].p[e];
                    n += got[e] != sum;
                }
                return n;
            };
            // cards that come 2.5 s after each other: late, and in time
            for (int c = 0; c < peers; ++c) {
                if (c) std::this_thread::sleep_for(std::chrono::milliseconds(2500));
                ck(cudaSetDevice(c)), put(c, 0), stage_sum(ring[c], x[c], T, tag[c], 0, st[c]);
            }
            for (int c = 0; c < peers; ++c, ++checks) if (wrong(c, 0) || flag(c)) throw std::runtime_error("mode 3: cards that come 2.5 s after each other: another sum, or an error");
            const int late = peers - 1;
            const double t0 = now();
            for (int c = 0; c < late; ++c) { ck(cudaSetDevice(c)); put(c, 0); stage_sum(ring[c], x[c], T, tag[c], 0, st[c]); }
            for (int c = 0; c < late; ++c) if (!(flag(c) & 1u)) throw std::runtime_error("mode 3: a card that did not come was not noticed");
            const double t1 = now();
            for (int c = 0; c < peers; ++c) {
                ck(cudaSetDevice(c));
                for (int call = c == late ? 0 : 1; call <= LATER; ++call) put(c, call), stage_sum(ring[c], x[c], T, tag[c], call, st[c]);
            }
            for (int c = 0; c < late; ++c) if (!(flag(c) & 1u)) throw std::runtime_error("mode 3: the error did not stay for the sums queued behind it");
            (void) flag(late);
            const double t2 = now();
            const size_t off = wrong(0, LATER);   // (told, not asked for: it hangs on which old word lies where)
            // flagged for something else, with one card that never comes: nobody waits at all
            for (int c = 0; c < peers; ++c) {
                const unsigned other = 2;
                ck(cudaSetDevice(c)), ring_clear(ring[c]), ck(cudaMemcpy(ring[c].err, &other, 4, cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize());
            }
            const double t3 = now();
            for (int c = 0; c < late; ++c) { ck(cudaSetDevice(c)); for (int call = 0; call < 3; ++call) put(c, call), stage_sum(ring[c], x[c], T, tag[c], call, st[c]); }
            bool again = false;
            for (int c = 0; c < late; ++c) again |= (flag(c) & 1u) != 0;
            const double t4 = now();
            std::printf("%d peers mode %d: cards that come 2.5 s after each other: the same sums. One that comes %.1f s late: the others gave up after %.1f s and stay flagged, %d sums behind take %.0f ms more "
                        "(%zu of %zu values of the last are wrong). Flagged before it: %.0f ms for three sums without that card\n", peers, late_mode, t1 - t0, t1 - t0, LATER, (t2 - t1) * 1e3, off, size_t(T) * N, (t4 - t3) * 1e3);
            checks += 3;
            if (again || t4 - t3 > 1) throw std::runtime_error("mode 3: a card that is flagged waited for one that never comes");
            // the others do not wait any more, so they lay down later sums' words over some that the late card has not taken: it misses one and waits its own ten seconds, once for all four
            if (t1 - t0 < 8 || t1 - t0 > 13 || t2 - t1 > 13) throw std::runtime_error("mode 3: not one wait of ten seconds, and at most one of the late card's own after it");
        }
        for (int c = 0; c < peers; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaStreamDestroy(st[c]));
            for (void* p : {static_cast<void*>(ring[c].in), static_cast<void*>(ring[c].ag), static_cast<void*>(ring[c].err),
                            static_cast<void*>(x[c]), static_cast<void*>(tag[c])}) ck(cudaFree(p));
        }
        std::printf("ds41_ring_test: PASS (%d checks)\n", checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_ring_test: %s\n", e.what());
        return 1;
    }
}
