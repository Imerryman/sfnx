// DSpark's draft forward on a card (src/ds41_dspark.*, ds41 WP11a) against the CPU reference (src/ds41_ref.hpp, dspark::):
//   make FNX_MODEL=ds41 FNX_NCARD=6 bin/ds41_dspark_test && bin/ds41_dspark_test [--models DIR] [--dump FILE] [--no-model]
// Part 1, no model: the new kernels on random inputs against exact CPU math: dense (Q8_0 x q8_1 at any K, groups and
// 1..64 rows, a row's bits the same at every row count), the router at DSpark's 128 experts top 3, the window attention
// with the block's 5 rows ahead, the Markov chain.
// Part 2, the real DSpark weights (with the trunk's head and embedding, 9.4 GB on the card) and random taps seeded into
// six lanes' rings at positions in and past the first 128, against the reference computing with exactly the card's
// weights and q8_1 rows (dspark::Weights::q8):
//   - the seed path: the card's ring rows against the reference's;
//   - stages: one lane a sublayer at a time, each held to the reference started from the card's own state there (the
//     embedded rows bit for bit, each attention from the card's block input, each FFN from the card's rows after the
//     attention, every sublayer's mixes, the head and its Markov chain from the card's last state), so each bar is one
//     sublayer's numerics, not three blocks' compounded FP8 flips;
//   - a lane alone gives its bits among six (so the stages' one lane stands for 1, 2, 3 and 6 lanes), a CUDA graph's
//     replays the direct pass's bits, every lane's confidences its own h and token through conf_proj;
//   - end to end at 1, 2, 3 and 6 lanes against the reference: printed (the FP8 grids make the two drift apart).
//   Printed: a pass's time at each lane count.
// Part 3 (--dump, written by bin/ds41_ref --draft --dump-draft from the trunk's own run): six rounds' real taps; the
// card's drafts against the acceptance run's F32 drafts, equal wherever that run's top-2 gap is wide.
// Each bar is stated where it is checked, from the numerics. Exit 0 when every check passes.
#include "../src/ds41_dspark.hpp"
#include "../src/ds41_block.hpp"
#include "../src/ds41_ring.cuh"
#include "../src/ds41_tries.hpp"
#include "../src/gguf.hpp"
#pragma nv_diag_suppress 550   // ds41_ref.hpp's round_grid sets a code it never reads (its (void) quiets g++, not nvcc)
#include "../src/ds41_ref.hpp"
#pragma nv_diag_default 550

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fnx {
static std::function<void(const char*)> at_step;   // a check's look into a recording, from the thread that records: after each step below has gone well
void ck(cudaError_t e, const char* what) {   // (engine_common.cu's: GraphCapture has each of its steps checked by it, graph_capture.hpp)
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    if (at_step) at_step(what);
}
}  // namespace fnx

namespace {

namespace K = fnx::ds41;
namespace A = fnx::ds41_attn;
namespace R = fnx::ds41_ref;
namespace P = fnx::ds41_ref::dspark;
using R::Vec;
constexpr int N = K::N, VOCAB = K::VOCAB, BLK = K::DS_BLOCK, NB = K::DS_BLOCKS, TK = K::DS_TOPK, NE = K::DS_NEXP, RANK = K::DS_MARKOV;

int fails = 0, checks = 0;
bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
    return ok;
}
void cu(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    const auto why = std::string(what) + ": " + cudaGetErrorString(e);
    std::printf("ds41_dspark_test: %s\n", why.c_str());   // (now: thrown out of a recording it would end in a destructor that ends the process)
    throw std::runtime_error(why);
}
// an error against its bar, worst over many values
struct Bar {
    std::string name;
    double ratio = 0, err = 0;
    long n = 0;
    bool bad = false;
    explicit Bar(std::string s) : name(std::move(s)) {}
    void see(double e, double bound) {
        ++n;
        if (!std::isfinite(e) || !std::isfinite(bound)) {
            bad = true;
            return;
        }
        ratio = std::max(ratio, bound > 0 ? e / bound : (e > 0 ? INFINITY : 0.0));
        err = std::max(err, e);
    }
    bool done() {
        const bool ok = !bad && n > 0 && ratio <= 1.0;
        std::printf("  %-4s %-64s %8ld values, worst %.3g (%.2f of its bar)\n", ok ? "ok" : "FAIL", name.c_str(), n, err, ratio);
        check(ok, name);
        return ok;
    }
};
struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t s) : g(s) {}
    float normal(float sd = 1.0f) { return std::normal_distribution<float>(0.0f, sd)(g); }
    float uni(float a, float b) { return std::uniform_real_distribution<float>(a, b)(g); }
    int below(int n) { return (int) (g() % (uint64_t) n); }
};
template <class T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t m = 0) {
        n = m;
        if (n) {
            cu(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
            cu(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
        }
    }
    ~Dev() {
        if (p) cudaFree(p);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const T* h, size_t m) {
        if (m > n) throw std::runtime_error("Dev::put past the buffer");
        cu(cudaMemcpy(p, h, m * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    void put(const std::vector<T>& v) { put(v.data(), v.size()); }
    std::vector<T> get(size_t m) const {
        std::vector<T> v(m);
        cu(cudaMemcpy(v.data(), p, m * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return v;
    }
};
uint16_t h16(float f) {
    const __half h = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
uint16_t bf16(float f) {   // to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
struct Q81 {   // ggml's block_q8_1
    uint16_t d, s;
    int8_t q[32];
};
static_assert(sizeof(Q81) == 36, "ggml's q8_1 block");
double rel_l2(const float* a, const float* b, int n) {
    double e = 0, r = 0;
    for (int i = 0; i < n; ++i) {
        e += (double) (a[i] - b[i]) * (a[i] - b[i]);
        r += (double) b[i] * b[i];
    }
    return std::sqrt(e / std::max(r, 1e-30));
}

// ---------------------------------------------------------------- part 1: the new kernels, no model
__global__ void hold_target(unsigned* flags, unsigned long long cycles) {
    if (threadIdx.x != 0) return;
    const auto start = clock64();
    atomicExch(flags, 1u);
    while (!atomicAdd(flags + 1, 0u) && clock64() - start < cycles) __nanosleep(1024);
}

__global__ void count_launch(int* launches) { ++*launches; }
__global__ void release_target(unsigned* flags) {
    atomicExch(flags + 1, 1u);
}

__global__ void sample_target_start(unsigned* flags) {
    flags[2] = atomicAdd(flags, 0u);
}

// A single CTA with no shared memory keeps the target stream busy while leaving SM resources for a real draft.
// The release is explicit. The GPU watchdog bounds the original (serialized) draft path and failure cleanup.
struct BusyTarget {
    Dev<unsigned> flags{3};
    int device;
    cudaStream_t target, control = nullptr;
    cudaEvent_t done = nullptr;

    BusyTarget(int owner, cudaStream_t stream) : device(owner), target(stream) {}
    void start(int clock_khz) {
        cu(cudaStreamCreateWithFlags(&control, cudaStreamNonBlocking), "target fixture control stream");
        cu(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "target completion event");
        cu(cudaStreamSynchronize(nullptr), "initialize target fixture flags");
        hold_target<<<1, 32, 0, target>>>(flags.p, 20000ULL * clock_khz);
        cu(cudaGetLastError(), "hold target stream");
        cu(cudaEventRecord(done, target), "record target completion");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        unsigned started = 0;
        do {
            sample_target_start<<<1, 1, 0, control>>>(flags.p);
            cu(cudaGetLastError(), "sample target start flag");
            cu(cudaMemcpyAsync(&started, flags.p + 2, sizeof(started), cudaMemcpyDeviceToHost, control), "read target start flag");
            cu(cudaStreamSynchronize(control), "wait for target start flag");
            if (started) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (std::chrono::steady_clock::now() < deadline);
        throw std::runtime_error("target fixture kernel did not start");
    }
    void release() {
        cudaSetDevice(device);
        if (control) release_target<<<1, 1, 0, control>>>(flags.p);
    }
    ~BusyTarget() {
        release();
        cudaStreamSynchronize(target);
        if (done) cudaEventDestroy(done);
        if (control) {
            cudaStreamSynchronize(control);
            cudaStreamDestroy(control);
        }
    }
};

void test_placement(int owner, int head) {
    if (owner == head) throw std::runtime_error("placement check requires two CUDA devices");
    constexpr int T = fnx::MAXT;
    cu(cudaSetDevice(owner), "owner device");
    cudaStream_t owner_stream;
    cu(cudaStreamCreateWithFlags(&owner_stream, cudaStreamNonBlocking), "owner stream");
    Dev<int8_t> fc(size_t(N) * K::DS_TAP_W), kv(size_t(K::HD) * N);
    Dev<uint16_t> fc_scale(fc.n / 32), kv_scale(kv.n / 32);
    Dev<float> norm(N);
    // Share zero planes across the synthetic vocab, Markov head, router and FFN. Zero stride reuses one MXFP4
    // expert for every id. The fixture exercises the real draft graph without a multi-GiB draft GGUF.
    Dev<int8_t> zero_codes(size_t(VOCAB) * N / 32 * 34);
    Dev<uint16_t> zero_scales(size_t(VOCAB) * N / 32), zero_markov(size_t(VOCAB) * RANK);
    Dev<float> zero_float(size_t(NE) * N);
    std::vector<int8_t> codes(fc.n);
    for (int i = 0; i < N; ++i) codes[size_t(i) * K::DS_TAP_W + (i % K::DS_TAPS) * N + i] = 64;
    fc.put(codes);
    codes.assign(kv.n, 0);
    for (int i = 0; i < K::HD; ++i) codes[size_t(i) * N + i] = 64;
    kv.put(codes);
    fc_scale.put(std::vector<uint16_t>(fc_scale.n, h16(1.f / 64)));
    kv_scale.put(std::vector<uint16_t>(kv_scale.n, h16(1.f / 64)));
    norm.put(std::vector<float>(N, 1));
    K::DsparkW w;
    w.fc = {fc.p, fc_scale.p};
    w.enc_norm = w.out_norm = norm.p;
    w.conf = zero_float.p;
    w.head = {zero_codes.p, zero_scales.p};
    w.embd = zero_codes.p;
    w.markov_w1 = w.markov_w2 = zero_markov.p;
    for (auto& block : w.blk) {
        block.attn_norm = block.q_a_norm = block.kv_norm = block.ffn_norm = norm.p;
        block.sinks = zero_float.p;
        block.hc_attn = block.hc_ffn = {zero_float.p, zero_float.p, zero_float.p};
        block.q_a = block.q_b = block.o_a = block.o_b = block.sh_gu = block.sh_dn = w.head;
        block.kv = {kv.p, kv_scale.p};
        block.router = {zero_float.p, zero_float.p};
        block.gu = block.dn = {zero_codes.p, 0, nullptr};
    }

    cu(cudaSetDevice(head), "head device");
    cudaStream_t head_stream;
    cu(cudaStreamCreateWithFlags(&head_stream, cudaStreamNonBlocking), "head stream");
    {
        // Two windows use distinct source rows and overwrite the same transfer buffers in captured order.
        Dev<float> input(2 * T * K::DS_TAP_W), tap(T * K::DS_TAP_W);
        Dev<K::DsSeedRow> descriptors(2 * T), rows(T);
        std::vector<float> values(input.n);
        std::vector<K::DsSeedRow> ids(2 * T);
        for (int r = 0; r < 2 * T; ++r) {
            ids[r] = {(5 - r % 6), 248 + r};
            for (int i = 0; i < K::DS_TAP_W; ++i) values[size_t(r) * K::DS_TAP_W + i] = float((i + r * 37) % 113 - 56) / 64;
        }
        input.put(values);
        descriptors.put(ids);
        cu(cudaDeviceSynchronize(), "head fixture upload complete");
        cu(cudaSetDevice(owner), "owner device");
        K::DsBlockSource direct(w, owner, 6, owner_stream), remote(w, owner, 6, owner_stream);
        remote.attach_taps(head, head_stream);
        auto read_lane = [&](const K::DsBlockSource& source, int lane) {
            const auto [p, bytes] = source.lane_state(lane);
            cudaPointerAttributes attr{};
            cu(cudaPointerGetAttributes(&attr, p), "ring owner");
            check(attr.device == owner && attr.type == cudaMemoryTypeDevice, "rings on the draft owner");
            std::vector<char> host(bytes);
            cu(cudaMemcpy(host.data(), p, bytes, cudaMemcpyDeviceToHost), "read lane checkpoint");
            return host;
        };
        for (int window = 0; window < 2; ++window) {
            const int count = window ? 6 : T;
            cu(cudaMemcpyAsync(direct.taps, values.data() + window * T * K::DS_TAP_W, size_t(count) * K::DS_TAP_W * 4,
                               cudaMemcpyHostToDevice, owner_stream), "direct taps");
            cu(cudaMemcpyAsync(direct.seed_rows, ids.data() + window * T, count * sizeof(K::DsSeedRow), cudaMemcpyHostToDevice, owner_stream), "direct rows");
            direct.seed(count);
        }
        cu(cudaStreamSynchronize(owner_stream), "direct seed");
        {
            // The draft on the taps' own card, seeded from buffers that are not the source's, as a bulk read's are. In the source's lie another lane's rows.
            K::DsBlockSource local(w, owner, 6, owner_stream);
            local.attach_taps(owner, owner_stream);
            Dev<float> from(T * K::DS_TAP_W);
            Dev<K::DsSeedRow> which(T);
            const std::vector<float> others(size_t(T) * K::DS_TAP_W, 7.f / 64);
            cu(cudaMemcpy(local.taps, others.data(), others.size() * 4, cudaMemcpyHostToDevice), "another lane's taps");
            cu(cudaMemcpy(local.seed_rows, ids.data(), T * sizeof(K::DsSeedRow), cudaMemcpyHostToDevice), "another window's rows");
            for (int window = 0; window < 2; ++window) {
                const int count = window ? 6 : T;
                cu(cudaMemcpy(from.p, values.data() + window * T * K::DS_TAP_W, size_t(count) * K::DS_TAP_W * 4, cudaMemcpyHostToDevice), "a read's taps");
                cu(cudaMemcpy(which.p, ids.data() + window * T, count * sizeof(K::DsSeedRow), cudaMemcpyHostToDevice), "a read's rows");
                local.seed_from_trunk(count, from.p, which.p);
                local.join_seed();
                cu(cudaStreamSynchronize(owner_stream), "local seed");
            }
            bool same = true;
            for (int lane = 0; lane < 6; ++lane) same = same && read_lane(local, lane) == read_lane(direct, lane);
            check(same, "a draft on the taps' own card is seeded from the buffers it is given");
        }
        // The first draft for a number of lanes records its graph on that stream. Whoever else launches there, as a bulk read does, holds a lock meanwhile:
        // a launch that slipped in would be in the graph and run again with every draft, or break the recording.
        Dev<int> launches(1);
        const auto ran = [&] {
            int n = 0;
            cu(cudaStreamSynchronize(owner_stream), "the owner's stream");
            cu(cudaMemcpy(&n, launches.p, sizeof n, cudaMemcpyDeviceToHost), "launches that ran");
            return n;
        };
        std::mutex turn;
        const auto shares_its_stream = [&](K::DsBlockSource& source) {
            source.attach_taps(owner, owner_stream);
            source.exclusive([&] { return std::unique_lock<std::mutex>(turn); });
            const auto [to, bytes] = source.lane_state(5);
            cu(cudaMemcpy(to, direct.lane_state(5).first, bytes, cudaMemcpyDeviceToDevice), "a seeded lane");
        };
        const std::vector<fnx::BlockRequest> one{{5, 266, 0}};
        // What a draft goes through that records its graph and installs it. Without room for the graph it ends after the second, and goes on without one.
        const std::vector<std::string> recorded{"begin capture", "end capture", "instantiate", "graph destroy"};
        struct Look {
            explicit Look(std::function<void(const char*)> f) { fnx::at_step = std::move(f); }
            ~Look() { fnx::at_step = nullptr; }
        };
        bool locked = false;
        {
            // For certain, whichever thread runs when: the recording stands still at each of its steps while another thread asks for the lock.
            K::DsBlockSource source(w, owner, 6, owner_stream);
            shares_its_stream(source);
            const auto anybodys = [&] {
                return std::async(std::launch::async, [&] { return std::unique_lock<std::mutex>(turn, std::try_to_lock).owns_lock(); }).get();
            };
            std::vector<std::string> steps;
            size_t refused = 0;
            const Look look([&](const char* step) { steps.push_back(step), refused += !anybodys(); });
            check(anybodys(), "another thread gets the lock before a draft");
            source.draft(one);
            locked = check(!steps.empty() && refused == steps.size(), "another thread is refused the lock while a draft is recorded, from its beginning to its end");
            check(steps == recorded, "that draft's graph is installed");
            check(anybodys(), "another thread gets the lock after a draft");
            steps.clear();
            source.draft(one);
            check(steps.empty(), "the next draft replays it");
            source.record();   // (as at the load: those for the other numbers of lanes)
            locked = check(steps.size() == 5 * recorded.size() && refused == recorded.size() + steps.size(), "nor does it get the lock while they are recorded ahead") && locked;
        }
        if (locked) {   // (without the lock two threads would launch into one recording, which CUDA does not survive)
            // And as it happens: another thread launches all the time.
            K::DsBlockSource source(w, owner, 6, owner_stream);
            shares_its_stream(source);
            launches.put(std::vector<int>{0});
            cu(cudaDeviceSynchronize(), "the count's zero");
            std::vector<std::string> steps;
            const Look look([&](const char* step) { steps.push_back(step); });
            std::atomic<bool> stop{false};
            std::atomic<int> launched{0}, error{cudaSuccess};   // error: what ended the other thread's launches
            std::string threw;
            {
                std::thread other([&] {
                    const auto fine = [&](cudaError_t e) { return e == cudaSuccess || (error = e, false); };
                    for (bool on = fine(cudaSetDevice(owner)); on && !stop;) {
                        std::lock_guard<std::mutex> mine(turn);
                        count_launch<<<1, 1, 0, owner_stream>>>(launches.p);
                        on = fine(cudaGetLastError());
                        launched += on;
                    }
                });
                struct Joined {   // (whatever the draft throws, nobody leaves before the other thread has)
                    std::atomic<bool>& stop;
                    std::thread& t;
                    ~Joined() { stop = true, t.join(); }
                } joined{stop, other};
                while (launched < 200 && error == cudaSuccess) std::this_thread::yield();
                try {
                    source.draft(one);
                } catch (const std::exception& e) {
                    threw = e.what();
                }
            }
            if (!threw.empty()) std::printf("  a draft beside another's launches threw: %s\n", threw.c_str());
            if (error != cudaSuccess) std::printf("  another's launches ended: %s\n", cudaGetErrorString(cudaError_t(error.load())));
            check(threw.empty() && error == cudaSuccess, "a draft is recorded beside another's launches, and they go on");
            check(steps == recorded, "its graph is installed");
            const int before = ran();
            if (threw.empty()) source.draft(one), source.draft(one);
            const int after = ran();
            std::printf("  another's launches: %d made, %d ran by the end of the first draft, %d after two more\n", launched.load(), before, after);
            check(before == launched && after == before, "none of them is in the draft's graph");
        }
        {
            // That it would show if one were: a launch on a stream that records is in the graph, and runs with every replay.
            launches.put(std::vector<int>{0});
            cu(cudaDeviceSynchronize(), "the count's zero");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cu(cudaStreamBeginCapture(owner_stream, cudaStreamCaptureModeThreadLocal), "begin a recording");
            count_launch<<<1, 1, 0, owner_stream>>>(launches.p);
            cu(cudaStreamEndCapture(owner_stream, &graph), "end a recording");
            cu(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate a recording");
            check(ran() == 0, "a launch that is recorded does not run by itself");
            for (int i = 0; i < 2; ++i) cu(cudaGraphLaunch(exec, owner_stream), "replay a recording");
            check(ran() == 2, "and runs with each replay");
            cu(cudaGraphExecDestroy(exec), "free a recording"), cu(cudaGraphDestroy(graph), "free a recording's definition");
        }

        // The owner's trunk stream is itself being captured. It must remain independent of the head graph.
        cu(cudaStreamBeginCapture(owner_stream, cudaStreamCaptureModeRelaxed), "begin owner capture");
        cu(cudaMemsetAsync(direct.tap, 0, sizeof(float), owner_stream), "owner work");
        cu(cudaSetDevice(head), "head device");
        cudaGraphExec_t windows[2]{};
        for (int window = 0; window < 2; ++window) {
            const int count = window ? 6 : T;
            cu(cudaStreamBeginCapture(head_stream, cudaStreamCaptureModeRelaxed), "begin head capture");
            cu(cudaMemcpyAsync(tap.p, input.p + window * T * K::DS_TAP_W, size_t(count) * K::DS_TAP_W * 4,
                               cudaMemcpyDeviceToDevice, head_stream), "trunk taps");
            cu(cudaMemcpyAsync(rows.p, descriptors.p + window * T, count * sizeof(K::DsSeedRow), cudaMemcpyDeviceToDevice, head_stream), "trunk rows");
            remote.seed_from_trunk(count, tap.p, rows.p);
            remote.join_seed();   // (as the engine does: with FNX_DS41_DRAFT_FAST it is left open until the window's own work is queued)
            cudaGraph_t graph = nullptr;
            cu(cudaStreamEndCapture(head_stream, &graph), "end head capture");
            cu(cudaGraphInstantiate(&windows[window], graph, nullptr, nullptr, 0), "instantiate head graph");
            cu(cudaGraphDestroy(graph), "free head graph definition");
        }
        cu(cudaSetDevice(owner), "owner device");
        cudaGraph_t graph = nullptr;
        cu(cudaStreamEndCapture(owner_stream, &graph), "end independent owner capture");
        cu(cudaGraphDestroy(graph), "free owner graph definition");

        for (int pass = 0; pass < 2; ++pass) {
            cu(cudaSetDevice(head), "head device");
            for (auto exec : windows) cu(cudaGraphLaunch(exec, head_stream), "replay head and remote seed");
            cu(cudaStreamSynchronize(head_stream), "seed has joined head stream");
            cu(cudaSetDevice(owner), "owner device");
            for (int lane = 0; lane < 6; ++lane) {
                auto expected = read_lane(direct, lane);
                check(std::any_of(expected.begin(), expected.end(), [](char x) { return x != 0; }), "nonzero direct seed");
                auto saved = read_lane(remote, lane);
                check(saved == expected, "transport and seed match direct owner execution");
                remote.reset(lane, owner_stream);
                cu(cudaStreamSynchronize(owner_stream), "reset lane");
                auto cleared = read_lane(remote, lane);
                check(std::all_of(cleared.begin(), cleared.end(), [](char x) { return x == 0; }), "lane reset clears owner ring");
                const auto [p, bytes] = remote.lane_state(lane);
                cu(cudaMemcpyAsync(p, saved.data(), bytes, cudaMemcpyHostToDevice, owner_stream), "restore lane checkpoint");
                cu(cudaStreamSynchronize(owner_stream), "restored lane");
                check(read_lane(remote, lane) == expected, "restored owner ring bytes");
                remote.reset(lane, owner_stream);
                cu(cudaStreamSynchronize(owner_stream), "release reused lane");
            }
        }
        const std::vector<fnx::BlockRequest> requests{{5, 266, 0}, {3, 268, 0}};
        const auto expected = direct.draft(requests);
        cudaDeviceProp prop{};
        cu(cudaGetDeviceProperties(&prop, owner), "owner properties");
        if (!prop.concurrentKernels || prop.clockRate <= 0)
            throw std::runtime_error("placement check requires concurrent kernels and a valid device clock");
        for (int pass = 0; pass < 2; ++pass) {
            BusyTarget busy(owner, owner_stream);
            busy.start(prop.clockRate);
            cu(cudaSetDevice(head), "head device");
            for (auto exec : windows) cu(cudaGraphLaunch(exec, head_stream), "seed before remote draft");
            cu(cudaSetDevice(owner), "owner device");
            const auto actual = remote.draft(requests);
            const auto completion = cudaEventQuery(busy.done);
            if (completion != cudaErrorNotReady) cu(completion, "target completion status");
            check(completion == cudaErrorNotReady, pass ? "draft replay finished while owner target stream was busy"
                                                       : "first draft finished while owner target stream was busy");
            for (size_t lane = 0; lane < expected.size(); ++lane)
                for (size_t pos = 0; pos < expected[lane].size(); ++pos) {
                    const auto& a = actual.at(lane).at(pos);
                    const auto& e = expected[lane][pos];
                    check(a.token == e.token && a.acceptance == e.acceptance && a.candidates == e.candidates,
                          "overlapped draft matches the direct source");
                }
        }
        cu(cudaSetDevice(head), "head device");
        for (auto exec : windows) cu(cudaGraphExecDestroy(exec), "free head graph executable");
    }
    cu(cudaStreamDestroy(head_stream), "free head stream");
    cu(cudaSetDevice(owner), "owner device");
    cu(cudaStreamDestroy(owner_stream), "free owner stream");
}

// ---------------------------------------------------------------- the head and the chain over a stage's cards (FNX_DS41_DRAFT_CARDS)
// --cards D,D[,D,D]: one card's drafts (the first of them) against the same over all, bit for bit: words, confidences, every score. The rows to score are given, the drafter's blocks are left out: they run on one card
// either way. A head and tables made up here; with --models the real ones; with --inputs FILE rows that the drafter's blocks left in real windows (the recording of a lab: a record is the lanes, then lane, position and
// anchor of each, its five words and confidences, its rows), and the words drafted then have to come out, too.
struct HeadTables {
    std::vector<int8_t> q;             // [VOCAB][N]
    std::vector<uint16_t> d, w1, w2;   // [VOCAB][N / 32], [VOCAB][RANK] twice
    std::vector<float> conf;           // [N + RANK]
};
void test_cards(const std::vector<int>& devices, const HeadTables& h, const std::string& inputs, bool made_up) {
    const int n = (int) devices.size();
    const auto border = [&](int c) { return VOCAB / n * c; };
    std::vector<cudaStream_t> st(devices.size());
    for (int c = 0; c < n; ++c) {
        cu(cudaSetDevice(devices[(size_t) c]), "device");
        cu(cudaStreamCreateWithFlags(&st[(size_t) c], cudaStreamNonBlocking), "a card's stream");
    }
    cu(cudaSetDevice(devices[0]), "device");
    cudaStream_t alone;
    cu(cudaStreamCreateWithFlags(&alone, cudaStreamNonBlocking), "one card's stream");
    Dev<int8_t> q(h.q.size());
    Dev<uint16_t> d(h.d.size()), w1(h.w1.size()), w2(h.w2.size());
    Dev<float> conf(h.conf.size());
    q.put(h.q), d.put(h.d), w1.put(h.w1), w2.put(h.w2), conf.put(h.conf);
    K::DsparkW w;
    w.head = {q.p, d.p}, w.markov_w1 = w1.p, w.markov_w2 = w2.p, w.conf = conf.p;
    std::vector<std::unique_ptr<Dev<int8_t>>> qs;
    std::vector<std::unique_ptr<Dev<uint16_t>>> ds;
    struct On { int device; ~On() { cudaSetDevice(device); } } last{devices[0]};
    std::vector<K::DsBlockSource::Card> others;
    for (int c = 1; c < n; ++c) {
        cu(cudaSetDevice(devices[(size_t) c]), "device");
        const size_t v0 = (size_t) border(c), nv = (size_t) (border(c + 1) - border(c));
        qs.push_back(std::make_unique<Dev<int8_t>>(nv * N)), ds.push_back(std::make_unique<Dev<uint16_t>>(nv * N / 32));
        qs.back()->put(&h.q[v0 * N], nv * N), ds.back()->put(&h.d[v0 * N / 32], nv * N / 32);
        cu(cudaStreamSynchronize(0), "a card's rows of the head");
        others.push_back({devices[(size_t) c], st[(size_t) c], {qs.back()->p, ds.back()->p}, border(c), border(c + 1)});
    }
    cu(cudaSetDevice(devices[0]), "device");
    setenv("FNX_DS41_DRAFT_AHEAD", "1", 1), setenv("FNX_DS41_DRAFT_FAST", "1", 1);
    const int LANES = K::DS_LANES;
    Dev<char> rows((size_t) K::DS_ROWS * K::Q8_ROW);
    Dev<int> words((size_t) LANES);
    const auto source = [&](cudaStream_t s) {
        auto x = std::make_unique<K::DsBlockSource>(w, devices[0], LANES, s);
        x->given_rows = rows.p, x->given_words = words.p;
        return x;
    };
    auto one = source(alone), all = source(st[0]);
    const K::DsBlockSource::Card first{devices[0], st[0], {}, 0, border(1)};
    all->attach_cards(first, others, h.w1.data(), h.w2.data());
    all->record();
    const auto ask = [&](int L) {
        std::vector<fnx::BlockRequest> r;
        for (int l = 0; l < L; ++l) r.push_back({l, 200 + l, 1});   // (what the blocks would ask for: they are left out)
        return r;
    };
    const auto give = [&](const std::vector<char>& x, const std::vector<int>& before) {
        cu(cudaSetDevice(devices[0]), "device");
        rows.put(x.data(), x.size()), words.put(before.data(), before.size());
        cu(cudaDeviceSynchronize(), "the rows in place");
    };
    long drafts = 0, differ = 0;
    // Every third draft over the cards in its two halves (FNX_DS41_NEXT_BEHIND), with more for every card queued behind it before anybody waits for it. And every third one behind a window (FNX_DS41_CARD_DRAFT): the first
    // card makes the requests itself, from lists on every card, and another such draft is queued behind it, which only sometimes is taken
    int way = 0, behind_windows = 0;
    std::vector<std::unique_ptr<Dev<float>>> list_v;
    std::vector<std::unique_ptr<Dev<int>>> list_id;
    std::vector<cudaEvent_t> there((size_t) n);
    K::CardLists lists;
    lists.cards = n, lists.each = 1;
    for (int c = 0; c < n; ++c) {   // (word 1 is the best everywhere, as ask() has it)
        cu(cudaSetDevice(devices[(size_t) c]), "device");
        list_v.push_back(std::make_unique<Dev<float>>((size_t) fnx::MAXT)), list_id.push_back(std::make_unique<Dev<int>>((size_t) fnx::MAXT));
        list_v.back()->put(std::vector<float>((size_t) fnx::MAXT, c ? 1.f : 2.f)), list_id.back()->put(std::vector<int>((size_t) fnx::MAXT, c ? border(c) : 1));
        cu(cudaDeviceSynchronize(), "a card's list"), cu(cudaEventCreate(&there[(size_t) c]), "event");
        lists.v[c] = list_v.back()->p, lists.id[c] = list_id.back()->p;
    }
    cu(cudaSetDevice(devices[0]), "device");
    Dev<K::CardCount> count(1);
    std::vector<std::unique_ptr<Dev<char>>> more;
    for (int c = 0; c < n; ++c) cu(cudaSetDevice(devices[(size_t) c]), "device"), more.push_back(std::make_unique<Dev<char>>((size_t) 1 << 20));
    cu(cudaSetDevice(devices[0]), "device");
    check(!one->begin(ask(1)), "a draft on one card has no halves");
    const auto drafted = [&](int L) {
        way = (way + 1) % 3;
        if (way == 0) return all->draft(ask(L));
        if (way == 1) {
            K::CardCount c{};
            c.lanes = c.rows = L;
            for (int l = 0; l < L; ++l) c.lane[l] = {l, 200 + l, l, 1, 0, 0.f, 1.f, 0.f, 0.f}, c.given[l] = -1;
            count.put(&c, 1), cu(cudaDeviceSynchronize(), "the count in place");
            std::vector<cudaEvent_t> behind;
            for (int i = 1; i < n; ++i) cu(cudaSetDevice(devices[(size_t) i]), "device"), cu(cudaMemsetAsync(more[(size_t) i]->p, 0, (size_t) 1 << 20, st[(size_t) i]), "a window"), cu(cudaEventRecord(there[(size_t) i], st[(size_t) i]), "its end"), behind.push_back(there[(size_t) i]);
            cu(cudaSetDevice(devices[0]), "device");
            const int a = all->follow(count.p, lists, L, behind), b = all->follow(count.p, lists, L, behind);
            auto got = all->followed(a);
            const auto want = ask(L);
            bool asked = got.asked.size() == want.size();
            for (size_t i = 0; asked && i < want.size(); ++i) asked = got.asked[i].lane == want[i].lane && got.asked[i].pos == want[i].pos && got.asked[i].anchor == want[i].anchor;
            check(asked, "the first card's own requests");
            if (++behind_windows % 2) {
                const auto second = all->followed(b);
                bool ok = true;
                for (size_t l = 0; l < second.drafts.size(); ++l) for (int i = 0; i < BLK; ++i) ok = ok && second.drafts[l][(size_t) i].token == got.drafts[l][(size_t) i].token;
                check(ok, "two drafts that are on their way at once");
            } else all->drop(b), all->put_back({0}), all->land_dropped();   // nobody's: its end is looked at all the same
            all->put_back({}), all->land_dropped();
            return std::move(got.drafts);
        }
        check(all->begin(ask(L)), "a draft over the cards has two halves");
        for (int c = 0; c < n; ++c) cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaMemsetAsync(more[(size_t) c]->p, 0, (size_t) 1 << 20, st[(size_t) c]), "more behind the draft");
        cu(cudaSetDevice(devices[0]), "device");
        return all->take();
    };
    const auto same = [&](int L, const std::string& what, bool scores) {
        const auto a = one->draft(ask(L)), b = drafted(L);
        bool ok = true;
        for (int l = 0; l < L; ++l)
            for (int i = 0; i < BLK; ++i) {
                const auto &x = a[(size_t) l][(size_t) i], &y = b[(size_t) l][(size_t) i];
                ok = ok && x.token == y.token && !std::memcmp(&x.acceptance, &y.acceptance, 4);
            }
        if (scores)
            for (int c = 0; c < n; ++c) {   // every score behind the chain, whoever has it
                const int nv = border(c + 1) - border(c);
                std::vector<float> got((size_t) (L * BLK) * (size_t) nv), want((size_t) nv);
                cu(cudaSetDevice(devices[(size_t) c]), "device");
                cu(cudaDeviceSynchronize(), "a card's scores");
                cu(cudaMemcpy(got.data(), all->card_part((size_t) c).first->logits, got.size() * 4, cudaMemcpyDeviceToHost), "a card's scores");
                cu(cudaSetDevice(devices[0]), "device");
                for (int t = 0; t < L * BLK; ++t) {
                    cu(cudaMemcpy(want.data(), one->all_scores() + (size_t) t * VOCAB + border(c), want.size() * 4, cudaMemcpyDeviceToHost), "one card's scores");
                    ok = ok && !std::memcmp(want.data(), &got[(size_t) t * (size_t) nv], want.size() * 4);
                }
            }
        drafts += L, differ += !ok;
        check(ok, what + ": the cards draft something else than one");
        return a;
    };
    Rng rng(2612);
    const auto any_rows = [&](int L) {   // rows as the head reads them: 32 values and their scale, the sum behind it unread
        std::vector<char> x((size_t) (L * BLK) * K::Q8_ROW);
        for (size_t b = 0; b < x.size(); b += 36) {
            const uint16_t s = h16(rng.uni(1e-3f, 3e-2f));
            std::memcpy(&x[b], &s, 2);
            for (int k = 0; k < 32; ++k) x[b + 4 + (size_t) k] = (char) (rng.below(255) - 127);
        }
        return x;
    };
    for (int round = 0; round < 48; ++round) {
        const int L = std::array<int, 5>{1, 2, 3, 6, 5}[(size_t) round % 5];
        std::vector<int> before;
        for (int l = 0; l < L; ++l) before.push_back(rng.below(VOCAB));
        give(any_rows(L), before);
        same(L, "made-up rows, round " + std::to_string(round), round < 10);
    }
    std::printf("  made-up rows: %ld lanes' drafts, %ld of the passes differ\n", drafts, differ);
    if (made_up) {
        // Words that are equal to the bit, on both sides of the cards' borders and at the ends: the lowest number wins, as on one card. Their rows of the head point where the row to score does, and the chain's table adds
        // nothing to them
        const auto x = any_rows(1);
        std::vector<int8_t> best((size_t) N);
        for (int b = 0; b < N / 32; ++b)
            for (int k = 0; k < 32; ++k) best[(size_t) (b * 32 + k)] = x[(size_t) b * 36 + 4 + (size_t) k] >= 0 ? 127 : -127;
        std::vector<char> five;
        for (int i = 0; i < BLK; ++i) five.insert(five.end(), x.begin(), x.begin() + (long) K::Q8_ROW);
        const std::vector<uint16_t> scale((size_t) N / 32, h16(1.f)), none((size_t) RANK, 0);
        const auto put_word = [&](int v, const int8_t* codes, const uint16_t* sc, const uint16_t* second) {
            const int c = std::min(n - 1, v / border(1));
            cu(cudaSetDevice(devices[0]), "device");
            cu(cudaMemcpy(q.p + (size_t) v * N, codes, (size_t) N, cudaMemcpyHostToDevice), "a word's row"), cu(cudaMemcpy(d.p + (size_t) v * N / 32, sc, (size_t) N / 16, cudaMemcpyHostToDevice), "a word's row");
            cu(cudaMemcpy(w2.p + (size_t) v * RANK, second, (size_t) RANK * 2, cudaMemcpyHostToDevice), "a word's row");
            cu(cudaDeviceSynchronize(), "a word's row");
            if (!c) return;
            cu(cudaSetDevice(devices[(size_t) c]), "device");
            const size_t at = (size_t) (v - border(c));
            cu(cudaMemcpy(qs[(size_t) c - 1]->p + at * N, codes, (size_t) N, cudaMemcpyHostToDevice), "a word's row"), cu(cudaMemcpy(ds[(size_t) c - 1]->p + at * N / 32, sc, (size_t) N / 16, cudaMemcpyHostToDevice), "a word's row");
            cu(cudaMemcpy(const_cast<uint16_t*>(all->card_part((size_t) c).first->w2) + at * RANK, second, (size_t) RANK * 2, cudaMemcpyHostToDevice), "a word's row");
            cu(cudaDeviceSynchronize(), "a word's row");
        };
        std::vector<std::vector<int>> sets{{0, VOCAB - 1}, {VOCAB - 2, VOCAB - 1}, {0, 1}};
        for (int c = 1; c < n; ++c) sets.push_back({border(c) - 1, border(c)}), sets.push_back({border(c), border(c) + 1, VOCAB - 1}), sets.push_back({border(c - 1) + 7, border(c) + 3});
        std::vector<int> every;
        for (int c = 1; c < n; ++c) every.push_back(border(c) - 1), every.push_back(border(c));
        sets.push_back(every);
        int right = 0;
        for (const auto& set : sets) {
            for (int v : set) put_word(v, best.data(), scale.data(), none.data());
            give(five, {rng.below(VOCAB)});
            const auto got = same(1, "words that are level", false);
            const int low = *std::min_element(set.begin(), set.end());
            for (int i = 0; i < BLK; ++i) right += check(got[0][(size_t) i].token == low, "of words that are level the lowest number wins: " + std::to_string(got[0][(size_t) i].token) + ", not " + std::to_string(low));
            for (int v : set) put_word(v, &h.q[(size_t) v * N], &h.d[(size_t) v * N / 32], &h.w2[(size_t) v * RANK]);
        }
        std::printf("  level words over %d sets of places, the cards' borders among them: %d of %zu steps take the lowest number\n", (int) sets.size(), right, sets.size() * BLK);
    }
    if (!inputs.empty()) {
        std::ifstream f(inputs, std::ios::binary);
        if (!f) throw std::runtime_error("cannot read " + inputs);
        long lanes = 0, passes = 0, before = differ, recorded = 0;
        for (int L; f.read(reinterpret_cast<char*>(&L), 4);) {
            if (L < 0) continue;   // (another drafter begins)
            if (L < 1 || L > LANES) throw std::runtime_error(inputs + ": not such a recording");
            std::vector<int> req((size_t) L * 3), ids((size_t) L * BLK), at;
            std::vector<float> cf((size_t) L * BLK);
            std::vector<char> x((size_t) (L * BLK) * K::Q8_ROW);
            f.read(reinterpret_cast<char*>(req.data()), (long) req.size() * 4), f.read(reinterpret_cast<char*>(ids.data()), (long) ids.size() * 4), f.read(reinterpret_cast<char*>(cf.data()), (long) cf.size() * 4);
            if (!f.read(x.data(), (long) x.size())) break;
            for (int l = 0; l < L; ++l) at.push_back(req[(size_t) l * 3 + 2]);
            give(x, at);
            const auto got = same(L, "recorded rows, pass " + std::to_string(passes), passes % 64 == 0);
            bool as_then = true;
            for (int l = 0; l < L; ++l)
                for (int i = 0; i < BLK; ++i) as_then = as_then && got[(size_t) l][(size_t) i].token == ids[(size_t) (l * BLK + i)];
            recorded += as_then, lanes += L, ++passes;
        }
        check(passes > 0, "a recording without a pass");
        check(recorded == passes, "recorded rows: other words than were drafted then");
        std::printf("  recorded rows: %ld passes, %ld lanes; %ld differ over the cards, %ld gave the words of then\n", passes, lanes, differ - before, recorded);
    }
    // the tags' numbers begin again
    {
        auto few = source(st[0]);
        few->attach_cards(first, others, h.w1.data(), h.w2.data());
        few->pass_end = 4;
        std::swap(few, all);
        for (int k = 0; k < 11; ++k) give(any_rows(2), {rng.below(VOCAB), rng.below(VOCAB)}), same(2, "passes that begin again, " + std::to_string(k), false);
        std::swap(few, all);
    }
    cudaDeviceProp prop{};
    // A card that is still busy with something else: nobody begins, and the draft is right
    for (int c = 0; c < n; ++c) {
        const std::string what = "card " + std::to_string(c) + " busy with something else";
        give(any_rows(2), {rng.below(VOCAB), rng.below(VOCAB)});
        const float mark = 1234.5f;
        for (int o = 1; o < n; ++o) {
            cu(cudaSetDevice(devices[(size_t) o]), "device");
            cu(cudaMemcpy(all->card_part((size_t) o).first->logits, &mark, 4, cudaMemcpyHostToDevice), "a mark"), cu(cudaDeviceSynchronize(), "a mark");
        }
        cu(cudaSetDevice(devices[(size_t) c]), "device");
        cu(cudaGetDeviceProperties(&prop, devices[(size_t) c]), "properties");
        {
            BusyTarget busy(devices[(size_t) c], st[(size_t) c]);
            busy.start(prop.clockRate);
            int begun = 0;
            std::thread look([&] {   // while it is held
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                for (int o = 1; o < n; ++o) {
                    float now = 0;
                    cudaStream_t s;
                    begun += cudaSetDevice(devices[(size_t) o]) || cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) || cudaMemcpyAsync(&now, all->card_part((size_t) o).first->logits, 4, cudaMemcpyDeviceToHost, s) ||
                             cudaStreamSynchronize(s) || cudaStreamDestroy(s) || now != mark;
                }
                busy.release();
            });
            const auto b = all->draft(ask(2));
            look.join();
            check(begun == 0, what + ": another card has begun, and would wait for it with all its threads");
            const auto a = one->draft(ask(2));
            bool ok = true;
            for (int l = 0; l < 2; ++l) for (int i = 0; i < BLK; ++i) ok = ok && a[(size_t) l][(size_t) i].token == b[(size_t) l][(size_t) i].token;
            check(ok, what + ": other words");
        }
        cu(cudaSetDevice(devices[0]), "device");
    }
    // Times: the head and the chain on one card and over all, and of that the five comparisons
    const auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return std::pair{v[v.size() / 2], v[v.size() * 9 / 10]}; };
    for (int L : {1, 2, 3, 6}) {
        std::vector<int> before((size_t) L, 11);
        give(any_rows(L), before);
        std::vector<double> t[2], meets;
        for (int k = 0; k < 400; ++k) {
            const int way = (k + 1) / 2 % 2;   // off, on, on, off
            const auto t0 = std::chrono::steady_clock::now();
            (way ? all : one)->draft(ask(L));
            t[way].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::vector<cudaEvent_t> ready((size_t) n);
        cudaEvent_t from, to;
        cu(cudaSetDevice(devices[0]), "device"), cu(cudaEventCreate(&from), "event"), cu(cudaEventCreate(&to), "event");
        for (int c = 0; c < n; ++c) cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaEventCreateWithFlags(&ready[(size_t) c], cudaEventDisableTiming), "event");
        unsigned* number;
        cu(cudaHostAlloc(&number, 4, cudaHostAllocPortable), "a pass's number");
        for (int k = 0; k < 100; ++k) {
            *number = 500000000u + (unsigned) (L * 1000 + k);   // (none that a draft here has)
            for (int c = 0; c < n; ++c) {
                const auto [p, s] = all->card_part((size_t) c);
                cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaMemcpyAsync(p->pass, number, 4, cudaMemcpyHostToDevice, s), "a pass's number"), cu(cudaEventRecord(ready[(size_t) c], s), "ready");
            }
            for (int c = 0; c < n; ++c) {
                const auto [p, s] = all->card_part((size_t) c);
                cu(cudaSetDevice(devices[(size_t) c]), "device");
                for (int o = 0; o < n; ++o) if (o != c) cu(cudaStreamWaitEvent(s, ready[(size_t) o], 0), "wait");
                if (!c) cu(cudaEventRecord(from, s), "from");
                K::dspark_meets(*p, L, s);
                if (!c) cu(cudaEventRecord(to, s), "to");
            }
            for (int c = 0; c < n; ++c) cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaStreamSynchronize(st[(size_t) c]), "meets");
            float ms = 0;
            cu(cudaSetDevice(devices[0]), "device"), cu(cudaEventElapsedTime(&ms, from, to), "meets");
            meets.push_back(ms * 1e3);
        }
        cudaFreeHost(number);
        cudaEventDestroy(from), cudaEventDestroy(to);
        for (int c = 0; c < n; ++c) cudaSetDevice(devices[(size_t) c]), cudaEventDestroy(ready[(size_t) c]);
        cu(cudaSetDevice(devices[0]), "device");
        const auto a = median(t[0]), b = median(t[1]), m = median(meets);
        std::printf("  %d lanes, head and chain with launch and results: one card %.0f us (90%%: %.0f), over %d cards %.0f (%.0f), %.0f less; the five comparisons and the draft's end alone %.1f us (%.1f)\n", L, a.first, a.second, n, b.first, b.second,
                    a.first - b.first, m.first, m.second);
    }
    // A card whose earlier work does not end: nobody's kernel begins, so nobody's patience runs, and the host has to give up by itself. The last card, then the drafter's own
    for (const int c : {n - 1, 0}) {
        auto few = source(st[0]);
        few->attach_cards(first, others, h.w1.data(), h.w2.data()), few->record();
        few->patience_s = 1.5;
        give(any_rows(1), {5});
        cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaGetDeviceProperties(&prop, devices[(size_t) c]), "properties");
        std::string said, then;
        double s = 0;
        {
            BusyTarget busy(devices[(size_t) c], st[(size_t) c]);
            busy.start(prop.clockRate);
            const auto t0 = std::chrono::steady_clock::now();
            try { few->draft(ask(1)); } catch (const std::exception& e) { said = e.what(); }
            s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            try { few->draft(ask(1)); } catch (const std::exception& e) { then = e.what(); }
            check(cudaEventQuery(busy.done) == cudaErrorNotReady, "the card that is held was let go before the host gave up");
        }   // (let go: what was launched runs to its end, and into room that is still there)
        std::printf("  card %d never through with its earlier work: after %.1f s \"%s\"\n", c, s, said.c_str());
        check(said.find("did not come to the draft in 2 s") != std::string::npos && s >= 1.4 && s < 4 && few->lost(), "a card whose earlier work does not end is given up by the host");
        check(then.find("can be trusted") != std::string::npos, "and nobody drafts over the cards after that");
        for (int o = 0; o < n; ++o) cu(cudaSetDevice(devices[(size_t) o]), "device"), cu(cudaStreamSynchronize(st[(size_t) o]), "what was left");
        few.reset(), cu(cudaSetDevice(devices[0]), "device");
        give(any_rows(1), {5}), same(1, "behind a draft that was given up, by a source of its own", false);
    }
    // Last, since nothing works after it: a card that never comes
    all->leave_out = n - 1;
    const auto t0 = std::chrono::steady_clock::now();
    std::string said;
    try { all->draft(ask(1)); } catch (const std::exception& e) { said = e.what(); }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  a card that never comes: after %.1f s \"%s\"\n", s, said.c_str());
    check(said.find("did not come") != std::string::npos && s > 5 && s < 25 && all->lost(), "a card that never comes ends the draft in some 10 s");
    all->leave_out = -1, said.clear();
    try { all->draft(ask(1)); } catch (const std::exception& e) { said = e.what(); }
    check(said.find("can be trusted") != std::string::npos, "and nobody drafts over the cards after it");
    all.reset(), one.reset();
    for (int c = 0; c < n; ++c) cu(cudaSetDevice(devices[(size_t) c]), "device"), more[(size_t) c].reset(), cu(cudaStreamDestroy(st[(size_t) c]), "free a stream");
    for (int c = 0; c < n; ++c) cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaEventDestroy(there[(size_t) c]), "free an event"), list_v[(size_t) c].reset(), list_id[(size_t) c].reset();
    cu(cudaSetDevice(devices[0]), "device"), cu(cudaStreamDestroy(alone), "free a stream");
    for (int c = 1; c < n; ++c) cudaSetDevice(devices[(size_t) c]), qs[(size_t) c - 1].reset(), ds[(size_t) c - 1].reset();
    cudaSetDevice(devices[0]);
}
HeadTables made_up_tables() {
    HeadTables h;
    Rng rng(41);
    h.q.resize((size_t) VOCAB * N), h.d.resize((size_t) VOCAB * N / 32), h.w1.resize((size_t) VOCAB * RANK), h.w2.resize((size_t) VOCAB * RANK), h.conf.resize((size_t) N + RANK);
    std::mt19937_64 bits(9);
    for (size_t i = 0; i + 8 <= h.q.size(); i += 8) { const uint64_t b = bits(); std::memcpy(&h.q[i], &b, 8); }
    for (auto& v : h.q) v = std::max<int8_t>(v, -127);
    for (auto& v : h.d) v = h16(rng.uni(1e-3f, 6e-3f));
    for (auto& v : h.w1) v = bf16(rng.normal(0.2f));
    for (auto& v : h.w2) v = bf16(rng.normal(0.2f));
    for (auto& v : h.conf) v = rng.normal(0.05f);
    return h;
}
HeadTables real_tables(const fnx::Gguf& ds, const fnx::Gguf& main) {
    HeadTables h;
    const auto& out = main.t("output.weight");
    if (out.type != fnx::T_Q8_0 || out.ne[0] != N || out.ne[1] != VOCAB) throw std::runtime_error("output.weight: Q8_0 [129280][5120]");
    h.q.resize((size_t) VOCAB * N), h.d.resize((size_t) VOCAB * N / 32);
#pragma omp parallel for
    for (long b = 0; b < (long) h.d.size(); ++b) std::memcpy(&h.d[(size_t) b], out.data + b * 34, 2), std::memcpy(&h.q[(size_t) b * 32], out.data + b * 34 + 2, 32);
    const auto table = [&](const char* name, std::vector<uint16_t>& to) {
        const auto& t = ds.t(name);
        if (t.type != fnx::T_BF16 || t.nbytes != (size_t) VOCAB * RANK * 2) throw std::runtime_error(std::string(name) + ": BF16 [129280][256]");
        to.resize((size_t) VOCAB * RANK), std::memcpy(to.data(), t.data, t.nbytes);
    };
    table("markov_w1.weight", h.w1), table("markov_w2.weight", h.w2);
    const auto& c = ds.t("conf_proj.weight");
    if (c.type != fnx::T_F32 || c.nbytes != ((size_t) N + RANK) * 4) throw std::runtime_error("conf_proj.weight: F32 [5376]");
    h.conf.resize((size_t) N + RANK), std::memcpy(h.conf.data(), c.data, c.nbytes);
    return h;
}

// ---------------------------------------------------------------- real drafts again, in every way that there is (--replay)
// --cards D,D,D,D --models DIR --replay FILE [--ways NAME,..]: the drafts that a lab recorded (src/ds41_draft_record.hpp), from the same rings with the model's own drafter, as the parent launches them and in each other way,
// parent / way / way / parent. The same words, confidences and scores to the bit where a way promises that; the time of a whole draft, launch to results, a number of lanes each. Without FILE (--replay -): rings made up, for the
// bits alone. A way is a set of settings that a DsBlockSource reads when it is made.
struct Way {
    const char* name;
    std::vector<std::pair<const char*, const char*>> set;
    bool exact = true;   // false: the experts' parts are added over the cards, in another order: 99 of 100 lanes with the same five words
};
const std::vector<Way>& ways() {
    static const std::vector<Way> all = {
        {"parent", {}},
        {"newer", {{"FNX_DS41_DRAFT_FAST", "3"}}},
        {"heads2", {{"FNX_DS41_DRAFT_HEADS", "2"}}},
        {"newer+heads2", {{"FNX_DS41_DRAFT_FAST", "3"}, {"FNX_DS41_DRAFT_HEADS", "2"}}},
        {"experts", {{"FNX_DS41_DRAFT_EXPERTS", "1"}}, false},
        {"experts+newer", {{"FNX_DS41_DRAFT_EXPERTS", "1"}, {"FNX_DS41_DRAFT_FAST", "3"}}, false},
        {"experts+heads4", {{"FNX_DS41_DRAFT_EXPERTS", "1"}, {"FNX_DS41_DRAFT_HEADS", "4"}}, false},
        {"experts+heads4+newer", {{"FNX_DS41_DRAFT_EXPERTS", "1"}, {"FNX_DS41_DRAFT_HEADS", "4"}, {"FNX_DS41_DRAFT_FAST", "3"}}, false},
    };
    return all;
}
std::vector<K::DraftRecord> made_up_drafts() {
    Rng rng(77);
    std::vector<K::DraftRecord> out;
    for (int k = 0; k < 40; ++k) {
        K::DraftRecord r;
        for (int l = 0; l < std::array<int, 5>{1, 2, 3, 2, 6}[(size_t) k % 5]; ++l) r.pos.push_back(std::array<int, 7>{3, 126, 127, 128, 254, 255, 700}[(size_t) rng.below(7)] + 256 * rng.below(3)), r.anchor.push_back(rng.below(VOCAB));
        r.rows.resize(r.row_count());
        for (auto& w : r.rows) {   // codes that a stored row may have (none that is no number), a power of two for each 32
            for (auto& c : w.code) c = (uint8_t) ((rng.below(2) << 7) | rng.below(0x78));
            for (auto& s : w.scale) s = (int16_t) (rng.below(5) - 9);
        }
        out.push_back(std::move(r));
    }
    return out;
}
void test_replay(const std::vector<int>& devices, const K::DsparkW& w, const HeadTables& h, const fnx::Gguf& file, const fnx::Gguf& main, const std::string& path, const std::vector<std::string>& wanted, const std::string& words_to) {
    // The attention that an Engine sets for the whole process as it is served, before any graph: without it the drafter runs the older kernels, whose sums round otherwise and take longer
    A::set_fast(true), A::set_mma(true), A::set_pick(true), K::set_tries(K::TRY_GRID_CARRY);
    const bool real = path != "-";
    auto drafts = real ? K::read_draft_records(path) : made_up_drafts();
    {   // of a long recording 220 for each number of lanes, from all over it
        std::map<size_t, size_t> all, seen;
        for (const auto& r : drafts) ++all[r.pos.size()];
        constexpr size_t MOST = 220;
        std::printf("  %zu drafts in it\n", drafts.size());
        drafts.erase(std::remove_if(drafts.begin(), drafts.end(), [&](const K::DraftRecord& r) {
            const size_t n = all[r.pos.size()], i = seen[r.pos.size()]++;
            return n > MOST && i * MOST / n == (i + 1) * MOST / n;
        }), drafts.end());
    }
    const int n = (int) devices.size();
    const auto border = [&](int c) { return VOCAB / n * c; };
    std::vector<cudaStream_t> st(devices.size());
    std::vector<std::unique_ptr<Dev<int8_t>>> qs;
    std::vector<std::unique_ptr<Dev<uint16_t>>> ds;
    std::vector<K::DsBlockSource::Card> others;
    struct On { int device; ~On() { cudaSetDevice(device); } } last{devices[0]};
    for (int c = 0; c < n; ++c) {
        cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaStreamCreateWithFlags(&st[(size_t) c], cudaStreamNonBlocking), "a card's stream"), A::init();
        if (!c) continue;
        const size_t v0 = (size_t) border(c), nv = (size_t) (border(c + 1) - border(c));
        qs.push_back(std::make_unique<Dev<int8_t>>(nv * N)), ds.push_back(std::make_unique<Dev<uint16_t>>(nv * N / 32));
        qs.back()->put(&h.q[v0 * N], nv * N), ds.back()->put(&h.d[v0 * N / 32], nv * N / 32);
        cu(cudaStreamSynchronize(0), "a card's rows of the head");
        others.push_back({devices[(size_t) c], st[(size_t) c], {qs.back()->p, ds.back()->p}, border(c), border(c + 1)});
    }
    cu(cudaSetDevice(devices[0]), "device");
    const K::DsBlockSource::Card first{devices[0], st[0], {}, 0, border(1)};
    // the stage's sums as they are served: two values a word, the witness in a block of its own
    std::vector<K::StageRing> rings(devices.size());
    std::vector<std::unique_ptr<Dev<unsigned long long>>> words;
    for (int c = 0; c < n; ++c) {
        cu(cudaSetDevice(devices[(size_t) c]), "device");
        for (int o = 0; o < n; ++o) if (o != c) {
            const auto e = cudaDeviceEnablePeerAccess(devices[(size_t) o], 0);
            if (e != cudaErrorPeerAccessAlreadyEnabled) cu(e, "peers");
            else cudaGetLastError();
        }
        const auto room = [&](size_t k) { words.push_back(std::make_unique<Dev<unsigned long long>>(k)); return words.back()->p; };
        auto& r = rings[(size_t) c];
        r.card = c, r.count = n, r.pitch = 32, r.mode = K::RING_PAIRS, r.apart = true;
        r.in = room(K::ring_in_words(n, r.pitch)), r.ag = room(K::ring_ag_words(r.pitch)), r.turns.in = room(2 * K::TURN_PEERS);
        cu(cudaDeviceSynchronize(), "a ring");
    }
    for (int c = 0; c < n; ++c) {
        rings[(size_t) c].next_in = rings[(size_t) ((c + 1) % n)].in, rings[(size_t) c].next_ag = rings[(size_t) ((c + 1) % n)].ag;
        for (int o = 0; o < n; ++o) rings[(size_t) c].peer_in[o] = rings[(size_t) o].in, rings[(size_t) c].peer_ag[o] = rings[(size_t) o].ag, rings[(size_t) c].turns.peer[o] = rings[(size_t) o].turns.in;
    }
    cu(cudaSetDevice(devices[0]), "device");
    const auto source = [&](const Way& way) {
        for (const char* k : {"FNX_DS41_DRAFT_HEADS", "FNX_DS41_DRAFT_EXPERTS"}) unsetenv(k);
        setenv("FNX_DS41_DRAFT_AHEAD", "1", 1), setenv("FNX_DS41_DRAFT_FAST", "2", 1), setenv("FNX_DS41_FETCH", "1", 1);   // (as they are served)
        for (const auto& [k, v] : way.set) setenv(k, v, 1);
        auto s = std::make_unique<K::DsBlockSource>(w, devices[0], K::DS_LANES, st[0]);
        s->attach_cards(first, others, h.w1.data(), h.w2.data());
        if (K::draft_heads_option() == 2) s->attach_help();
        if (K::draft_experts_option()[K::MEET_CARDS]) s->attach_split(rings, file, main);
        s->record();
        return s;
    };
    const auto give = [&](K::DsBlockSource& s, const K::DraftRecord& r, int from = 0) {   // the lanes' rings as they were, of the lanes from `from` on
        const auto* at = r.rows.data();
        std::vector<A::Window> ring((size_t) NB * K::DS_RING);
        for (size_t l = 0; l < r.pos.size(); ++l) {
            std::memset(static_cast<void*>(ring.data()), 0, ring.size() * sizeof ring[0]);
            for (int b = 0; b < NB; ++b)
                for (int p = K::DraftRecord::first(r.pos[l]); p <= r.pos[l]; ++p) ring[(size_t) b * K::DS_RING + (size_t) (p % K::DS_RING)] = *at++;
            for (int c = 0; c < n; ++c)
                if (s.rings_on(c)) {
                    const auto [to, bytes] = s.lane_state((int) l + from, c);
                    cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaMemcpy(to, ring.data(), bytes, cudaMemcpyHostToDevice), "a lane's rings"), cu(cudaDeviceSynchronize(), "a lane's rings");
                }
        }
        cu(cudaSetDevice(devices[0]), "device");
    };
    // every card's rings, whole: the same bytes
    const auto level = [&](K::DsBlockSource& s, int lanes) {
        bool ok = true;
        std::vector<char> one, other;
        for (int l = 0; l < lanes; ++l)
            for (int c = 0; c < n; ++c)
                if (s.rings_on(c)) {
                    const auto [from, bytes] = s.lane_state(l, c);
                    auto& to = c ? other : one;
                    to.resize(bytes);
                    cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaDeviceSynchronize(), "a lane's rings"), cu(cudaMemcpy(to.data(), from, bytes, cudaMemcpyDeviceToHost), "a lane's rings");
                    if (c) ok = ok && one == other;
                }
        cu(cudaSetDevice(devices[0]), "device");
        return ok;
    };
    const auto ask = [](const K::DraftRecord& r) {
        std::vector<fnx::BlockRequest> q;
        for (size_t l = 0; l < r.pos.size(); ++l) q.push_back({(int) l, r.pos[l], r.anchor[l]});
        return q;
    };
    const auto scores = [&](const K::DsBlockSource& s, size_t rows) {
        std::vector<float> all;
        for (int c = 0; c < n; ++c) {
            const size_t nv = (size_t) (border(c + 1) - border(c)), at = all.size();
            all.resize(at + rows * nv);
            cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaDeviceSynchronize(), "a card's scores");
            cu(cudaMemcpy(&all[at], s.card_part((size_t) c).first->logits, rows * nv * 4, cudaMemcpyDeviceToHost), "a card's scores");
        }
        cu(cudaSetDevice(devices[0]), "device");
        return all;
    };
    // Drafts behind a window (FNX_DS41_CARD_DRAFT), in each of these ways: the first card alone knows what is asked, from its own count, and with the blocks over the cards it hands out what the others start from. The same words and
    // confidences as when the host asks, to the bit; two of them on their way at once, for other lanes, as two groups of streams have them; one lane counted wrong, put back and drafted again; and behind a draft that nobody takes
    // the rings of every card are what they were, every byte
    std::vector<std::unique_ptr<Dev<float>>> list_v;
    std::vector<std::unique_ptr<Dev<int>>> list_id;
    std::vector<std::unique_ptr<Dev<char>>> more;
    std::vector<cudaEvent_t> there(devices.size());
    K::CardLists lists;
    lists.cards = n, lists.each = 1;
    for (int c = 0; c < n; ++c) {
        cu(cudaSetDevice(devices[(size_t) c]), "device");
        list_v.push_back(std::make_unique<Dev<float>>((size_t) fnx::MAXT)), list_id.push_back(std::make_unique<Dev<int>>((size_t) fnx::MAXT)), more.push_back(std::make_unique<Dev<char>>((size_t) 1 << 20));
        list_v.back()->put(std::vector<float>((size_t) fnx::MAXT, 1.f)), list_id.back()->put(std::vector<int>((size_t) fnx::MAXT, border(c)));
        cu(cudaDeviceSynchronize(), "a card's list"), cu(cudaEventCreate(&there[(size_t) c]), "event");
        lists.v[c] = list_v.back()->p, lists.id[c] = list_id.back()->p;
    }
    cu(cudaSetDevice(devices[0]), "device");
    std::array<std::unique_ptr<Dev<K::CardCount>>, 2> count{std::make_unique<Dev<K::CardCount>>(1), std::make_unique<Dev<K::CardCount>>(1)};
    const auto behind_window = [&](K::DsBlockSource& s, const std::string& name) {
        using Asked = std::vector<fnx::BlockRequest>;
        const auto busy = [&](int from) {   // something for the cards to do, and when each is through with it
            std::vector<cudaEvent_t> ends;
            for (int c = from; c < n; ++c) cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaMemsetAsync(more[(size_t) c]->p, 0, (size_t) 1 << 20, st[(size_t) c]), "a window"), cu(cudaEventRecord(there[(size_t) c], st[(size_t) c]), "its end"), ends.push_back(there[(size_t) c]);
            cu(cudaSetDevice(devices[0]), "device");
            return ends;
        };
        const auto counted = [&](Dev<K::CardCount>& to, const Asked& q) {
            K::CardCount c{};
            c.lanes = c.rows = (int) q.size();
            for (int l = 0; l < c.lanes; ++l) c.lane[l] = {q[(size_t) l].lane, q[(size_t) l].pos, l, 1, 0, 0.f, 1.f, 0.f, 0.f}, c.given[l] = q[(size_t) l].anchor;
            to.put(&c, 1), cu(cudaDeviceSynchronize(), "a count in place");
        };
        const auto image = [&] {   // every lane's rings on every card that keeps them
            std::vector<std::vector<char>> all;
            for (int c = 0; c < n; ++c)
                if (s.rings_on(c)) {
                    cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaDeviceSynchronize(), "the rings");
                    for (int l = 0; l < K::DS_LANES; ++l) {
                        const auto [from, bytes] = s.lane_state(l, c);
                        all.emplace_back(bytes);
                        cu(cudaMemcpy(all.back().data(), from, bytes, cudaMemcpyDeviceToHost), "the rings");
                    }
                }
            cu(cudaSetDevice(devices[0]), "device");
            return all;
        };
        const auto same = [](const fnx::BlockDraft& a, const fnx::BlockDraft& b, bool bits) {
            bool ok = a.size() == b.size();
            for (size_t i = 0; ok && i < a.size(); ++i) ok = a[i].token == b[i].token && (!bits || !std::memcmp(&a[i].acceptance, &b[i].acceptance, 4));
            return ok;
        };
        const auto as_asked = [](const Asked& a, const Asked& b) {
            bool ok = a.size() == b.size();
            for (size_t i = 0; ok && i < a.size(); ++i) ok = a[i].lane == b[i].lane && a[i].pos == b[i].pos && a[i].anchor == b[i].anchor;
            return ok;
        };
        const auto at = [](const K::DraftRecord& r, int from) {
            Asked q;
            for (size_t l = 0; l < r.pos.size(); ++l) q.push_back({from + (int) l, r.pos[l], r.anchor[l]});
            return q;
        };
        long lanes = 0, bits = 0, twos = 0, again = 0, back = 0, looks = 0;
        for (size_t k = 0; k + 1 < drafts.size() && looks < 40; ++k, ++looks) {
            const auto &r = drafts[k], &q = drafts[k + 1];
            const bool two = r.pos.size() <= 3 && q.pos.size() <= 3, wrong = k % 2 && r.pos[0] > 0;
            const auto a = at(r, 0), b = two ? at(q, 3) : Asked{};
            const auto rings = [&] { give(s, r); if (two) give(s, q, 3); };
            rings();
            const auto was = image();
            const auto want_a = s.draft(a), want_b = two ? s.draft(b) : std::vector<fnx::BlockDraft>{};
            rings();
            const auto lone = s.draft({a[0]});
            rings();
            auto off = a;
            if (wrong) --off[0].pos, off[0].anchor = (off[0].anchor + 1) % VOCAB;   // a row too few, and another word: its draft writes over the lane's own last row
            counted(*count[0], off);
            if (two) counted(*count[1], b);
            const int fa = s.follow(count[0]->p, lists, (int) a.size(), busy(1)), fb = two ? s.follow(count[1]->p, lists, (int) b.size(), busy(1)) : -1;
            const auto got_a = s.followed(fa);
            check(as_asked(got_a.asked, off), name + ": the first card's own requests");
            for (size_t l = wrong; l < a.size(); ++l, ++lanes) bits += same(got_a.drafts[l], want_a[l], !wrong);
            if (wrong) {
                s.put_back({0});
                ++lanes, ++again, bits += same(s.draft({a[0]})[0], lone[0], true);
            }
            if (two) {
                const auto got_b = s.followed(fb);
                check(as_asked(got_b.asked, b), name + ": the first card's own requests, of the second draft on its way");
                for (size_t l = 0; l < b.size(); ++l, ++lanes) bits += same(got_b.drafts[l], want_b[l], true);
                ++twos;
            }
            rings();
            check(s.begin(a), name + ": a draft in two halves"), busy(0);
            const auto halves = s.take();
            for (size_t l = 0; l < a.size(); ++l, ++lanes) bits += same(halves[l], want_a[l], true);
            rings();
            counted(*count[0], off);
            const int nobodys = s.follow(count[0]->p, lists, (int) a.size(), busy(1));
            std::vector<int> all;
            for (const auto& x : a) all.push_back(x.lane);
            s.drop(nobodys), s.put_back(all), busy(0), s.land_dropped();
            back += image() == was;
        }
        std::printf("  %-20s behind a window: %ld of %ld lanes' drafts as the host asks for them, to the bit; %ld times two on their way, %ld lanes put back and drafted again; the rings of every card as before behind %ld of %ld drafts that nobody took\n",
                    name.c_str(), bits, lanes, twos, again, back, looks);
        check(bits == lanes, name + ": other drafts behind a window than the host's own");
        check(back == looks, name + ": the rings are not what they were behind a draft that nobody took");
    };
    std::array<long, K::DS_LANES + 1> kinds{};
    for (const auto& r : drafts) ++kinds[r.pos.size()];
    // every way's words with their chances, a line a lane: what of them a text kept can be counted from it later, without a card
    std::ofstream told;
    if (!words_to.empty() && !(told.open(words_to), told)) throw std::runtime_error("cannot write " + words_to);
    const auto tell = [&](const char* way, size_t k, const K::DraftRecord& r, const std::vector<fnx::BlockDraft>& got) {
        for (size_t l = 0; told.is_open() && l < got.size(); ++l) {
            told << way << ' ' << k << ' ' << l << ' ' << r.pos.size() << ' ' << r.pos[l] << ' ' << r.anchor[l];
            for (const auto& p : got[l]) told << ' ' << p.token << ' ' << p.acceptance;
            told << '\n';
        }
    };
    std::printf("  %zu drafts (%s):", drafts.size(), real ? "recorded" : "made-up rings");
    for (size_t l = 1; l < kinds.size(); ++l) if (kinds[l]) std::printf(" %ld of %zu lanes", kinds[l], l);
    std::printf("\n");
    check(!drafts.empty(), "a recording without a draft");
    const auto base = source(ways()[0]);
    if (real) {   // the words of then, by the parent's way: is this the recording's drafter?
        long lanes = 0, as_then = 0;
        for (size_t k = 0; k < drafts.size(); ++k) {
            const auto& r = drafts[k];
            give(*base, r);
            const auto got = base->draft(ask(r));
            tell("parent", k, r, got);
            for (size_t l = 0; l < got.size(); ++l, ++lanes) {
                bool ok = true;
                for (int i = 0; i < BLK; ++i) ok = ok && got[l][(size_t) i].token == r.words[l * BLK + (size_t) i];
                as_then += ok;
            }
        }
        std::printf("  the parent's way: %ld of %ld lanes' five words are those of then\n", as_then, lanes);
        check(as_then == lanes, "the parent's way gives other words than the lab's drafter did");
    }
    if (wanted.empty() || std::find(wanted.begin(), wanted.end(), ways()[0].name) != wanted.end()) behind_window(*base, ways()[0].name);
    for (const auto& way : ways()) {
        if (&way == &ways()[0] || (!wanted.empty() && std::find(wanted.begin(), wanted.end(), way.name) == wanted.end())) continue;
        try {   // (one that can't be made, or fails, is told; the others still have their turn)
        const auto t0 = std::chrono::steady_clock::now();
        const auto s = source(way);
        std::printf("  %-16s made in %.1f s\n", way.name, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        long lanes = 0, words = 0, bits = 0, looked = 0, equal = 0;
        std::array<long, BLK> from{};   // lanes whose first other word is their i-th
        std::map<int, std::array<std::vector<double>, 2>> times;
        for (size_t k = 0; k < drafts.size(); ++k) {
            const auto& r = drafts[k];
            give(*base, r), give(*s, r);
            std::array<std::vector<fnx::BlockDraft>, 2> got;
            for (const int which : {0, 1, 1, 0}) {   // (a draft over the same rings again: its own five rows are written anew)
                const auto from = std::chrono::steady_clock::now();
                got[(size_t) which] = (which ? *s : *base).draft(ask(r));
                times[(int) r.pos.size()][(size_t) which].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count());
            }
            tell(way.name, k, r, got[1]);
            for (size_t l = 0; l < r.pos.size(); ++l, ++lanes) {
                bool same = true, exact = true;
                for (int i = 0; i < BLK; ++i) {
                    const auto &a = got[0][l][(size_t) i], &b = got[1][l][(size_t) i];
                    same = same && a.token == b.token, exact = exact && a.token == b.token && !std::memcmp(&a.acceptance, &b.acceptance, 4);
                }
                words += same, bits += exact;
                for (int i = 0; i < BLK && !same; ++i)
                    if (got[0][l][(size_t) i].token != got[1][l][(size_t) i].token) { ++from[(size_t) i]; break; }
            }
            if (s->rings_on(1) && k % 10 == 0) check(level(*s, (int) r.pos.size()), std::string(way.name) + ": the cards' rings differ behind a draft");
            if (way.exact && k % 40 == 0) {   // (the scores lie on the cards that both share only as long as nobody else drafts: each has room of its own)
                const auto a = scores(*base, r.pos.size() * BLK), b = scores(*s, r.pos.size() * BLK);
                ++looked, equal += !std::memcmp(a.data(), b.data(), a.size() * 4);
            }
        }
        std::printf("  %-16s %ld of %ld lanes with the same five words, %ld with the same confidences, too; every score the same in %ld of %ld drafts looked at\n", way.name, words, lanes, bits, equal, looked);
        if (words != lanes) std::printf("  %-16s the first other word is a lane's 1st in %ld, 2nd %ld, 3rd %ld, 4th %ld, 5th %ld\n", way.name, from[0], from[1], from[2], from[3], from[4]);
        if (way.exact) check(bits == lanes && equal == looked, std::string(way.name) + ": other bits than the parent's way");
        else if (real) check(words * 100 >= lanes * 99, std::string(way.name) + ": fewer than 99 of 100 lanes with the parent's five words");
        if (s->rings_on(1)) {   // rows seeded as a window's and a read's are, over the end of a ring too, and a lane that begins again
            Rng rng(5);
            std::vector<float> tap((size_t) K::DS_SEED_ROWS * K::DS_TAP_W);
            for (int round = 0; round < 6; ++round) {
                for (auto& v : tap) v = rng.normal(1.0f);
                std::vector<K::DsSeedRow> rows((size_t) K::DS_SEED_ROWS);
                for (int i = 0; i < K::DS_SEED_ROWS; ++i) rows[(size_t) i] = {i % 3 + round % 2 * 3, 230 + 97 * round + i / 3};
                cu(cudaMemcpy(s->taps, tap.data(), tap.size() * 4, cudaMemcpyHostToDevice), "taps"), cu(cudaMemcpy(s->seed_rows, rows.data(), rows.size() * sizeof rows[0], cudaMemcpyHostToDevice), "seed rows"), cu(cudaDeviceSynchronize(), "taps");
                s->seed(K::DS_SEED_ROWS), cu(cudaStreamSynchronize(st[0]), "seed");
                check(level(*s, K::DS_LANES), std::string(way.name) + ": the cards' rings differ behind a seed");
            }
            for (int c = 0; c < n; ++c) cu(cudaSetDevice(devices[(size_t) c]), "device"), s->reset(1, st[(size_t) c], c), cu(cudaStreamSynchronize(st[(size_t) c]), "reset");
            cu(cudaSetDevice(devices[0]), "device");
            check(level(*s, K::DS_LANES), std::string(way.name) + ": the cards' rings differ behind a lane's reset");
        }
        behind_window(*s, way.name);
        for (auto& [L, t] : times) {
            for (auto& v : t) std::sort(v.begin(), v.end());
            const auto mid = [](const std::vector<double>& v) { return v[v.size() / 2]; };
            double mean[2] = {};
            for (int x : {0, 1}) { size_t m = 0; for (size_t i = t[(size_t) x].size() / 10; i < t[(size_t) x].size() - t[(size_t) x].size() / 10; ++i, ++m) mean[x] += t[(size_t) x][i]; mean[x] /= (double) std::max<size_t>(m, 1); }
            std::printf("  time %-16s %d lanes, %4zu drafts each: parent %6.0f us, %6.0f: %+6.0f us (means without the outer tenths: %+6.0f)\n", way.name, L, t[0].size(), mid(t[0]), mid(t[1]), mid(t[1]) - mid(t[0]), mean[1] - mean[0]);
        }
        } catch (const std::exception& e) {
            check(false, std::string(way.name) + ": " + e.what());
            cu(cudaSetDevice(devices[0]), "device");
        }
    }
    for (int c = 0; c < n; ++c) cu(cudaSetDevice(devices[(size_t) c]), "device"), cu(cudaDeviceSynchronize(), "the end");
    for (int c = 0; c < n; ++c) cudaSetDevice(devices[(size_t) c]), list_v[(size_t) c].reset(), list_id[(size_t) c].reset(), more[(size_t) c].reset(), cudaEventDestroy(there[(size_t) c]);
    cudaSetDevice(devices[0]), count[0].reset(), count[1].reset();
    for (int c = 1; c < n; ++c) cudaSetDevice(devices[(size_t) c]), qs[(size_t) c - 1].reset(), ds[(size_t) c - 1].reset();
    for (int c = 0, k = 0; c < n; ++c) { cudaSetDevice(devices[(size_t) c]); for (int j = 0; j < 3; ++j) words[(size_t) k++].reset(); }
}

void test_dense(cudaStream_t st) {
    std::printf("dense: Q8_0 (split) x q8_1 rows against exact integer math\n");
    struct Shape {
        int K, nout, groups;
    };
    const Shape shapes[] = {{5120, 1280, 1}, {1280, 4096, 1}, {4096, 1024, 8}, {8192, 520, 1}, {15360, 256, 1}, {256, 33, 3}};
    const int rows[] = {1, 3, 5, 16, 30, 33, 64};
    Rng rng(11);
    for (const Shape& sh : shapes) {
        const int kb = sh.K / 32, nr = sh.nout * sh.groups;
        std::vector<int8_t> wq((size_t) nr * sh.K);
        std::vector<uint16_t> wd((size_t) nr * kb);
        for (auto& v : wq) v = (int8_t) (rng.below(255) - 127);
        for (auto& v : wd) v = h16(rng.uni(1e-3f, 2e-2f));
        const int TM = 64, xs = sh.groups * kb;
        std::vector<Q81> x((size_t) TM * xs);
        for (auto& b : x) {
            b.d = h16(rng.uni(1e-3f, 5e-2f));
            b.s = 0;
            for (auto& q : b.q) q = (int8_t) (rng.below(255) - 127);
        }
        Dev<int8_t> dq(wq.size());
        Dev<uint16_t> dd(wd.size());
        Dev<Q81> dx(x.size());
        dq.put(wq);
        dd.put(wd);
        dx.put(x);
        fnx::Q8S w;
        w.q = dq.p;
        w.d = dd.p;
        Bar bar("dense K " + std::to_string(sh.K) + " x " + std::to_string(sh.nout) + " (" + std::to_string(sh.groups) + " groups), 64 rows");
        // 64 rows against exact integer math (every 5th output: the rest share their code paths); every other row count
        // gives each row's bits as the 64-row launch (a row's result does not depend on the window)
        const int ys = nr + 3;
        Dev<float> dfull((size_t) 64 * ys);
        cu(cudaDeviceSynchronize(), "dense: the buffers ready");
        K::dense(w, sh.K, sh.nout, sh.groups, dx.p, xs, dfull.p, ys, 64, st);
        cu(cudaStreamSynchronize(st), "dense");
        const std::vector<float> full = dfull.get((size_t) 64 * ys);
        for (int t = 0; t < 64; ++t)
            for (int row = t % 5; row < nr; row += 5) {
                const int g = row / sh.nout;
                double ex = 0, mag = 0;
                for (int b = 0; b < kb; ++b) {
                    long sum = 0;
                    const Q81& xb = x[(size_t) t * xs + g * kb + b];
                    for (int i = 0; i < 32; ++i) sum += (long) wq[(size_t) row * sh.K + b * 32 + i] * xb.q[i];
                    const double pr = (double) R::f16(wd[(size_t) row * kb + b]) * R::f16(xb.d) * (double) sum;
                    ex += pr;
                    mag += std::fabs(pr);
                }
                bar.see(std::fabs(full[(size_t) t * ys + row] - ex), 1e-5 * mag + 1e-30);
            }
        for (int t = 0; t < 64; ++t)
            for (int c = nr; c < ys; ++c) check(full[(size_t) t * ys + c] == 0.0f, "dense: wrote past the output's columns");
        for (int T : rows) {
            if (T == 64) continue;
            Dev<float> dy((size_t) T * ys);
            K::dense(w, sh.K, sh.nout, sh.groups, dx.p, xs, dy.p, ys, T, st);
            cu(cudaStreamSynchronize(st), "dense");
            const std::vector<float> y = dy.get((size_t) T * ys);
            check(std::memcmp(y.data(), full.data(), y.size() * 4) == 0, "dense: a row's bits at " + std::to_string(T) + " rows");
        }
        bar.done();
    }
}

void test_router(cudaStream_t st) {
    std::printf("route at DSpark's 128 experts, top 3\n");
    Rng rng(12);
    std::vector<float> W((size_t) NE * N), bias(NE);
    for (auto& v : W) v = rng.normal(0.02f);
    for (auto& v : bias) v = rng.normal(0.05f);
    Dev<float> dW(W.size()), db(NE), dx((size_t) 30 * N), dl((size_t) 30 * NE), dtw((size_t) 30 * TK);
    Dev<int> dti((size_t) 30 * TK), dnj(1), dnc(1);
    Dev<fnx::Job> djobs((size_t) 30 * TK);
    Dev<unsigned> dgm(30), dcnt(1);
    dW.put(W);
    db.put(bias);
    Bar lb("router logits against a double dot"), wb("router weights against the reference's on the card's logits");
    for (int T : {1, 5, 16, 30}) {
        std::vector<float> x((size_t) T * N);
        for (auto& v : x) v = rng.normal(1.0f);
        dx.put(x);
        K::RouteW rw;
        rw.W = dW.p;
        rw.bias = db.p;
        rw.scale = 1.5f;
        K::RouteOut ro;
        ro.logits = dl.p;
        ro.topi = dti.p;
        ro.topw = dtw.p;
        ro.jobs = djobs.p;
        ro.njobs = dnj.p;
        ro.gmask = dgm.p;
        ro.ncpu = dnc.p;
        ro.counter = dcnt.p;
        K::route(rw, dx.p, ro, nullptr, T, st, NE, TK);
        cu(cudaStreamSynchronize(st), "route");
        const auto lg = dl.get((size_t) T * NE);
        const auto ti = dti.get((size_t) T * TK);
        const auto tw = dtw.get((size_t) T * TK);
        const auto jobs = djobs.get((size_t) T * TK);
        const int nj = dnj.get(1)[0], nc = dnc.get(1)[0];
        const auto gm = dgm.get((size_t) T);
        check(nc == 0, "route: no CPU entries with every expert in VRAM");
        std::vector<int> seen((size_t) T * TK, 0);
        int last_first = -1;
        for (int j = 0; j < nj; ++j) {
            const fnx::Job& jb = jobs[(size_t) j];
            check(jb.n >= 1 && jb.n <= K::JOB_ROWS, "route: a job's rows");
            check(jb.out[0] > last_first, "route: jobs numbered by their first pick");
            last_first = jb.out[0];
            for (int s = 0; s < jb.n; ++s) {
                const int p = jb.out[s];
                check(p >= 0 && p < T * TK && ti[(size_t) p] == jb.w && p / TK == jb.y[s] && (s == 0 || jb.out[s - 1] < p), "route: a job's picks");
                if (p >= 0 && p < T * TK) ++seen[(size_t) p];
            }
        }
        for (int p = 0; p < T * TK; ++p) check(seen[(size_t) p] == 1, "route: every pick in one job");
        for (int t = 0; t < T; ++t) {
            check(gm[(size_t) t] == (1u << TK) - 1u, "route: every pick on the cards");
            double mag = 0;
            for (int e = 0; e < NE; ++e) {
                double d = 0;
                mag = 0;
                for (int i = 0; i < N; ++i) {
                    d += (double) W[(size_t) e * N + i] * x[(size_t) t * N + i];
                    mag += std::fabs((double) W[(size_t) e * N + i] * x[(size_t) t * N + i]);
                }
                lb.see(std::fabs(lg[(size_t) t * NE + e] - d), 6e-6 * mag);
            }
            const Vec row(lg.begin() + (size_t) t * NE, lg.begin() + (size_t) (t + 1) * NE);
            const R::Routing rr = R::router(row, bias.data(), TK, 1.5f);
            for (int k = 0; k < TK; ++k) {
                check(rr.ids[(size_t) k] == ti[(size_t) t * TK + k], "route: the picks and their order (row " + std::to_string(t) + ")");
                wb.see(std::fabs(tw[(size_t) t * TK + k] - rr.weights[(size_t) k]), 1e-5 * std::fabs(rr.weights[(size_t) k]) + 1e-7);
            }
        }
    }
    lb.done();
    wb.done();
}

void test_attention(cudaStream_t st) {
    std::printf("attention_window: the window to pos and the block's 5 rows ahead, against the reference's sparse_attn\n");
    Rng rng(13);
    const int pos[] = {0, 1, 4, 122, 126, 127, 128, 250, 251, 1000};
    const int T = (int) (sizeof pos / sizeof *pos), H = 64;
    Dev<A::Window> ring((size_t) T * K::DS_RING);
    std::vector<A::Row> rows((size_t) T), wrows;
    std::vector<float> kv;
    for (int t = 0; t < T; ++t) {
        rows[(size_t) t] = A::Row{};
        rows[(size_t) t].pos = pos[t];
        rows[(size_t) t].ring = ring.p + (size_t) t * K::DS_RING;
        for (int p = std::max(0, pos[t] - 127); p <= pos[t] + BLK; ++p) {
            A::Row r{};
            r.pos = p;
            r.ring = rows[(size_t) t].ring;
            wrows.push_back(r);
            for (int i = 0; i < 512; ++i) kv.push_back(rng.normal(1.0f));
        }
    }
    // the rows written through window_store (rope, FP8, the record), at most 8192 a call
    Dev<A::Row> dw(wrows.size());
    Dev<float> dkv(kv.size());
    dw.put(wrows);
    dkv.put(kv);
    for (size_t a = 0; a < wrows.size(); a += 8192) {
        const int n = (int) std::min<size_t>(8192, wrows.size() - a);
        A::window_store(dkv.p + a * 512, dw.p + a, K::DS_RING, n, false, st);
    }
    const std::vector<float> rounded = dkv.get(kv.size());   // the rows as the records hold them
    std::vector<float> q((size_t) T * H * 512), sinks(H);
    for (auto& v : q) v = rng.normal(0.5f);
    for (auto& v : sinks) v = rng.normal(1.0f);
    Dev<float> dq(q.size()), ds(H), dpart(A::part_floats(T, 8)), dout(q.size());
    Dev<A::Row> dr(rows.size());
    dq.put(q);
    ds.put(sinks);
    dr.put(rows);
    A::attention_window(dq.p, ds.p, dr.p, K::DS_RING, BLK, dpart.p, dout.p, 8, T, st);
    cu(cudaStreamSynchronize(st), "attention_window");
    const std::vector<float> out = dout.get(q.size());
    Bar bar("attention over ring positions max(0, p - 127) .. p + 5, 64 heads");
    size_t at = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<const float*> rr;
        for (int p = std::max(0, pos[t] - 127); p <= pos[t] + BLK; ++p, ++at) rr.push_back(rounded.data() + at * 512);
        for (int h = 0; h < H; ++h) {
            const Vec ref = R::sparse_attn(q.data() + ((size_t) t * H + h) * 512, rr, sinks[(size_t) h]);
            for (int i = 0; i < 512; ++i) bar.see(std::fabs(out[((size_t) t * H + h) * 512 + i] - ref[(size_t) i]), 3e-6 + 2e-5 * std::fabs(ref[(size_t) i]));
        }
    }
    bar.done();
}

// the chain alone: random logits, Markov matrices and confidences; drafts exact (but at a top-2 gap below 1e-4),
// confidences to 1e-5 of their terms
// NaN over some of the shared memory of every SM: a kernel does not find it cleared
__global__ void k_spoil(unsigned long long* out) {
    __shared__ unsigned m[8192];   // 32 KB, four blocks an SM
#pragma unroll 1
    for (int i = threadIdx.x; i < 8192; i += blockDim.x) m[i] = 0x7fc00000u;
    __syncthreads();
    if (m[(threadIdx.x + blockIdx.x) & 8191] == 1u) *out = 1ull;   // (so that it is not left out)
}
void test_chain(cudaStream_t st) {
    std::printf("the Markov chain: bias, argmax and confidence, 5 steps a lane\n");
    Rng rng(14);
    const int L = K::DS_LANES, T = L * BLK;
    std::vector<uint16_t> w1((size_t) VOCAB * RANK), w2((size_t) VOCAB * RANK);
    for (auto& v : w1) v = bf16(rng.normal(0.3f));
    for (auto& v : w2) v = bf16(rng.normal(0.3f));
    std::vector<float> conf(N + RANK), logits((size_t) T * VOCAB), conf_h(T);
    for (auto& v : conf) v = rng.normal(0.05f);
    for (auto& v : logits) v = rng.normal(2.0f);
    for (auto& v : conf_h) v = rng.normal(1.0f);
    std::vector<int> tok(L);
    for (auto& v : tok) v = rng.below(VOCAB);
    Dev<uint16_t> d1(w1.size()), d2(w2.size());
    Dev<float> dc(conf.size());
    d1.put(w1);
    d2.put(w2);
    dc.put(conf);
    Dev<char> sb(K::dspark_scratch_bytes());
    K::DsScratch s = K::dspark_scratch(sb.p);
    cu(cudaMemcpy(s.logits, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice), "logits");
    cu(cudaMemcpy(s.conf_h, conf_h.data(), conf_h.size() * 4, cudaMemcpyHostToDevice), "conf_h");
    cu(cudaMemcpy(s.tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "tok");
    K::DsparkW w;
    w.markov_w1 = d1.p;
    w.markov_w2 = d2.p;
    w.conf = dc.p;
    Dev<int> dd((size_t) T);
    Dev<float> dcf((size_t) T);
    K::dspark_chain(w, L, dd.p, dcf.p, s, st);
    cu(cudaStreamSynchronize(st), "chain");
    const auto drafts = dd.get((size_t) T);
    const auto cf = dcf.get((size_t) T);
    // the same with four rows of the table on their way together (DsScratch::ahead): every logit, draft and confidence the same bits, for one to all lanes, and nothing written for a lane that is not
    // there. Three to five run in the room for six. The missing ones' logits are NaN and their tokens no row of the table, so that using one shows or faults. The shared memory is filled with NaN
    // before, which is a try at best: the kernel may be given another part of it, and what it reads there and throws away does not show in any output
    for (int lanes = 1; lanes <= L; ++lanes) {
        std::vector<float> z[2];
        std::vector<int> o[2];
        std::vector<float> c[2];
        auto from = logits;
        auto first = tok;
        for (size_t i = (size_t) lanes * BLK * VOCAB; i < from.size(); ++i) from[i] = NAN;
        for (size_t l = (size_t) lanes; l < first.size(); ++l) first[l] = 0x7fffffff;
        for (const int way : {0, 1}) {
            cu(cudaMemcpy(s.logits, from.data(), from.size() * 4, cudaMemcpyHostToDevice), "logits");
            cu(cudaMemcpy(s.tok, first.data(), first.size() * 4, cudaMemcpyHostToDevice), "tok");
            cu(cudaDeviceSynchronize(), "chain, both ways");
            s.ahead = way, s.once = way && lanes % 3 != 1;   // (the hint: two, three, five and six lanes)
            k_spoil<<<640, 256, 0, st>>>(s.best);
            K::dspark_chain(w, lanes, dd.p, dcf.p, s, st);
            cu(cudaStreamSynchronize(st), "chain, both ways");
            z[way].resize(from.size());
            cu(cudaMemcpy(z[way].data(), s.logits, z[way].size() * 4, cudaMemcpyDeviceToHost), "logits back");
            o[way] = dd.get((size_t) lanes * BLK), c[way] = dcf.get((size_t) lanes * BLK);
        }
        s.ahead = s.once = false;
        const size_t used = (size_t) lanes * BLK * VOCAB;
        const std::string what = "chain with loads ahead, " + std::to_string(lanes) + " lanes: ";
        check(!std::memcmp(z[0].data(), z[1].data(), used * 4) && o[0] == o[1] && !std::memcmp(c[0].data(), c[1].data(), c[0].size() * 4), what + "other bits");
        check(!std::memcmp(from.data() + used, z[1].data() + used, (from.size() - used) * 4), what + "wrote the logits of a lane that is not there");
        check(std::all_of(z[1].begin(), z[1].begin() + (ptrdiff_t) used, [](float v) { return std::isfinite(v); }), what + "something that is not finite");
    }
    Bar cb("chain confidence (h part given)");
    int ties = 0;
    for (int l = 0; l < L; ++l) {
        int cur = tok[(size_t) l];
        for (int i = 0; i < BLK; ++i) {
            const int t = l * BLK + i;
            Vec e(RANK);
            for (int r = 0; r < RANK; ++r) e[(size_t) r] = bf16f(w1[(size_t) cur * RANK + r]);
            int best = 0;
            float b1 = -INFINITY, b2 = -INFINITY;
            for (int v = 0; v < VOCAB; ++v) {
                float b = 0;
                for (int r = 0; r < RANK; ++r) b += bf16f(w2[(size_t) v * RANK + r]) * e[(size_t) r];
                const float z = logits[(size_t) t * VOCAB + v] + b;
                if (z > b1) b2 = b1, b1 = z, best = v;
                else if (z > b2) b2 = z;
            }
            double c = conf_h[(size_t) t], mag = std::fabs(conf_h[(size_t) t]);
            for (int r = 0; r < RANK; ++r) c += (double) conf[(size_t) (N + r)] * e[(size_t) r], mag += std::fabs(conf[(size_t) (N + r)] * e[(size_t) r]);
            cb.see(std::fabs(cf[(size_t) t] - c), 1e-5 * mag + 1e-6);
            if (drafts[(size_t) t] != best) {
                if (b1 - b2 < 1e-4f) {
                    ++ties;
                    break;
                }
                check(false, "chain: lane " + std::to_string(l) + " step " + std::to_string(i) + " drafted " + std::to_string(drafts[(size_t) t]) +
                                 ", the reference " + std::to_string(best));
                break;
            }
            cur = best;
        }
    }
    cb.done();
    std::printf("  chain: %d near ties (gap < 1e-4) left unchecked\n", ties);
}

// ---------------------------------------------------------------- parts 2 and 3: the real weights
// the reference's weights: the card's own (the requantized Q8_0 rows) where q8, else the file's
P::Weights ref_weights(const fnx::Gguf& ds, const fnx::Gguf& main, const K::DsparkDev& dev, bool q8) {
    auto vec = [&](const std::string& n) {
        const fnx::Tensor& t = ds.t(n);
        if (t.type != fnx::T_F32) throw std::runtime_error(n + ": F32");
        const size_t c = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        Vec v(c);
        std::memcpy(v.data(), t.data, c * 4);
        return v;
    };
    auto mat = [&](const fnx::Tensor& t) { return P::Mat{(int) t.type, (int) t.ne[0], (int) t.ne[1], (int) t.ne[2], t.data}; };
    auto qmat = [&](const std::string& n) {
        const fnx::Tensor& t = ds.t(n);
        if (!q8) return mat(t);
        const auto it = dev.q8_host.find(n);
        if (it == dev.q8_host.end()) throw std::runtime_error(n + ": no requantized rows kept");
        return P::Mat{(int) fnx::T_Q8_0, (int) t.ne[0], (int) t.ne[1], 1, it->second.data()};
    };
    P::Weights w;
    w.q8 = q8;
    for (int b = 0; b < NB; ++b) {
        P::Block& L = w.blk[b];
        const std::string p = "blk." + std::to_string(b) + ".";
        L.attn_norm = vec(p + "attn_norm.weight");
        L.q_a_norm = vec(p + "attn_q_a_norm.weight");
        L.kv_norm = vec(p + "attn_kv_a_norm.weight");
        L.sinks = vec(p + "attn_sinks.weight");
        L.ffn_norm = vec(p + "ffn_norm.weight");
        L.router = vec(p + "ffn_gate_inp.weight");
        L.bias = vec(p + "exp_probs_b.bias");
        L.hc_attn_fn = vec(p + "hc_attn_fn.weight");
        L.hc_attn_scale = vec(p + "hc_attn_scale.weight");
        L.hc_attn_base = vec(p + "hc_attn_base.weight");
        L.hc_ffn_fn = vec(p + "hc_ffn_fn.weight");
        L.hc_ffn_scale = vec(p + "hc_ffn_scale.weight");
        L.hc_ffn_base = vec(p + "hc_ffn_base.weight");
        L.q_a = qmat(p + "attn_q_a.weight");
        L.q_b = qmat(p + "attn_q_b.weight");
        L.kv = qmat(p + "attn_kv.weight");
        L.o_a = qmat(p + "attn_output_a.weight");
        L.o_b = qmat(p + "attn_output_b.weight");
        L.sh_gate = qmat(p + "ffn_gate_shexp.weight");
        L.sh_up = qmat(p + "ffn_up_shexp.weight");
        L.sh_down = qmat(p + "ffn_down_shexp.weight");
        L.gate = mat(ds.t(p + "ffn_gate_exps.weight"));
        L.up = mat(ds.t(p + "ffn_up_exps.weight"));
        L.down = mat(ds.t(p + "ffn_down_exps.weight"));
        L.lim_exp = (float) ds.float_array_keys().at("dflash.swiglu_clamp_exp")[(size_t) b];
        L.lim_sh = (float) ds.float_array_keys().at("dflash.swiglu_clamp_shexp")[(size_t) b];
    }
    w.fc = qmat("fc.weight");
    w.markov_w1 = mat(ds.t("markov_w1.weight"));
    w.markov_w2 = mat(ds.t("markov_w2.weight"));
    w.head = mat(main.t("output.weight"));
    w.embd = mat(main.t("token_embd.weight"));
    w.enc_norm = vec("enc.output_norm.weight");
    w.out_norm = vec("output_norm.weight");
    w.conf = vec("conf_proj.weight");
    return w;
}

// the card's state for parts 2 and 3: six lanes' rings, the scratch, requests and outputs
struct Card {
    Dev<A::Window> rings{(size_t) K::DS_LANES * NB * K::DS_RING};
    Dev<K::DsLane> lanes{(size_t) K::DS_LANES};
    Dev<char> scratch{K::dspark_scratch_bytes()};
    K::DsScratch s;
    Dev<K::DsReq> reqs{(size_t) K::DS_LANES};
    Dev<int> drafts{(size_t) K::DS_ROWS};
    Dev<float> conf{(size_t) K::DS_ROWS};
    Dev<K::DsSeedRow> seed_rows{(size_t) K::DS_SEED_ROWS};
    Dev<float> taps{(size_t) K::DS_SEED_ROWS * K::DS_TAP_W};
    Card() {
        std::vector<K::DsLane> l((size_t) K::DS_LANES);
        for (int i = 0; i < K::DS_LANES; ++i)
            for (int b = 0; b < NB; ++b) l[(size_t) i].ring[b] = rings.p + ((size_t) i * NB + b) * K::DS_RING;
        lanes.put(l);
        s = K::dspark_scratch(scratch.p);
        K::dspark_prepare(s);
    }
};
// what a pass left: the lanes' drafts, confidences, rows' h and biased logits, each block's picks
struct Out {
    std::vector<int> drafts, topi;
    std::vector<float> conf, h, logits;
};
Out pass_out(const Card& c, int L) {
    const int T = L * BLK;
    Out o;
    o.drafts = c.drafts.get((size_t) T);
    o.conf = c.conf.get((size_t) T);
    o.h.resize((size_t) T * N);
    o.logits.resize((size_t) T * VOCAB);
    o.topi.resize((size_t) NB * K::DS_ROWS * TK);
    cu(cudaMemcpy(o.h.data(), c.s.h, o.h.size() * 4, cudaMemcpyDeviceToHost), "h");
    cu(cudaMemcpy(o.logits.data(), c.s.logits, o.logits.size() * 4, cudaMemcpyDeviceToHost), "logits");
    cu(cudaMemcpy(o.topi.data(), c.s.topi, o.topi.size() * 4, cudaMemcpyDeviceToHost), "picks");
    return o;
}
// a lane slot's main position and anchor
struct Lane {
    int pos = 0, anchor = 0;
};
// the reference's ring rows by (lane slot, position), each block's
using RefRings = std::map<std::pair<int, int>, std::array<Vec, NB>>;
// seed lane slots' positions max(0, pos - 127) .. pos with taps(slot, position), on the card and in the reference
void seed(const K::DsparkW& gw, const P::Weights& w, Card& c, const std::vector<Lane>& lanes,
          const std::function<const float*(int, int)>& taps, RefRings& ref, cudaStream_t st) {
    std::vector<K::DsSeedRow> sr;
    std::vector<Vec> tv;
    std::vector<int> tpos, tlane;
    for (size_t l = 0; l < lanes.size(); ++l)
        for (int p = std::max(0, lanes[l].pos - 127); p <= lanes[l].pos; ++p) {
            sr.push_back({(int) l, p});
            const float* t = taps((int) l, p);
            tv.emplace_back(t, t + K::DS_TAP_W);
            tpos.push_back(p);
            tlane.push_back((int) l);
        }
    for (size_t a = 0; a < sr.size(); a += K::DS_SEED_ROWS) {
        const int n = (int) std::min<size_t>(K::DS_SEED_ROWS, sr.size() - a);
        c.seed_rows.put(sr.data() + a, (size_t) n);
        for (int i = 0; i < n; ++i)
            cu(cudaMemcpy(c.taps.p + (size_t) i * K::DS_TAP_W, tv[a + (size_t) i].data(), K::DS_TAP_W * 4, cudaMemcpyHostToDevice), "taps");
        K::dspark_seed(gw, c.lanes.p, c.seed_rows.p, n, c.taps.p, c.s, st);
        cu(cudaStreamSynchronize(st), "seed");
    }
    const std::vector<Vec> m = P::main_rows(w, tv);
    for (int b = 0; b < NB; ++b) {
        const std::vector<Vec> kv = P::ring_rows(w, b, m, tpos);
        for (size_t i = 0; i < kv.size(); ++i) ref[{tlane[i], tpos[i]}][(size_t) b] = kv[i];
    }
}
// one pass on the card: the slots `use` (their lanes and requests in that order)
void card_pass(const K::DsparkW& gw, Card& c, const std::vector<Lane>& lanes, const std::vector<int>& use, cudaStream_t st) {
    std::vector<K::DsReq> rq;
    for (int l : use) rq.push_back({l, lanes[(size_t) l].pos, lanes[(size_t) l].anchor});
    c.reqs.put(rq);
    K::dspark_draft(gw, c.lanes.p, c.reqs.p, (int) use.size(), c.drafts.p, c.conf.p, c.s, st);
    cu(cudaStreamSynchronize(st), "draft");
    unsigned err = 0;
    cu(cudaMemcpy(&err, c.s.err, 4, cudaMemcpyDeviceToHost), "err");
    check(err == 0, "draft: the hc barrier's error word is clear");
}
std::vector<P::Draft> ref_pass(const P::Weights& w, const RefRings& ref, const std::vector<Lane>& lanes, const std::vector<int>& use) {
    std::vector<P::Round> rs;
    for (int l : use) {
        P::Round r;
        r.pos = lanes[(size_t) l].pos;
        r.anchor = lanes[(size_t) l].anchor;
        for (int b = 0; b < NB; ++b)
            for (int p = std::max(0, r.pos - 127); p <= r.pos; ++p) r.ring[(size_t) b].push_back(ref.at({l, p})[(size_t) b].data());
        rs.push_back(std::move(r));
    }
    return P::draft(w, rs, true);
}
struct Tally {
    int lanes = 0, pick_swaps = 0, drafts = 0, drafts_same = 0;
    double conf_diff = 0;            // the largest confidence difference from the reference's (printed)
    std::vector<double> h, logits;   // each row's relative L2 from the reference's (printed: median and worst)
};
void print_spread(const char* what, std::vector<double> v) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    std::printf("  end to end: %s relative L2 from the q8 reference: median %.3g, worst %.3g (%zu rows)\n", what, v[v.size() / 2], v.back(), v.size());
}
// a whole pass on the card against the q8 reference end to end, printed, not barred: the model's own FP8 grids (the
// block's K/V, the attention output) turn the 1e-6 summation-order differences into flipped roundings of a 1/8 step,
// which move router margins, swap a pick now and then, and a swapped expert moves its lane's rows from there on: over
// three blocks the two drift apart chaotically. What holds them is the stages (each sublayer from the card's own
// state, tight bars), a lane's bits alone equal to its bits among six (so the stages' one lane stands for every lane
// count), and the drafts against the F32 reference's on real taps. Barred here: each lane's confidences, exactly its own
// h and previous token through conf_proj (1e-5 of the terms)
void compare(const Out& g, const std::vector<P::Draft>& ref, const std::vector<int>& anchors, const P::Weights& w, Bar& cb, Tally& tally) {
    for (size_t l = 0; l < ref.size(); ++l) {
        const P::Draft& d = ref[l];
        ++tally.lanes;
        for (int b = 0; b < NB; ++b)
            for (int i = 0; i < BLK; ++i)
                for (int k = 0; k < TK; ++k)
                    if (g.topi[((size_t) b * K::DS_ROWS + l * BLK + (size_t) i) * TK + (size_t) k] != d.picks[(size_t) b][(size_t) i][(size_t) k]) {
                        ++tally.pick_swaps;
                        break;
                    }
        bool chain = true;
        for (int i = 0; i < BLK; ++i) {
            const size_t t = l * BLK + (size_t) i;
            tally.h.push_back(rel_l2(g.h.data() + t * N, d.hidden[(size_t) i].data(), N));
            tally.logits.push_back(rel_l2(g.logits.data() + t * VOCAB, d.logits[(size_t) i].data(), VOCAB));
            const int prev = i ? g.drafts[t - 1] : anchors[l];   // the Markov token o_i: the card's own
            double c = 0, mag = 0;
            for (int e = 0; e < N; ++e) {
                c += (double) w.conf[(size_t) e] * g.h[t * N + (size_t) e];
                mag += std::fabs((double) w.conf[(size_t) e] * g.h[t * N + (size_t) e]);
            }
            const uint8_t* row = static_cast<const uint8_t*>(w.markov_w1.data) + (size_t) prev * RANK * 2;
            for (int r = 0; r < RANK; ++r) {
                uint16_t u;
                std::memcpy(&u, row + 2 * r, 2);
                c += (double) w.conf[(size_t) (N + r)] * bf16f(u);
                mag += std::fabs((double) w.conf[(size_t) (N + r)] * bf16f(u));
            }
            cb.see(std::fabs(g.conf[t] - c), 1e-5 * mag + 1e-6);
            tally.conf_diff = std::max(tally.conf_diff, (double) std::fabs(g.conf[t] - d.conf[(size_t) i]));
            if (chain) {
                ++tally.drafts;
                chain = g.drafts[t] == d.token[(size_t) i];
                tally.drafts_same += chain;
            }
        }
    }
}
bool same_lane(const Out& a, int la, const Out& b, int lb_) {
    const size_t A0 = (size_t) la * BLK, B0 = (size_t) lb_ * BLK;
    bool ok = std::memcmp(a.drafts.data() + A0, b.drafts.data() + B0, BLK * 4) == 0 && std::memcmp(a.conf.data() + A0, b.conf.data() + B0, BLK * 4) == 0 &&
              std::memcmp(a.h.data() + A0 * N, b.h.data() + B0 * N, (size_t) BLK * N * 4) == 0 &&
              std::memcmp(a.logits.data() + A0 * VOCAB, b.logits.data() + B0 * VOCAB, (size_t) BLK * VOCAB * 4) == 0;
    for (int blk = 0; blk < NB; ++blk)
        ok = ok && std::memcmp(a.topi.data() + ((size_t) blk * K::DS_ROWS + A0) * TK, b.topi.data() + ((size_t) blk * K::DS_ROWS + B0) * TK, BLK * TK * 4) == 0;
    return ok;
}
void print_drafts(const char* who, const Out& g, int L) {
    for (int l = 0; l < L; ++l) {
        std::printf("  %s lane %d:", who, l);
        for (int i = 0; i < BLK; ++i) std::printf(" %d (%.2f)", g.drafts[(size_t) (l * BLK + i)], g.conf[(size_t) (l * BLK + i)]);
        std::printf("\n");
    }
}

// a ring record decoded: E4M3 codes times their power-of-two scales (WP8's Window)
Vec decode(const A::Window& rec) {
    Vec v(512);
    for (int d = 0; d < 512; ++d) {
        const unsigned cd = rec.code[d];
        v[(size_t) d] = std::ldexp(std::copysign(R::e4m3(cd & 127), (cd & 128) ? -1.f : 1.f), rec.scale[d / 32]);
    }
    return v;
}
// the card's seeded ring rows against the reference's seeds (the seed path: fc, main_norm, wkv, kv_norm, rope, FP8;
// relative L2 a row 5e-2, both FP8 grids of values about 1e-3 apart), and the card's rows as the reference's rings from
// here on, so the comparisons after this one start from the same rings
RefRings card_rings(const Card& c, const RefRings& ref) {
    const std::vector<A::Window> rings = c.rings.get((size_t) K::DS_LANES * NB * K::DS_RING);
    Bar bar("seeded ring rows against the reference's seeds (relative L2 a row)");
    RefRings out;
    double sum = 0;
    for (const auto& [key, rows] : ref)
        for (int b = 0; b < NB; ++b) {
            Vec v = decode(rings[((size_t) key.first * NB + b) * K::DS_RING + (size_t) key.second % K::DS_RING]);
            const double e = rel_l2(v.data(), rows[(size_t) b].data(), 512);
            sum += e;
            bar.see(e, 5e-2);
            out[key][(size_t) b] = std::move(v);
        }
    bar.done();
    std::printf("  seeded ring rows: mean relative L2 %.3g\n", sum / std::max<size_t>(1, ref.size() * NB));
    return out;
}
// the card's R, mix and y for T rows
struct CardState {
    std::vector<float> R, mix, y;
};
CardState card_state(const Card& c, int T) {
    CardState s;
    s.R.resize((size_t) T * K::D);
    s.mix.resize((size_t) T * K::HC_MIX);
    s.y.resize((size_t) T * N);
    cu(cudaMemcpy(s.R.data(), c.s.R, s.R.size() * 4, cudaMemcpyDeviceToHost), "R");
    cu(cudaMemcpy(s.mix.data(), c.s.mix, s.mix.size() * 4, cudaMemcpyDeviceToHost), "mix");
    cu(cudaMemcpy(s.y.data(), c.s.y, s.y.size() * 4, cudaMemcpyDeviceToHost), "y");
    return s;
}
// the rows of R with the pending write folded in when fold (X'[k] = post[k] y + sum_j comb[j][k] X[j], hc_fold's order)
std::vector<Vec> rows_of(const CardState& s, int T, bool fold) {
    std::vector<Vec> X((size_t) T, Vec((size_t) K::D));
    for (int t = 0; t < T; ++t) {
        const float* R = s.R.data() + (size_t) t * K::D;
        const float* m = s.mix.data() + (size_t) t * K::HC_MIX;
        for (int e = 0; e < N; ++e) {
            for (int k = 0; k < 4; ++k) {
                float v = R[k * N + e];
                if (fold) {
                    v = m[K::MIX_POST + k] * s.y[(size_t) t * N + e];
                    for (int j = 0; j < 4; ++j) v += m[K::MIX_COMB + 4 * j + k] * R[j * N + e];
                }
                X[(size_t) t][(size_t) (k * N + e)] = v;
            }
        }
    }
    return X;
}
std::vector<std::array<float, 4>> pre_of(const CardState& s, int T) {
    std::vector<std::array<float, 4>> p((size_t) T);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < 4; ++k) p[(size_t) t][(size_t) k] = s.mix[(size_t) t * K::HC_MIX + K::MIX_PRE + k];
    return p;
}
void see_mix(Bar& bar, const CardState& s, const std::vector<R::HCMix>& m) {
    for (size_t t = 0; t < m.size(); ++t)
        for (int k = 0; k < 4; ++k) {
            bar.see(std::fabs(s.mix[t * K::HC_MIX + K::MIX_PRE + k] - m[t].pre[(size_t) k]), 1e-4);
            bar.see(std::fabs(s.mix[t * K::HC_MIX + K::MIX_POST + k] - m[t].post[(size_t) k]), 1e-4);
        }
    for (size_t t = 0; t < m.size(); ++t)
        for (int j = 0; j < 16; ++j) bar.see(std::fabs(s.mix[t * K::HC_MIX + K::MIX_COMB + j] - m[t].comb[(size_t) j]), 1e-4);
}
struct StageBars {
    Bar mix{"stages: each sublayer's 24 mixes from the card's own rows (absolute)"};
    Bar attn{"stages: attention output from the card's own block input (relative L2)"};
    Bar ffn{"stages: FFN output from the card's own rows (relative L2)"};
    Bar h{"stages: the head's h from the card's last state (relative L2)"};
    Bar logits{"stages: the head's biased logits from the card's last state (relative L2)"};
    int swaps = 0, ties = 0, rows = 0;
};
// one lane through the draft a sublayer at a time, each held to the reference started from the card's own state there:
// the attention from the card's block input (3e-2: the block's K/V and output FP8 grids flip a few values of 1e-6 apart
// inputs, a 1/8 step each; a wrong position, row set or lag is far past it), the FFN from the card's rows after the
// attention's write (5e-3: q8_1 rows, no FP8; picks exact but at a 1e-4 margin), every sublayer's mixes (1e-4, WP7's
// bar), the head from the card's last state (h 1e-4, logits 2e-3, drafts exact but at a top-2 gap below 0.05)
void stages(const K::DsparkW& gw, const P::Weights& w, Card& c, const std::vector<Lane>& lanes, const RefRings& gref, int lane, StageBars& sb,
            cudaStream_t st) {
    const int T = BLK;
    std::vector<P::Round> rounds(1);
    rounds[0].pos = lanes[(size_t) lane].pos;
    rounds[0].anchor = lanes[(size_t) lane].anchor;
    for (int b = 0; b < NB; ++b)
        for (int p = std::max(0, rounds[0].pos - 127); p <= rounds[0].pos; ++p) rounds[0].ring[(size_t) b].push_back(gref.at({lane, p})[(size_t) b].data());
    c.reqs.put(std::vector<K::DsReq>{{lane, rounds[0].pos, rounds[0].anchor}});
    K::dspark_rows(gw, c.lanes.p, c.reqs.p, 1, c.s, st);
    cu(cudaStreamSynchronize(st), "rows");
    const P::State e0 = P::embed(w, rounds);
    {   // the rows dspark_rows made: [anchor, noise x 4]'s embeddings in the four streams, pre one-hot, exactly the reference's
        const CardState in = card_state(c, T);
        bool same = true;
        for (int t = 0; t < T; ++t) {
            same = same && std::memcmp(in.R.data() + (size_t) t * K::D, e0.X[(size_t) t].data(), (size_t) K::D * 4) == 0;
            for (int k = 0; k < 4; ++k) same = same && in.mix[(size_t) t * K::HC_MIX + K::MIX_PRE + k] == e0.pre[(size_t) t][(size_t) k];
        }
        check(same, "stage: lane " + std::to_string(lane) + ": the embedded rows are the reference's, bit for bit");
        sb.rows += same;
    }
    for (int b = 0; b < NB; ++b) {
        // the attention from the card's block input: its R with the block before's FFN output folded in
        const CardState in = card_state(c, T);
        P::State si;
        si.pos = e0.pos;
        si.X = rows_of(in, T, b > 0);
        si.pre = pre_of(in, T);
        const P::AttnOut ca = P::attention(w, b, rounds, si);
        K::dspark_attention(gw, b, 1, c.s, st);
        cu(cudaStreamSynchronize(st), "attention");
        const CardState ma = card_state(c, T);
        see_mix(sb.mix, ma, ca.a);
        double worst = 0;
        for (int t = 0; t < T; ++t) {
            const double e = rel_l2(ma.y.data() + (size_t) t * N, ca.y[(size_t) t].data(), N);
            worst = std::max(worst, e);
            sb.attn.see(e, 3e-2);
        }
        // the FFN from the card's rows after the attention's write
        const std::vector<Vec> Xa = rows_of(ma, T, true);
        const P::FfnOut cf = P::ffn(w, b, Xa, pre_of(ma, T));
        K::dspark_ffn(gw, b, 1, c.s, st);
        cu(cudaStreamSynchronize(st), "ffn");
        const CardState mf = card_state(c, T);
        std::vector<int> topi((size_t) T * TK);
        cu(cudaMemcpy(topi.data(), c.s.topi + (size_t) b * K::DS_ROWS * TK, topi.size() * 4, cudaMemcpyDeviceToHost), "picks");
        see_mix(sb.mix, mf, cf.f);
        double wf = 0;
        for (int t = 0; t < T; ++t) {
            bool same = true;
            for (int k = 0; k < TK; ++k) same = same && topi[(size_t) (t * TK + k)] == cf.picks[(size_t) t][(size_t) k];
            if (!same) {
                ++sb.swaps;
                if (cf.gap[(size_t) t] < 1e-4f) ++sb.ties;
                check(cf.gap[(size_t) t] < 1e-4f, "stage: lane " + std::to_string(lane) + " block " + std::to_string(b) + " row " + std::to_string(t) +
                                                       ": picks not the reference's (margin " + std::to_string(cf.gap[(size_t) t]) + ")");
                continue;
            }
            const double e = rel_l2(mf.y.data() + (size_t) t * N, cf.y[(size_t) t].data(), N);
            wf = std::max(wf, e);
            sb.ffn.see(e, 5e-3);
        }
        std::printf("  stage: lane %d block %d: attention output within %.3g, FFN output within %.3g of the reference from the card's state\n",
                    lane, b, worst, wf);
    }
    // the head from the card's last state
    const CardState fin = card_state(c, T);
    P::State sf;
    sf.pos = e0.pos;
    sf.X = rows_of(fin, T, true);
    sf.pre = pre_of(fin, T);
    const std::vector<P::Draft> hd = P::head(w, rounds, sf, true);
    K::dspark_head(gw, 1, c.drafts.p, c.conf.p, c.s, st);
    cu(cudaStreamSynchronize(st), "head");
    const Out g = pass_out(c, 1);
    for (int i = 0; i < BLK; ++i) {
        sb.h.see(rel_l2(g.h.data() + (size_t) i * N, hd[0].hidden[(size_t) i].data(), N), 1e-4);
        sb.logits.see(rel_l2(g.logits.data() + (size_t) i * VOCAB, hd[0].logits[(size_t) i].data(), VOCAB), 2e-3);
    }
    for (int i = 0; i < BLK; ++i) {
        if (g.drafts[(size_t) i] == hd[0].token[(size_t) i]) continue;
        check(hd[0].gap[(size_t) i] < 0.05f, "stage: lane " + std::to_string(lane) + " draft " + std::to_string(i + 1) + ": " +
                                                 std::to_string(g.drafts[(size_t) i]) + ", the reference's " + std::to_string(hd[0].token[(size_t) i]) +
                                                 " (gap " + std::to_string(hd[0].gap[(size_t) i]) + ")");
        break;
    }
}

// ds41 WP11b: the engine adapter versus the direct WP11a forward on identical taps.
void block_adapter(const K::DsparkW& gw,Card& c,const std::vector<Lane>& lanes,
                   const std::function<const float*(int,int)>& tap,cudaStream_t st){
    K::DsBlockSource source(gw,0,int(lanes.size()),st);
    for(size_t l=0;l<lanes.size();++l){
        for(int p=std::max(0,lanes[l].pos-127);p<=lanes[l].pos;){
            int T=std::min(K::DS_SEED_ROWS,lanes[l].pos-p+1);
            std::vector<K::DsSeedRow> sr;std::vector<float> tv;
            for(int t=0;t<T;++t){sr.push_back({int(l),p+t});const float* x=tap(int(l),p+t);tv.insert(tv.end(),x,x+K::DS_TAP_W);}
            cu(cudaMemcpyAsync(source.seed_rows,sr.data(),sr.size()*sizeof(sr[0]),cudaMemcpyHostToDevice,st),"adapter rows");
            cu(cudaMemcpyAsync(source.taps,tv.data(),tv.size()*4,cudaMemcpyHostToDevice,st),"adapter taps");
            source.seed(T);cu(cudaStreamSynchronize(st),"adapter seed");p+=T;
        }
    }
    for(int L=1;L<=int(lanes.size());++L){
        std::vector<fnx::BlockRequest> rq;std::vector<int> use;
        for(int l=L-1;l>=0;--l){rq.push_back({l,lanes[l].pos,lanes[l].anchor});use.push_back(l);}
        for(int replay=0;replay<2;++replay){
            if(replay)std::reverse(rq.begin(),rq.end());
            auto shifted=lanes;use.clear();
            for(auto& request:rq){
                if(replay)request.anchor=(request.anchor+17)%VOCAB;
                shifted[request.lane].anchor=request.anchor;use.push_back(request.lane);
            }
            card_pass(gw,c,shifted,use,st);const auto direct=pass_out(c,L);
            auto out=source.draft(rq);
            for(int l=0;l<L;++l)for(int j=0;j<BLK;++j){
                const auto& row=out[l][j];int r=l*BLK+j;
                check(row.token==direct.drafts[r],"block adapter token");
                check(row.acceptance==fnx::block_acceptance(direct.conf[r]),"block adapter confidence");
                check(row.candidates.size()==fnx::TOPK_N&&row.candidates[0].second==row.token,"block adapter candidates");
            }
        }
    }
    std::printf("  block adapter: seeded taps, counts 1..%zu, reversed lanes and two graph replays PASS\n",lanes.size());
}

void part2(const K::DsparkW& gw, const P::Weights& w, Card& c, cudaStream_t st) {
    std::printf("part 2: the real weights, random taps, against the reference on the card's weights and q8_1 rows\n");
    const std::vector<Lane> lanes = {{3, 0}, {126, 0}, {127, 0}, {128, 0}, {700, 0}, {2000, 0}};
    std::vector<Lane> L6 = lanes;
    Rng rng(21);
    for (Lane& l : L6) l.anchor = rng.below(VOCAB);
    std::map<std::pair<int, int>, Vec> taps;
    auto tap = [&](int l, int p) -> const float* {
        Vec& v = taps[{l, p}];
        if (v.empty()) {
            Rng r(1000003ull * (uint64_t) l + (uint64_t) p);
            v.resize(K::DS_TAP_W);
            for (float& x : v) x = r.normal(1.0f);
        }
        return v.data();
    };
    RefRings ref;
    auto t0 = std::chrono::steady_clock::now();
    seed(gw, w, c, L6, tap, ref, st);
    std::printf("  seeded %zu rows on the card and in the reference (%.1f s)\n", ref.size(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const RefRings gref = card_rings(c, ref);
    StageBars sb;
    for (int lane : {4, 1, 0}) stages(gw, w, c, L6, gref, lane, sb, st);
    sb.mix.done();
    sb.attn.done();
    sb.ffn.done();
    sb.h.done();
    sb.logits.done();
    std::printf("  stages: %d lanes' embedded rows the reference's bit for bit; %d rows' picks swapped (%d at a margin below 1e-4)\n", sb.rows,
                sb.swaps, sb.ties);
    Bar cb("confidences from the card's own h and tokens");
    Tally tally;
    const std::vector<std::vector<int>> cases = {{5}, {0, 3}, {1, 2, 4}, {0, 1, 2, 3, 4, 5}};
    Out six;
    for (const auto& use : cases) {
        card_pass(gw, c, L6, use, st);
        const Out g = pass_out(c, (int) use.size());
        t0 = std::chrono::steady_clock::now();
        const std::vector<P::Draft> r = ref_pass(w, gref, L6, use);
        std::printf("  %zu lane(s): the reference took %.1f s\n", use.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::vector<int> anchors;
        for (int l : use) anchors.push_back(L6[(size_t) l].anchor);
        compare(g, r, anchors, w, cb, tally);
        if (use.size() == 6) {
            six = g;
            print_drafts("card", g, 6);
        }
    }
    block_adapter(gw,c,L6,tap,st);
    cb.done();
    print_spread("h", tally.h);
    print_spread("biased logits", tally.logits);
    std::printf("  end to end, %d lanes: %d rows' picks differ from the reference's; drafts the same along their chains %d of %d; confidences "
                "within %.3g of the reference's\n", tally.lanes, tally.pick_swaps, tally.drafts_same, tally.drafts, tally.conf_diff);
    // a lane alone gives the bits it gives among six
    for (int l = 0; l < 6; ++l) {
        card_pass(gw, c, L6, {l}, st);
        check(same_lane(pass_out(c, 1), 0, six, l), "lane " + std::to_string(l) + " alone: the bits it gives among six");
    }
    std::printf("  ok   a lane alone: the same bits as in a pass of six (6 lanes)\n");
    // a graph's replays give the direct pass's bits; each lane count's pass time from its graph
    for (int L : {1, 2, 3, 6}) {
        std::vector<int> use;
        for (int l = 0; l < L; ++l) use.push_back(l);
        std::vector<K::DsReq> rq;
        for (int l : use) rq.push_back({l, L6[(size_t) l].pos, L6[(size_t) l].anchor});
        c.reqs.put(rq);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        K::dspark_draft(gw, c.lanes.p, c.reqs.p, L, c.drafts.p, c.conf.p, c.s, st);
        cu(cudaStreamEndCapture(st, &graph), "capture end");
        cu(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        cu(cudaGraphLaunch(exec, st), "replay");
        cu(cudaStreamSynchronize(st), "replay");
        if (L == 6) {
            const Out a = pass_out(c, 6);
            cu(cudaGraphLaunch(exec, st), "replay");
            cu(cudaStreamSynchronize(st), "replay");
            const Out b = pass_out(c, 6);
            bool ok = true;
            for (int l = 0; l < 6; ++l) ok = ok && same_lane(a, l, six, l) && same_lane(b, l, six, l);
            check(ok, "a graph's replays: the direct pass's bits");
            std::printf("  %-4s a CUDA graph of the 6-lane pass: two replays, the direct pass's bits\n", ok ? "ok" : "FAIL");
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventRecord(e0, st);
        for (int k = 0; k < 10; ++k) cudaGraphLaunch(exec, st);
        cudaEventRecord(e1, st);
        cu(cudaEventSynchronize(e1), "timing");
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("  a draft pass of %d lane(s) (%d rows): %.2f ms (graph replay, weights whole on one card)\n", L, L * BLK, ms / 10);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
}

// part 3: the dump of bin/ds41_ref --draft --dump-draft: six rounds' real taps and the F32 reference's drafts
void part3(const std::string& path, const K::DsparkW& gw, const P::Weights& w, Card& c, cudaStream_t st) {
    std::printf("part 3: real taps from the reference's trunk run (%s)\n", path.c_str());
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[4];
    f.read(magic, 4);
    if (std::string(magic, 4) != "DSPK") throw std::runtime_error(path + ": not a DSpark dump");
    int32_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    if (n < 1 || n > K::DS_LANES) throw std::runtime_error(path + ": rounds");
    std::vector<Lane> lanes((size_t) n);
    std::vector<std::array<int, BLK>> od((size_t) n);
    std::vector<std::array<float, BLK>> oc((size_t) n), og((size_t) n);
    for (int r = 0; r < n; ++r) {
        f.read(reinterpret_cast<char*>(&lanes[(size_t) r].pos), 4);
        f.read(reinterpret_cast<char*>(&lanes[(size_t) r].anchor), 4);
        f.read(reinterpret_cast<char*>(od[(size_t) r].data()), BLK * 4);
        f.read(reinterpret_cast<char*>(oc[(size_t) r].data()), BLK * 4);
        f.read(reinterpret_cast<char*>(og[(size_t) r].data()), BLK * 4);
    }
    int32_t lo = 0, np = 0;
    f.read(reinterpret_cast<char*>(&lo), 4);
    f.read(reinterpret_cast<char*>(&np), 4);
    std::vector<float> taps((size_t) np * K::DS_TAP_W);
    f.read(reinterpret_cast<char*>(taps.data()), (std::streamsize) (taps.size() * 4));
    if (!f) throw std::runtime_error(path + ": truncated");
    auto tap = [&](int, int p) -> const float* {
        if (p < lo || p >= lo + np) throw std::runtime_error("dump: no taps for position " + std::to_string(p));
        return taps.data() + (size_t) (p - lo) * K::DS_TAP_W;
    };
    RefRings ref0;
    seed(gw, w, c, lanes, tap, ref0, st);
    block_adapter(gw,c,lanes,tap,st);
    const RefRings ref = card_rings(c, ref0);
    std::vector<int> use;
    for (int l = 0; l < n; ++l) use.push_back(l);
    card_pass(gw, c, lanes, use, st);
    const Out g = pass_out(c, n);
    const std::vector<P::Draft> r = ref_pass(w, ref, lanes, use);
    Bar cb("real taps: confidences from the card's own h and tokens");
    Tally tally;
    std::vector<int> anchors;
    for (const Lane& l : lanes) anchors.push_back(l.anchor);
    compare(g, r, anchors, w, cb, tally);
    cb.done();
    print_spread("h", tally.h);
    print_spread("biased logits", tally.logits);
    std::printf("  confidences within %.3g of the reference's\n", tally.conf_diff);
    std::printf("  end to end: %d rows' picks differ from the q8 reference's; drafts the same along their chains %d of %d\n", tally.pick_swaps,
                tally.drafts_same, tally.drafts);
    // against the acceptance run's F32 drafts (BF16 weights, f32 rows): the same where its top-2 gap is wide (2.0: the
    // card's requantized weights and q8_1 rows move the logits by a few tenths)
    int same = 0, total = 0, wide = 0, prefix = 0;
    for (int l = 0; l < n; ++l) {
        bool chain = true;
        for (int i = 0; i < BLK; ++i) {
            const bool eq = g.drafts[(size_t) (l * BLK + i)] == od[(size_t) l][(size_t) i];
            ++total;
            same += eq;
            if (chain && eq) ++prefix;
            if (chain && og[(size_t) l][(size_t) i] > 2.0f) {
                ++wide;
                check(eq, "real taps: round " + std::to_string(l) + " draft " + std::to_string(i + 1) + " is not the F32 reference's (gap " +
                              std::to_string(og[(size_t) l][(size_t) i]) + ")");
            }
            chain = chain && eq;
        }
        std::printf("  round at %d (anchor %d): card", lanes[(size_t) l].pos, lanes[(size_t) l].anchor);
        for (int i = 0; i < BLK; ++i) std::printf(" %d", g.drafts[(size_t) (l * BLK + i)]);
        std::printf(" | F32 reference");
        for (int i = 0; i < BLK; ++i) std::printf(" %d", od[(size_t) l][(size_t) i]);
        std::printf("\n");
    }
    std::printf("  the card's drafts against the F32 reference's: %d of %d the same, common prefixes %d of %d (%d wide-gap drafts checked)\n", same,
                total, prefix, total, wide);
}

// A CUDA call that never comes back would keep the cards from everybody: the process ends by itself then.
void ends_within(unsigned seconds) {
    std::signal(SIGALRM, [](int) {
        static const char line[] = "FAIL: ds41_dspark_test has not ended in time, a CUDA call may be stuck\n";
        const auto told = write(STDOUT_FILENO, line, sizeof line - 1);
        (void) told;
        _exit(1);
    });
    alarm(seconds);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // (a failed check's line is out before CUDA may crash)
    const bool placement = argc == 4 && std::string(argv[1]) == "--placement";
    ends_within(placement ? 120 : 3600);        // (the placement takes 4 s)
    try {
        if (placement) {
            test_placement(std::stoi(argv[2]), std::stoi(argv[3]));
            std::printf("ds41_dspark_test placement: %d checks, %d failed\n", checks, fails);
            return fails != 0;
        }
        std::string models = std::getenv("DS41_MODELS") ? std::getenv("DS41_MODELS") : "/mnt/qwen-test/maya-models-2026-12-15", dump;
        bool no_model = false, with_models = false;
        std::string inputs, replay, words_to;
        std::vector<std::string> wanted;
        std::vector<int> cards;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--models" && i + 1 < argc) models = argv[++i], with_models = true;
            else if (a == "--inputs" && i + 1 < argc) inputs = argv[++i];
            else if (a == "--replay" && i + 1 < argc) replay = argv[++i];
            else if (a == "--words" && i + 1 < argc) words_to = argv[++i];
            else if (a == "--ways" && i + 1 < argc) {
                std::stringstream in(argv[++i]);
                for (std::string x; std::getline(in, x, ',');) {
                    if (std::none_of(ways().begin(), ways().end(), [&](const Way& w) { return x == w.name; })) throw std::runtime_error("--ways: there is no " + x);
                    wanted.push_back(x);
                }
            }
            else if (a == "--cards" && i + 1 < argc) {
                std::stringstream in(argv[++i]);
                for (std::string x; std::getline(in, x, ',');) cards.push_back(std::stoi(x));
            }
            else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
            else if (a == "--no-model") no_model = true;
            else throw std::runtime_error("usage: ds41_dspark_test [--models DIR] [--dump FILE] [--no-model] | --placement OWNER HEAD | --cards D,D[,D,D] [--models DIR] [--inputs FILE] | --cards D,D,D,D --models DIR --replay FILE|- [--ways NAME,..] [--words FILE]");
        }
        if (!cards.empty()) {
            if (cards.size() != 2 && cards.size() != 4) throw std::runtime_error("--cards: two or four");
            ends_within(replay.empty() ? 400 : 1200);   // (a lab bounds its replay itself)
            if (!inputs.empty() && !with_models) throw std::runtime_error("--inputs needs --models: the words drafted then are the real head's");
            if (!replay.empty()) {
                if (cards.size() != 4 || !with_models) throw std::runtime_error("--replay needs --cards with four and --models");
                const fnx::Gguf main(fnx::split_shards_present(models + "/DeepSeek-1214-UD-Q4_K_XL/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf"));
                const fnx::Gguf ds(std::vector<std::string>{models + "/DeepSeek-1214-DSpark/dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"});
                cu(cudaSetDevice(cards[0]), "device");
                const K::DsparkDev dev(ds, main, false, true);
                test_replay(cards, dev.w, real_tables(ds, main), ds, main, replay, wanted, words_to);
                std::printf("ds41_dspark_test replay: %d checks, %d failed\n", checks, fails);
                return fails != 0;
            }
            if (inputs.empty()) std::printf("a made-up head over %zu cards\n", cards.size()), test_cards(cards, made_up_tables(), "", true);
            if (with_models) {
                const fnx::Gguf main(fnx::split_shards_present(models + "/DeepSeek-1214-UD-Q4_K_XL/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf"));
                const fnx::Gguf ds(std::vector<std::string>{models + "/DeepSeek-1214-DSpark/dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"});
                std::printf("the model's own head over %zu cards\n", cards.size()), test_cards(cards, real_tables(ds, main), inputs, false);
            }
            std::printf("ds41_dspark_test cards: %d checks, %d failed\n", checks, fails);
            return fails != 0;
        }
        cudaDeviceProp prop{};
        cu(cudaGetDeviceProperties(&prop, 0), "device");
        std::printf("ds41_dspark_test: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
        cu(cudaSetDevice(0), "device");
        cudaStream_t st;
        // a blocking stream: the legacy default stream's memsets and copies (Dev's) stay ordered with the kernels
        cu(cudaStreamCreate(&st), "stream");
        A::init();
        const auto t0 = std::chrono::steady_clock::now();
        test_dense(st);
        test_router(st);
        test_attention(st);
        test_chain(st);
        if (!no_model) {
            const std::string shard1 = models + "/DeepSeek-1214-UD-Q4_K_XL/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf";
            const std::string dsp = models + "/DeepSeek-1214-DSpark/dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf";
            const fnx::Gguf main(fnx::split_shards_present(shard1));
            const fnx::Gguf ds(std::vector<std::string>{dsp});
            auto tl = std::chrono::steady_clock::now();
            const K::DsparkDev dev(ds, main, true);
            std::printf("loaded DSpark and the trunk's head and embedding: %.2f GB on the card (%.1f s)\n", dev.bytes / 1e9,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count());
            const P::Weights w = ref_weights(ds, main, dev, true);
            Card c;
            std::printf("scratch: %.1f MB\n", K::dspark_scratch_bytes() / 1e6);
            part2(dev.w, w, c, st);
            if (!dump.empty()) part3(dump, dev.w, w, c, st);
        }
        std::printf("ds41_dspark_test: %d checks, %d failed (%.0f s)\n", checks, fails,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (fails) return 1;
        std::printf("ds41_dspark_test: ok\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_dspark_test: %s\n", e.what());
        return 1;
    }
}
