// pipe2_gpu_test: the hand-off between two processes' stages on real cards, without a model (ds41 WP5b; src/pipe.hpp
// FNX_LAYERS, src/pipe_chan.hpp, src/pipe.cuh). The first process (card 0) and the second (card 1, forked before either
// touches CUDA) share a file registered with CUDA in each, as the two engines do:
//   1. windows: the first's card writes a window's rows (small integers, so their sums are exact), sends them into the
//      link slot of the window's number (read from device memory, as a captured window's graph does), and posts the
//      window; the second's card waits for the flag, takes the rows, sums each, and the sums come back as a result. Two
//      windows in flight, link slots reused as the second has read them; the round trip's time;
//   2. prompt chunks: numbers by value, the second waiting on the host for every sender's flag first (the engine's
//      prompt path), 64-row chunks;
//   3. the second stopping on an error: the first's wait throws with its reason.
// Exit 0 when all pass. Run on pair3: remote.sh --kind gpu ... bin/pipe2_gpu_test
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../src/pipe.cuh"
#include "../src/pipe_chan.hpp"

using namespace fnx;

namespace {

constexpr int DT = 1024;          // a row's floats (4 KiB)
constexpr int WT = 16;            // a window's rows at most
constexpr int PF_ROWS = 64;       // a prompt chunk's rows
constexpr int NWIN = 400, NCHUNK = 40;

void ckx(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

PipeLayout layout() {
    PipeLayout L;
    L.d = DT, L.maxt = WT, L.nl = 1, L.row_bytes = DT * 4;
    L.win_slots = PIPE_SLOTS, L.win_senders = 1, L.pf_slots = 4, L.pf_rows = PF_ROWS;
    L.cmd_bytes = 1 << 20, L.res_bytes = 1 << 20;
    return L;
}

// row t of window k: (k 131 + t 17 + e) mod 1000 (integers: every sum exact in fp32)
__global__ void k_fill(float* R, int k, int T, const int* seq = nullptr) {
    if (seq) k = *seq;
    const int t = blockIdx.y;
    if (t >= T) return;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < DT; e += gridDim.x * blockDim.x) R[(size_t) t * DT + e] = (float) ((k * 131 + t * 17 + e) % 1000);
}
__global__ void k_sums(const float* R, float* out, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sh[256];
    float s = 0.f;
    for (int e = threadIdx.x; e < DT; e += 256) s += R[(size_t) t * DT + e];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (threadIdx.x < w) sh[threadIdx.x] += sh[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[t] = sh[0];
}
float want_sum(int k, int t) {
    double s = 0;
    for (int e = 0; e < DT; ++e) s += (double) ((k * 131 + t * 17 + e) % 1000);
    return (float) s;
}

struct Side {
    PipeLink win, pf;
    void take(PipeChan& ch) {
        ckx(cudaHostRegister(ch.base(), ch.bytes(), cudaHostRegisterPortable | cudaHostRegisterMapped), "register the shared file");
        void* dp = nullptr;
        ckx(cudaHostGetDevicePointer(&dp, ch.base(), 0), "mapped pointer");
        if (dp != (void*) ch.base()) throw std::runtime_error("the shared file has another address on the card (no UVA)");
        const PipeHdr* h = ch.hdr();
        win.rows = ch.base() + h->win_rows_off, win.flags = (unsigned*) (ch.base() + h->win_flags_off);
        win.slots = h->lay.win_slots, win.rows_max = h->lay.maxt, win.row_bytes = h->lay.row_bytes, win.senders = h->lay.win_senders;
        pf.rows = ch.base() + h->pf_rows_off, pf.flags = (unsigned*) (ch.base() + h->pf_flags_off);
        pf.slots = h->lay.pf_slots, pf.rows_max = h->lay.pf_rows, pf.row_bytes = h->lay.row_bytes, pf.senders = h->lay.win_senders;
    }
};
PipeRow rows_of(float* R) {
    PipeRow r;
    r.add(R, DT * 4, (long long) DT * 4);
    return r;
}

// the second process (card 1): windows (by number, device memory), chunks (by value, after a host wait), the error
int second(const std::string& path) {
    PipeChan ch;
    try {
        ch.attach(path, 42, 60);
        ckx(cudaSetDevice(1), "set");
        Side sd;
        sd.take(ch);
        cudaStream_t st;
        ckx(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
        float *R = nullptr, *sums = nullptr;
        int* seq = nullptr;
        unsigned* err = nullptr;
        ckx(cudaMalloc(&R, (size_t) PF_ROWS * DT * 4), "rows");
        ckx(cudaMalloc(&sums, PF_ROWS * 4), "sums");
        ckx(cudaMalloc(&seq, 4), "seq");
        ckx(cudaMalloc(&err, 4), "err");
        ckx(cudaMemset(err, 0, 4), "err");
        std::vector<float> hs(PF_ROWS);
        unsigned herr = 0;
        for (;;) {
            uint32_t kind = 0;
            uint64_t num = 0;
            PipeMsg m;
            ch.next_cmd(kind, num, m);
            if (kind == PK_STOP) return 0;
            if (kind == 900) {
                ch.fail("the second process's test error");
                return 1;
            }
            const int k = m.get(), T = m.get();
            if (kind == PK_WINDOW) {
                ckx(cudaMemcpyAsync(seq, &k, 4, cudaMemcpyHostToDevice, st), "seq");
                pipe_recv(sd.win, PIPE_BY_NUMBER, rows_of(R), T, seq, 0, err, st);
            } else {   // a prompt chunk: every sender's flag first, on the host
                const unsigned* fl = sd.pf.flags + (size_t) ((unsigned) k % (unsigned) sd.pf.slots) * sd.pf.senders * PIPE_FLAG_WORDS;
                ch.wait([&] { return __atomic_load_n(fl, __ATOMIC_ACQUIRE) == (unsigned) k; }, "a prompt chunk's rows", 60);
                pipe_recv(sd.pf, PIPE_BY_NUMBER, rows_of(R), T, nullptr, (unsigned) k, err, st);
            }
            k_sums<<<T, 256, 0, st>>>(R, sums, T);
            ckx(cudaGetLastError(), "sums");
            ckx(cudaMemcpyAsync(hs.data(), sums, (size_t) T * 4, cudaMemcpyDeviceToHost, st), "sums back");
            ckx(cudaMemcpyAsync(&herr, err, 4, cudaMemcpyDeviceToHost, st), "err back");
            ckx(cudaStreamSynchronize(st), "sync");
            if (herr) throw std::runtime_error("the rows did not come (error word " + std::to_string(herr) + ")");
            pipe_st(kind == PK_WINDOW ? &ch.hdr()->win_read : &ch.hdr()->pf_read, (uint64_t) k);
            PipeMsg o;
            o.put_floats(std::vector<float>(hs.begin(), hs.begin() + T));
            ch.reply(PK_FLOATS, num, o);
            pipe_st(&ch.hdr()->done, num);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "second: %s\n", e.what());
        if (ch.hdr()) ch.fail(e.what());
        return 2;
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    alarm(600);   // the step limit
    const std::string path = "/dev/shm/pipe2_gpu_test." + std::to_string(getpid());
    PipeChan ch;
    ch.create(path, layout(), 42);   // before CUDA: the second is forked from here
    const pid_t kid = fork();
    if (kid == 0) _exit(second(path));
    int fails = 0;
    try {
        ckx(cudaSetDevice(0), "set");
        Side sd;
        sd.take(ch);
        cudaStream_t st;
        ckx(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
        float* R[2];
        int* seq[2];
        unsigned* cnt = nullptr;
        for (int i = 0; i < 2; ++i) {
            ckx(cudaMalloc(&R[i], (size_t) PF_ROWS * DT * 4), "rows");
            ckx(cudaMalloc(&seq[i], 4), "seq");
        }
        ckx(cudaMalloc(&cnt, 4), "count");
        ckx(cudaMemset(cnt, 0, 4), "count");
        PipeHdr* h = ch.hdr();
        auto check_sums = [&](const PipeMsg& r, int k, int T, const char* what) {
            PipeMsg m = r;
            const std::vector<float> s = m.get_floats();
            bool ok = (int) s.size() == T;
            for (int t = 0; ok && t < T; ++t) ok = s[(size_t) t] == want_sum(k, t);
            if (!ok) {
                std::printf("FAIL: %s %d's sums\n", what, k);
                ++fails;
            }
        };
        // ---- 1: windows, two in flight, a captured graph per output slot and row count.
        // The graph reads the changing number from its slot's device table, as Engine does.
        cudaGraphExec_t graphs[2][WT + 1]{};
        std::vector<double> rt;
        uint64_t prev_cmd = 0;
        int prev_k = 0, prev_T = 0;
        std::chrono::steady_clock::time_point prev_t;
        const auto w0 = std::chrono::steady_clock::now();
        for (int k = 1; k <= NWIN; ++k) {
            const int T = 1 + ((k - 1) / 2) % WT;
            // the link slot of window k once the second has read window k - slots
            if (k > sd.win.slots) ch.wait([&] { return pipe_ld(&h->win_read) >= (uint64_t) (k - sd.win.slots); }, "a free window slot", 60);
            float* r = R[k & 1];
            ckx(cudaMemcpyAsync(seq[k & 1], &k, 4, cudaMemcpyHostToDevice, st), "seq");
            cudaGraphExec_t& exec = graphs[k & 1][T];
            if (!exec) {
                ckx(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin window capture");
                k_fill<<<dim3(4, T), 256, 0, st>>>(r, 0, T, seq[k & 1]);
                pipe_send(sd.win, PIPE_BY_NUMBER, rows_of(r), 0, T, seq[k & 1], 0, cnt, st);
                cudaGraph_t graph;
                ckx(cudaStreamEndCapture(st, &graph), "end window capture");
                ckx(cudaGraphInstantiate(&exec, graph, 0), "instantiate window");
                ckx(cudaGraphDestroy(graph), "destroy window graph");
            }
            ckx(cudaGraphLaunch(exec, st), "launch window graph");
            PipeMsg m;
            m.put(k), m.put(T);
            const auto t = std::chrono::steady_clock::now();
            const uint64_t c = ch.post(PK_WINDOW, m);
            if (prev_cmd) {   // the window before's result while this one runs
                uint32_t kind = 0;
                uint64_t n = 0;
                PipeMsg res;
                ch.take_result(kind, n, res, 60);
                if (n != prev_cmd || kind != PK_FLOATS) throw std::runtime_error("a result out of order");
                rt.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - prev_t).count());
                check_sums(res, prev_k, prev_T, "window");
            }
            prev_cmd = c, prev_k = k, prev_T = T, prev_t = t;
        }
        {
            uint32_t kind = 0;
            uint64_t n = 0;
            PipeMsg res;
            ch.take_result(kind, n, res, 60);
            check_sums(res, prev_k, prev_T, "window");
        }
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        std::sort(rt.begin(), rt.end());
        std::printf("windows: %d of 1-%d rows of %d KiB, two in flight with captured slot graphs, through %d link slots: every row's sum as written; %.1f ms in all, "
                    "result after post median %.0f us (p90 %.0f)\n",
                    NWIN, WT, DT * 4 / 1024, sd.win.slots, wall, rt[rt.size() / 2], rt[rt.size() * 9 / 10]);
        ckx(cudaStreamSynchronize(st), "windows done");
        for (auto& slot : graphs)
            for (cudaGraphExec_t exec : slot)
                if (exec) ckx(cudaGraphExecDestroy(exec), "destroy window executable");
        // ---- 2: prompt chunks, numbers by value
        for (int k = 1; k <= NCHUNK; ++k) {
            const int T = k % 3 ? PF_ROWS : 1 + k % PF_ROWS;
            if (k > sd.pf.slots) ch.wait([&] { return pipe_ld(&h->pf_read) >= (uint64_t) (k - sd.pf.slots); }, "a free prompt slot", 60);
            k_fill<<<dim3(4, T), 256, 0, st>>>(R[0], 5000 + k, T);
            pipe_send(sd.pf, PIPE_BY_NUMBER, rows_of(R[0]), 0, T, nullptr, (unsigned) k, cnt, st);
            ckx(cudaStreamSynchronize(st), "chunk");
            PipeMsg m;
            m.put(k), m.put(T);
            const uint64_t c = ch.post(PK_PREFILL, m);
            uint32_t kind = 0;
            uint64_t n = 0;
            PipeMsg res;
            ch.take_result(kind, n, res, 60);
            if (n != c) throw std::runtime_error("a chunk's result out of order");
            // the chunk's rows were written for 5000 + k
            PipeMsg mm = res;
            const std::vector<float> s = mm.get_floats();
            bool ok = (int) s.size() == T;
            for (int t = 0; ok && t < T; ++t) ok = s[(size_t) t] == want_sum(5000 + k, t);
            if (!ok) {
                std::printf("FAIL: chunk %d's sums\n", k);
                ++fails;
            }
        }
        std::printf("prompt chunks: %d of up to %d rows by number, the second waiting on the host for the flags: every row's sum as written\n", NCHUNK,
                    PF_ROWS);
        // ---- 3: the second stops on an error
        ch.post(900, PipeMsg{});
        bool threw = false;
        try {
            PipeMsg m;
            m.put(1), m.put(1);
            ch.post(PK_WINDOW, m);
            uint32_t kind = 0;
            uint64_t n = 0;
            PipeMsg res;
            ch.take_result(kind, n, res, 60);
        } catch (const std::exception& e) {
            threw = std::strstr(e.what(), "the second process's test error") != nullptr;
            if (!threw) std::printf("  (it said: %s)\n", e.what());
        }
        if (!threw) ++fails;
        std::printf("the second's error reaches the first's wait: %s\n", threw ? "ok" : "FAIL");
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        ++fails;
        kill(kid, SIGKILL);
    }
    int stc = 0;
    waitpid(kid, &stc, 0);
    unlink(path.c_str());
    std::printf(fails ? "pipe2_gpu_test: %d failure(s)\n" : "pipe2_gpu_test: ok\n", fails);
    return fails ? 1 : 0;
}
