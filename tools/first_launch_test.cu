// first_launch_test: what a kernel's first launch waits for, and what load_modules() (src/modules.hpp) changes about it, in a
// program with every module of the engine. On one card, and with a second for the part about other cards. No model.
//
// A card has an open wait when one of its streams waits for a word nobody has written yet (cuStreamWaitValue32, as the prompt
// path's ring and attention exchange wait for the other cards). Launches are made then, each from a thread of its own, and
// looked at for a second; the word is written after that, and every call must return.
//   reported   how the driver does it: a launch of a kernel that has run here; the first launch of another kernel of the same
//              module; the first launch from a module not on the card yet; and, while that one is held, the same launches on
//              another card, from another thread
//   required   after load_modules() every function of every module of this program is on the card (cuFuncIsLoaded), and no first
//              launch from any of them behind an open wait takes 100 ms
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../src/modules.hpp"

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void cu(CUresult r, const char* what) {
    if (r != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + ": error " + std::to_string((int) r));
}
double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

__global__ void k_known() {}
__global__ void k_other() {}

std::atomic<int> failed{0};   // the first launch that was refused, by its error

// a launch on a thread of its own: over after `ms`, or not
struct Launch {
    std::atomic<bool> over{false};
    double ms = 0;
    std::thread t;
    Launch(const void* kernel, int card, cudaStream_t st) {
        t = std::thread([this, kernel, card, st] {
            cudaSetDevice(card);
            const auto t0 = std::chrono::steady_clock::now();
            const cudaError_t e = cudaLaunchKernel(kernel, dim3(1), dim3(1), nullptr, 0, st);
            ms = since(t0);
            int none = 0;
            if (e != cudaSuccess) failed.compare_exchange_strong(none, (int) e);
            over = true;
        });
    }
    bool within(double limit_ms) {
        for (const auto t0 = std::chrono::steady_clock::now(); !over && since(t0) < limit_ms;) std::this_thread::sleep_for(std::chrono::microseconds(100));
        return over;
    }
    std::string said() const { return over ? "returned after " + std::to_string(ms).substr(0, 6) + " ms" : "HELD (not back after a second)"; }
    ~Launch() { t.join(); }
};

struct Card {
    int dev = 0;
    cudaStream_t waits = nullptr, runs = nullptr;
    unsigned *word = nullptr, asked = 0;   // in page-locked host memory: written from here
    explicit Card(int d) : dev(d) {
        ck(cudaSetDevice(d), "set");
        ck(cudaStreamCreateWithFlags(&waits, cudaStreamNonBlocking), "stream");
        ck(cudaStreamCreateWithFlags(&runs, cudaStreamNonBlocking), "stream");
        ck(cudaMallocHost(&word, 4), "word");
        *word = 0;
        k_known<<<1, 1, 0, runs>>>();
        ck(cudaDeviceSynchronize(), "sync");
    }
    void open_wait() {
        ck(cudaSetDevice(dev), "set");
        cu(cuStreamWaitValue32((CUstream) waits, (CUdeviceptr) word, ++asked, CU_STREAM_WAIT_VALUE_GEQ), "wait");
    }
    void written() { __atomic_store_n(word, asked, __ATOMIC_RELEASE); }
};

}  // namespace

FNX_CODE_MODULE

// without a card: every kernel that this program's modules name to the runtime, and what an engine's start would say of them
static int names() {
    std::set<const void*> modules;
    for (const fnx::ProgramKernel& k : fnx::program_kernels()) modules.insert(k.module);
    const std::vector<std::string> out = fnx::left_out(fnx::program_kernels(), fnx::code_modules());
    std::printf("%zu kernels of %zu modules heard of, %zu modules known to load_modules\n", fnx::program_kernels().size(), modules.size(), fnx::code_modules().size());
    for (const std::string& k : out) std::printf("left out: %s and the others of its module\n", k.c_str());
    return out.empty() && modules.size() == fnx::code_modules().size() ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "names")) return names();
    try {
        int nd = 0;
        ck(cudaGetDeviceCount(&nd), "count");
        cu(cuInit(0), "cuInit");
        const std::vector<const void*> all = fnx::code_modules();
        std::vector<const void*> far;   // of the other modules
        for (const void* k : all)
            if (k != (const void*) k_here) far.push_back(k);
        if (far.size() < 4) throw std::runtime_error("too few modules to try");
        Card a(0);
        std::unique_ptr<Card> b(nd > 1 ? new Card(1) : nullptr);
        std::printf("%zu modules in this program, %d card(s)\n", all.size(), nd);
        a.open_wait();
        {
            Launch known((const void*) k_known, 0, a.runs);
            known.within(1000);
            std::printf("card 0 has an open wait: a kernel that has run here: %s\n", known.said().c_str());
            Launch other((const void*) k_other, 0, a.runs);
            other.within(1000);
            std::printf("  the first launch of another kernel of its module: %s\n", other.said().c_str());
            Launch fresh(far[0], 0, a.runs);
            fresh.within(1000);
            std::printf("  the first launch from a module not on the card: %s\n", fresh.said().c_str());
            if (b) {
                Launch there((const void*) k_known, 1, b->runs), new_there(far[1], 1, b->runs);
                there.within(1000), new_there.within(1000);
                std::printf("meanwhile on card 1, idle, from other threads: a kernel that has run there: %s\n", there.said().c_str());
                std::printf("  the first launch from a module not on that card: %s\n", new_there.said().c_str());
                a.written();   // before these are joined
            }
            a.written();
            const auto t0 = std::chrono::steady_clock::now();
            while (!(known.over && other.over && fresh.over) && since(t0) < 5000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (!(known.over && other.over && fresh.over)) {
                std::printf("first_launch_test: FAILED: a launch did not return 5 s after the word was written\n");
                std::fflush(stdout);
                std::_Exit(1);
            }
        }
        ck(cudaSetDevice(0), "set");
        ck(cudaDeviceSynchronize(), "sync");
        const fnx::KernelsHere before = fnx::kernels_here();
        const auto t0 = std::chrono::steady_clock::now();
        size_t free0 = 0, free1 = 0, total = 0;
        ck(cudaMemGetInfo(&free0, &total), "memory");
        fnx::load_modules();
        const double took = since(t0);
        ck(cudaMemGetInfo(&free1, &total), "memory");
        const fnx::KernelsHere after = fnx::kernels_here();
        std::printf("load_modules(): %d of %d functions on card 0 before it, %d after, in %.0f ms and %.1f MiB\n", before.on, before.of, after.on, took,
                    ((double) free0 - (double) free1) / 1048576);
        if (after.on != after.of) throw std::runtime_error(std::to_string(after.of - after.on) + " functions are not on the card after load_modules()");
        a.open_wait();
        bool held = false;
        double worst = 0;
        {
            std::vector<std::unique_ptr<Launch>> l;
            for (size_t i = 1; i < far.size(); ++i) {
                l.emplace_back(new Launch(far[i], 0, a.runs));
                held = held || !l.back()->within(1000);
                if (!held) worst = std::max(worst, l.back()->ms);
            }
            a.written();
        }
        if (failed) throw std::runtime_error(std::string("a launch was refused: ") + cudaGetErrorString((cudaError_t) failed.load()));
        if (held || worst > 100) throw std::runtime_error("a first launch behind an open wait " + (held ? std::string("was held") : "took " + std::to_string(worst) + " ms"));
        ck(cudaSetDevice(0), "set");
        ck(cudaDeviceSynchronize(), "sync");
        std::printf("then the first launches from the other %zu modules behind an open wait: at most %.2f ms\nfirst_launch_test: ok\n", far.size() - 1, worst);
    } catch (const std::exception& e) {
        std::printf("first_launch_test: FAILED: %s\n", e.what());
        return 1;
    }
    return 0;
}
