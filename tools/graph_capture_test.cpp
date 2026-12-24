// record_on_cards and GraphCapture (src/graph_capture.hpp) without a card. CUDA is a stand-in here that knows what records, which graphs and executables are alive and
// which were let go, and that fails at any one call it is told to. Whatever the call: no card records any more when the exception is out, no graph is left without an
// owner, nothing is destroyed twice, no card says that it has the window's graph unless all have it, and the next try works. In one piece and in several, over graphs of
// the same and of another shape, with all cards on one thread and with a thread a card.
#include "../src/graph_capture.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <thread>

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace fnx;
void fnx::ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(what);
}

namespace {
constexpr int CARDS = 4;
constexpr int WRONG = 3;   // a run's exit code when something is not as it should be; EXIT_FAILURE is cuda_cleanup_fatal's
struct Seen {              // by the process that waits for a run
    int calls;
    char at[24], wrong[120];
}* seen;
[[noreturn]] void wrong(const std::string& what) {
    std::snprintf(seen->wrong, sizeof seen->wrong, "%s", what.c_str());
    _exit(WRONG);
}

struct Cuda {
    std::recursive_mutex mu;
    std::map<cudaStream_t, bool> records;
    std::set<void*> graphs, execs;   // alive
    std::uintptr_t next = 1;
    int fails_at = -1;
    bool counts = false, other_shape = false;
} cuda;
thread_local int device = -1;
using Lock = std::lock_guard<std::recursive_mutex>;
cudaStream_t stream_of(std::size_t card) { return reinterpret_cast<cudaStream_t>((card + 1) * 4096); }
void* handle() { return reinterpret_cast<void*>(0x100000 + 16 * cuda.next++); }
bool fails(const char* at) {   // (under cuda.mu)
    if (!cuda.counts || seen->calls++ != cuda.fails_at) return false;
    std::snprintf(seen->at, sizeof seen->at, "%s", at);
    return true;
}
}  // namespace

const char* cudaGetErrorString(cudaError_t) { return "the stand-in's error"; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaSetDevice(int d) {
    Lock lk(cuda.mu);
    if (fails("set device")) return cudaErrorInvalidDevice;
    device = d;
    return cudaSuccess;
}
cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode) {
    Lock lk(cuda.mu);
    if (s != stream_of(std::size_t(device))) wrong("a recording begins on another card's stream");
    if (cuda.records[s]) wrong("a stream records already");
    if (fails("begin")) return cudaErrorUnknown;
    cuda.records[s] = true;
    return cudaSuccess;
}
cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* graph) {
    Lock lk(cuda.mu);
    if (!cuda.records[s]) return cudaErrorIllegalState;
    if (fails("end")) return cudaErrorUnknown;   // (and it still records)
    cuda.records[s] = false;
    *graph = static_cast<cudaGraph_t>(handle());
    cuda.graphs.insert(*graph);
    return cudaSuccess;
}
cudaError_t cudaStreamIsCapturing(cudaStream_t s, cudaStreamCaptureStatus* status) {
    Lock lk(cuda.mu);
    *status = cuda.records[s] ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long) {
    Lock lk(cuda.mu);
    if (!cuda.graphs.count(graph)) wrong("an executable is made of a graph that is gone");
    if (fails("instantiate")) return seen->calls % 2 ? cudaErrorMemoryAllocation : cudaErrorUnknown;
    *exec = static_cast<cudaGraphExec_t>(handle());
    cuda.execs.insert(*exec);
    return cudaSuccess;
}
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphExecUpdateResultInfo*) {
    Lock lk(cuda.mu);
    if (!cuda.execs.count(exec) || !cuda.graphs.count(graph)) wrong("an update of or with something that is gone");
    return cuda.other_shape || fails("update") ? cudaErrorGraphExecUpdateFailure : cudaSuccess;   // (no failure: a new one is made)
}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) {
    Lock lk(cuda.mu);
    if (!cuda.execs.erase(exec)) wrong("an executable is destroyed twice");
    return fails("exec destroy") ? cudaErrorUnknown : cudaSuccess;   // (whose it is now nobody knows: it must not be tried again)
}
cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    Lock lk(cuda.mu);
    if (!cuda.graphs.erase(graph)) wrong("a graph is destroyed twice");
    return fails("graph destroy") ? cudaErrorUnknown : cudaSuccess;
}

namespace {
struct Slot {
    cudaGraphExec_t exec = nullptr;
    std::vector<cudaGraphExec_t> rest;
    std::vector<int> key;
};
struct Case {
    int before, pieces;   // graphs the cards have from an earlier window (0: none), and what this one's is cut into
    bool other, threads;
};

void record(std::vector<Slot>& slots, std::function<void()>& cut, int pieces, bool threads, const std::vector<int>& key) {
    static thread_local int mine = -1;
    record_on_cards<CARDS>(
        [&](const std::function<void()>& f) {
            if (!threads) return f();
            std::vector<std::thread> t;
            std::vector<std::exception_ptr> failed(CARDS);
            for (int c = 0; c < CARDS; ++c)
                t.emplace_back([&, c] {
                    mine = c;
                    try {
                        f();
                    } catch (...) {
                        failed[std::size_t(c)] = std::current_exception();
                    }
                });
            for (auto& x : t) x.join();
            for (auto& x : failed)
                if (x) std::rethrow_exception(x);
        },
        [&](auto&& f) {
            for (int c = 0; c < CARDS; ++c)
                if (mine < 0 || mine == c) {
                    ck(cudaSetDevice(c), "set");
                    f(std::size_t(c));
                }
        },
        [&](std::size_t c) {
            Lock lk(cuda.mu);
            if (fails("tables")) throw std::bad_alloc();   // no memory for what the graph is to find on this card
            return std::make_pair(int(c), stream_of(c));
        },
        [&] {
            {
                Lock lk(cuda.mu);
                if (fails("launch")) throw std::runtime_error("a kernel is refused");
            }
            for (int k = 1; k < pieces; ++k) cut();
        },
        [&](std::size_t c) -> Slot& { return slots[c]; }, key, pieces > 1 ? &cut : nullptr);
}

void look(const std::vector<Slot>& slots, const std::function<void()>& cut, bool made, int pieces, const std::vector<int>& key) {
    for (const auto& r : cuda.records)
        if (r.second) wrong("a card still records");
    if (!cuda.graphs.empty()) wrong(std::to_string(cuda.graphs.size()) + " graphs without an owner");
    if (cut) wrong("where to cut is still set, and what it was for is gone");
    std::set<void*> owned;
    for (const Slot& s : slots) {
        std::vector<cudaGraphExec_t> all(s.rest);
        all.push_back(s.exec);
        for (const auto x : all) {
            if (x && !owned.insert(x).second) wrong("an executable has two owners");
            if (x && !cuda.execs.count(x)) wrong("a card holds an executable that is gone");
            if (made && !x) wrong("a card lacks a piece of its graph");
        }
        if (made && int(s.rest.size()) + 1 != pieces) wrong("a graph of " + std::to_string(s.rest.size() + 1) + " pieces, not " + std::to_string(pieces));
        if (s.key != (made ? key : std::vector<int>{})) wrong(made ? "a card does not say that it has the graph" : "a card says that it has a graph, and not all of them do");
    }
    if (owned != cuda.execs) wrong(std::to_string(cuda.execs.size() - owned.size()) + " executables without an owner");
}

void run(const Case& k, int fails_at) {
    std::vector<Slot> slots(CARDS);
    std::function<void()> cut;
    if (k.before) {
        record(slots, cut, k.before, k.threads, {7});
        look(slots, cut, true, k.before, {7});
    }
    cuda.other_shape = k.other, cuda.fails_at = fails_at, cuda.counts = true;
    bool made = true;
    try {
        record(slots, cut, k.pieces, k.threads, {1, 2});
    } catch (const std::exception&) {
        made = false;
    }
    cuda.counts = false;
    if (made && seen->calls > fails_at && std::string(seen->at) != "update") wrong("a failure that nobody hears of");
    look(slots, cut, made, k.pieces, {1, 2});
    record(slots, cut, k.pieces, k.threads, {3});   // the next window finds everything in order
    look(slots, cut, true, k.pieces, {3});
}
}  // namespace

int main() {
    seen = static_cast<Seen*>(mmap(nullptr, sizeof(Seen), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    int runs = 0, bad = 0, ended = 0;
    // a handle that could not be destroyed is nobody's from then on (Engine's destructor goes on with the next)
    cudaGraphExec_t lost = static_cast<cudaGraphExec_t>(handle());
    cuda.execs.insert(lost), cuda.counts = true, cuda.fails_at = 0;
    if (destroy_graph_exec(lost) == cudaSuccess || lost) std::printf("FAIL: an executable that could not be destroyed is kept, for somebody to try again\n"), ++bad;
    cuda.counts = false;
    std::map<std::string, int> at;
    for (const int before : {0, 1, 3, 4})
        for (const int pieces : {1, 3})
            for (const bool other : {false, true})
                for (const bool threads : {false, true})
                    for (int fails_at = 0;; ++fails_at, ++runs) {
                        *seen = Seen{};
                        std::fflush(stdout);
                        const pid_t child = fork();
                        if (child == 0) {
                            if (!std::freopen("/dev/null", "w", stderr)) _exit(WRONG);   // (cuda_cleanup_fatal's line)
                            run({before, pieces, other, threads}, fails_at);
                            _exit(0);
                        }
                        int status = 0;
                        waitpid(child, &status, 0);
                        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
                        const std::string what = seen->at;
                        // a handle that could not be destroyed may still be somebody's: the process ends before anything else is let go
                        const bool ends = what == "exec destroy" || what == "graph destroy";
                        ended += ends, ++at[what.empty() ? "nothing" : what];
                        if (code != (ends ? EXIT_FAILURE : 0) && ++bad <= 12)
                            std::printf("FAIL: call %d fails (%s), %d pieces over %d%s%s: %s\n", fails_at, what.empty() ? "none" : what.c_str(), pieces, before,
                                        other ? " of another shape" : "", threads ? ", a thread a card" : "", code == WRONG ? seen->wrong : ("exit code " + std::to_string(code)).c_str());
                        if (what.empty()) break;   // past the last call
                    }
    if (at.size() != 10) std::printf("FAIL: only %zu kinds of failure came up, not 10\n", at.size()), ++bad;
    if (bad) {
        std::printf("graph_capture_test: %d of %d runs failed\n", bad, runs);
        return 1;
    }
    std::printf("graph_capture_test: ok (%d recordings on %d cards, each with another call that failed; %d ended the process, as they have to)\n", runs, CARDS, ended);
}
