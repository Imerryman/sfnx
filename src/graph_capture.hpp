#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fnx {

void ck(cudaError_t e, const char* what);

[[noreturn]] inline void cuda_cleanup_fatal(const char* what, cudaError_t error) {
    std::fprintf(stderr, "%s: %s. Exiting before CUDA-backed state is released.\n", what, cudaGetErrorString(error));
    std::_Exit(EXIT_FAILURE);
}

// Ownership after a failed destroy is unknown. Clear the stored handle before the call so nobody can retry it.
inline cudaError_t destroy_graph_exec(cudaGraphExec_t& exec) noexcept {
    const auto handle = exec;
    exec = nullptr;
    return handle ? cudaGraphExecDestroy(handle) : cudaSuccess;
}

// A card has no memory left for a graph. Nothing is broken: others can go to make room, or the window runs without one.
struct NoGraphRoom : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Of every graph made from here on. cudaGraphInstantiateFlagUseNodePriority: its kernels keep the priorities of the streams they were recorded on; without it they all have that of the stream it is launched in
inline unsigned graph_flags = 0;

// Own the independent capture origins and raw graphs until installation. An early card can fail while later cards
// still have open captures. Discard those captures on their own devices before their caller attempts any GPU fence.
// A thread may see to one card's part while others see to theirs (Engine::capture).
template <std::size_t N>
class GraphCapture {
    struct Origin {
        int device = -1;
        cudaStream_t stream = nullptr;     // while it records
        std::vector<cudaGraph_t> graphs;   // the pieces recorded, until each has its executable
        cudaError_t destroyed = cudaSuccess;
    };
    std::array<Origin, N> origins_{};

    static bool closed(cudaStream_t stream) noexcept {
        cudaStreamCaptureStatus state;
        return cudaStreamIsCapturing(stream, &state) == cudaSuccess && state == cudaStreamCaptureStatusNone;
    }

    static cudaError_t discard(Origin& origin) noexcept {
        const auto device = cudaSetDevice(origin.device);
        if (device != cudaSuccess) return device;
        cudaGraph_t abandoned = nullptr;
        if (origin.stream && !closed(origin.stream)) {
            const auto end = cudaStreamEndCapture(origin.stream, &abandoned);
            // Invalidated captures can report an error even though EndCapture removed them.
            if (end != cudaSuccess && !closed(origin.stream)) return end;
        }
        auto first = cudaSuccess;
        const auto destroy = [&](cudaGraph_t graph) {
            const auto status = graph ? cudaGraphDestroy(graph) : cudaSuccess;
            if (first == cudaSuccess) first = status;
        };
        for (const cudaGraph_t graph : origin.graphs) {
            if (graph == abandoned) abandoned = nullptr;
            destroy(graph);
        }
        destroy(abandoned);
        return first;
    }

    static void end(Origin& origin) {
        origin.graphs.push_back(nullptr);   // (its place first: a graph nobody can note down would be lost)
        ck(cudaStreamEndCapture(origin.stream, &origin.graphs.back()), "end capture");
    }

    static void place(Origin& origin, cudaGraph_t& graph, cudaGraphExec_t& exec, bool full) {
        cudaGraphExecUpdateResultInfo info{};
        if (full || !exec || cudaGraphExecUpdate(exec, graph, &info) != cudaSuccess) {
            if (exec) {
                cudaGetLastError();   // a different shape: a new executable in its place
                origin.destroyed = destroy_graph_exec(exec);
                ck(origin.destroyed, "graph exec destroy");
            }
            const auto made = full ? cudaErrorMemoryAllocation : cudaGraphInstantiate(&exec, graph, graph_flags);
            if (made != cudaSuccess) exec = nullptr;
            if (made == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                throw NoGraphRoom("instantiate: out of memory");
            }
            ck(made, "instantiate");
        }
        origin.destroyed = cudaGraphDestroy(graph);
        // A failed destroy leaves ownership uncertain. Clean the other origins without retrying this handle.
        graph = nullptr;
        ck(origin.destroyed, "graph destroy");
    }

public:
    GraphCapture() = default;
    GraphCapture(const GraphCapture&) = delete;
    GraphCapture& operator=(const GraphCapture&) = delete;

    ~GraphCapture() noexcept {
        auto first = cudaSuccess;
        for (auto& origin : origins_) {
            if (first == cudaSuccess) first = origin.destroyed;
            if (!origin.stream && origin.graphs.empty()) continue;
            const auto status = discard(origin);
            if (first == cudaSuccess) first = status;
        }
        if (first != cudaSuccess) cuda_cleanup_fatal("cannot discard CUDA graph capture", first);
    }

    // The caller has selected device, as for the surrounding stream operations.
    void begin(std::size_t i, int device, cudaStream_t stream, cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed) {
        origins_[i] = {device, stream, {}, cudaSuccess};
        ck(cudaStreamBeginCapture(stream, mode), "begin capture");
    }

    // What has been recorded so far is a piece of its own, and what comes from here on belongs to the next.
    void cut(std::size_t i, cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed) {
        end(origins_[i]);
        ck(cudaStreamBeginCapture(origins_[i].stream, mode), "begin capture");
    }

    // full: as if this card had no memory left for it (FNX_DS41_GRAPH_LIMIT)
    void install(std::size_t i, cudaGraphExec_t& exec, bool full = false) {
        auto& origin = origins_[i];
        end(origin);
        origin.stream = nullptr;
        place(origin, origin.graphs.front(), exec, full);
        origin.graphs.clear();
    }

    // One that was cut: its first piece's executable, then the others' in `rest`, as many as there are now.
    void install(std::size_t i, cudaGraphExec_t& exec, std::vector<cudaGraphExec_t>& rest) {
        auto& origin = origins_[i];
        end(origin);
        origin.stream = nullptr;
        for (; rest.size() + 1 > origin.graphs.size(); rest.pop_back()) {
            origin.destroyed = destroy_graph_exec(rest.back());
            ck(origin.destroyed, "graph exec destroy");
        }
        rest.resize(origin.graphs.size() - 1, nullptr);
        place(origin, origin.graphs.front(), exec, false);
        for (std::size_t k = 1; k < origin.graphs.size(); ++k) place(origin, origin.graphs[k], rest[k - 1], false);
        origin.graphs.clear();
    }
};

// One window's graph on every card. Whatever fails on the way, no card records any more when the exception leaves, no graph is without an owner, and nobody finds
// a graph under `key`: that says whom it is for, and is set once every card has its own.
//   run(f)      f once for all cards, or once on a thread of each (Engine::capture)
//   each(f)     f(c) for the cards that are the calling thread's, each with its device current
//   ready(c)    makes what card c's graph is to find there -> its device and stream
//   launch()    puts the kernels on those streams
//   place(c)    where the graph goes: exec, rest (the pieces behind the first) and key
//   cut         set while this records: launch() calls it where a piece ends. Null: the graph is one piece
template <std::size_t N, class Run, class Each, class Ready, class Launch, class Place, class Key>
void record_on_cards(Run&& run, Each&& each, Ready&& ready, Launch&& launch, Place&& place, const Key& key, std::function<void()>* cut) {
    for (std::size_t c = 0; c < N; ++c) place(c).key.clear();
    {
        GraphCapture<N> made;
        struct Unset {
            std::function<void()>* cut;
            ~Unset() {
                if (cut) *cut = nullptr;
            }
        } unset{cut};
        if (cut) *cut = [&] { each([&](std::size_t c) { made.cut(c); }); };
        run([&] {
            each([&](std::size_t c) {
                const std::pair<int, cudaStream_t> on = ready(c);
                made.begin(c, on.first, on.second);
            });
            launch();
            each([&](std::size_t c) { made.install(c, place(c).exec, place(c).rest); });
        });
    }
    for (std::size_t c = 0; c < N; ++c) place(c).key = key;
}

}  // namespace fnx
