#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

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

// Own the independent capture origins and raw graphs until installation. An early card can fail while later cards
// still have open captures. Discard those captures on their own devices before their caller attempts any GPU fence.
// Of every graph made from here on. cudaGraphInstantiateFlagUseNodePriority: its kernels keep the priorities of the streams they were recorded on; without it they all have that of the stream it is launched in
inline unsigned graph_flags = 0;

template <std::size_t N>
class GraphCapture {
    struct Origin {
        int device = -1;
        cudaStream_t stream = nullptr;
        cudaGraph_t graph = nullptr;
    };
    std::array<Origin, N> origins_{};
    cudaError_t destroy_error_ = cudaSuccess;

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
        const auto graph = origin.graph ? cudaGraphDestroy(origin.graph) : cudaSuccess;
        const auto other = abandoned && abandoned != origin.graph ? cudaGraphDestroy(abandoned) : cudaSuccess;
        return graph != cudaSuccess ? graph : other;
    }

public:
    GraphCapture() = default;
    GraphCapture(const GraphCapture&) = delete;
    GraphCapture& operator=(const GraphCapture&) = delete;

    ~GraphCapture() noexcept {
        auto first = destroy_error_;
        for (auto& origin : origins_) {
            if (!origin.stream && !origin.graph) continue;
            const auto status = discard(origin);
            if (first == cudaSuccess) first = status;
        }
        if (first != cudaSuccess) cuda_cleanup_fatal("cannot discard CUDA graph capture", first);
    }

    // The caller has selected device, as for the surrounding stream operations.
    void begin(std::size_t i, int device, cudaStream_t stream, cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed) {
        origins_[i] = {device, stream, nullptr};
        ck(cudaStreamBeginCapture(stream, mode), "begin capture");
    }

    // full: as if this card had no memory left for it (FNX_DS41_GRAPH_LIMIT)
    void install(std::size_t i, cudaGraphExec_t& exec, bool full = false) {
        auto& origin = origins_[i];
        ck(cudaStreamEndCapture(origin.stream, &origin.graph), "end capture");
        origin.stream = nullptr;
        cudaGraphExecUpdateResultInfo info{};
        if (full || !exec || cudaGraphExecUpdate(exec, origin.graph, &info) != cudaSuccess) {
            if (exec) {
                cudaGetLastError();   // a different shape: a new executable in its place
                destroy_error_ = destroy_graph_exec(exec);
                ck(destroy_error_, "graph exec destroy");
            }
            const auto made = full ? cudaErrorMemoryAllocation : cudaGraphInstantiate(&exec, origin.graph, graph_flags);
            if (made != cudaSuccess) exec = nullptr;
            if (made == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                throw NoGraphRoom("instantiate: out of memory");
            }
            ck(made, "instantiate");
        }
        destroy_error_ = cudaGraphDestroy(origin.graph);
        // A failed destroy leaves ownership uncertain. Clean the other origins without retrying this handle.
        origin.graph = nullptr;
        ck(destroy_error_, "graph destroy");
    }
};

}  // namespace fnx
