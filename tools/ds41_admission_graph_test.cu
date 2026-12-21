// One card, no model. Exercise the record kernel that DS41 captures during warm_graphs().
#include "../src/ds41_impl.hpp"

#include <cstdio>
#include <new>
#include <stdexcept>
#include <utility>

namespace {
using namespace fnx;

void cuda_check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct HeatBuffer {
    unsigned picks[2]{};
};

struct Window {
    int picks[4]{1, 1, 1, 1};
    int slots[2]{0, -1};
    unsigned paused = 1;
    unsigned long long stats[tier::S_N]{};
    unsigned long long layer[tier::L_N]{};
};

struct RecordGraph {
    Window* window = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t exec = nullptr;

    ~RecordGraph() {
        if (stream) cudaStreamSynchronize(stream);
        if (exec) cudaGraphExecDestroy(exec);
        if (window) cudaFree(window);
        if (stream) cudaStreamDestroy(stream);
    }

    void setup(int expert) {
        cuda_check(cudaMallocManaged(&window, sizeof(*window)));
        new (window) Window{};
        for (auto& pick : window->picks) pick = expert;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        pause(false);
    }

    cudaError_t record(HeatBuffer& heat) {
        ds41::record_routes<1><<<1, 1, 0, stream>>>(window->picks, window->slots, heat.picks, &window->paused,
                                                    window->stats, window->layer, 4);
        return cudaGetLastError();
    }

    void capture(HeatBuffer& heat) {
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        const auto refused = ds41::set_heat_pause(&window->paused, false, stream);
        const auto recorded = record(heat);
        cudaGraph_t graph = nullptr;
        cuda_check(cudaStreamEndCapture(stream, &graph));
        const cudaError_t result = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        require(refused == cudaErrorStreamCaptureUnsupported, "heat gate accepted a resume during capture");
        cuda_check(recorded);
        cuda_check(result);
    }

    void replay() { cuda_check(cudaGraphLaunch(exec, stream)); }
    void pause(bool on) { cuda_check(ds41::set_heat_pause(&window->paused, on, stream)); }
    void sync() { cuda_check(cudaStreamSynchronize(stream)); }
};

void run_controls(HeatBuffer& heat) {
    {
        RecordGraph prior;
        prior.setup(0);
        cuda_check(prior.record(heat));
        prior.sync();
        require(heat.picks[0] == 4 && heat.picks[1] == 0, "recording with the initial gate open did not count real picks");
    }

    RecordGraph current;
    current.setup(1);
    current.pause(true);
    current.capture(heat);
    for (int i = 0; i < 3; ++i) current.replay();
    cuda_check(current.record(heat));
    current.sync();
    require(heat.picks[0] == 4 && heat.picks[1] == 0, "synthetic traffic changed pending real heat");
    require(current.window->stats[tier::S_COLD] == 16, "warmup did not execute both record paths");

    current.pause(false);
    for (int i = 0; i < 4; ++i) current.replay();
    current.sync();
    require(heat.picks[0] == 4 && heat.picks[1] == 16, "graph captured during warmup did not record real picks");
    require(current.window->stats[tier::S_COLD] == 32, "record stats did not survive graph replay");
}
}  // namespace

int main() {
    HeatBuffer* heat = nullptr;
    try {
        cuda_check(cudaMallocManaged(&heat, sizeof(*heat)));
        new (heat) HeatBuffer{};
        run_controls(*heat);
        cuda_check(cudaFree(std::exchange(heat, nullptr)));
        std::puts("PASS: capture rejects gate changes, paused recording preserves heat, and resumed replay records picks");
        return 0;
    } catch (const std::exception& e) {
        if (heat) cudaFree(heat);
        std::fprintf(stderr, "ds41 admission graph test: %s\n", e.what());
        return 1;
    }
}
