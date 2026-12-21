// One card, no model. Exercise the record kernel that DS41 captures during warm_graphs().
#include "../src/ds41_impl.hpp"
#include "../src/expert_tier.hpp"

#include <cstdio>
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

struct ModelHeat {
    unsigned picks[2]{};
};

struct Window {
    int picks[4]{1, 1, 1, 1};
    int slots[2]{0, -1};
    unsigned paused = 0;
    unsigned long long stats[tier::S_N]{};
    unsigned long long layer[tier::L_N]{};
};

struct EngineGraph {
    Window* window = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t exec = nullptr;

    ~EngineGraph() {
        if (stream) cudaStreamSynchronize(stream);
        if (exec) cudaGraphExecDestroy(exec);
        if (window) cudaFree(window);
        if (stream) cudaStreamDestroy(stream);
    }

    void setup() {
        cuda_check(cudaMallocManaged(&window, sizeof(*window)));
        *window = Window{};
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    void record(ModelHeat& heat) {
        ds41::record_routes<1><<<1, 1, 0, stream>>>(window->picks, window->slots, heat.picks, &window->paused,
                                                    window->stats, window->layer, 4);
        cuda_check(cudaGetLastError());
    }

    void capture(ModelHeat& heat) {
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        record(heat);
        cudaGraph_t graph = nullptr;
        cuda_check(cudaStreamEndCapture(stream, &graph));
        const cudaError_t result = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        cuda_check(result);
    }

    void replay() { cuda_check(cudaGraphLaunch(exec, stream)); }
    void pause(bool on) { cuda_check(ds41::set_heat_pause(&window->paused, on, stream)); }
    void sync() { cuda_check(cudaStreamSynchronize(stream)); }
};

void run_controls(ModelHeat& heat) {
    heat = ModelHeat{};
    {
        EngineGraph prior;
        prior.setup();
        for (auto& pick : prior.window->picks) pick = 0;
        prior.record(heat);
        prior.sync();
        require(heat.picks[0] == 4 && heat.picks[1] == 0, "prior Engine did not record real heat");
    }

    EngineGraph current;
    current.setup();
    current.pause(true);
    current.capture(heat);
    for (int i = 0; i < 3; ++i) current.replay();
    current.record(heat);
    current.sync();
    require(heat.picks[0] == 4 && heat.picks[1] == 0, "synthetic traffic changed pending real heat");
    require(current.window->stats[tier::S_COLD] == 16, "warmup did not execute both record paths");

    tier::HeatOpts opts;
    opts.margin = 2;
    opts.plus = 4;
    tier::Admission priors({{1, 0}}, opts);
    priors.window(heat.picks, 4);
    require(priors.tick().empty() && priors.resident(0, 0), "synthetic traffic affected prior placement");

    current.pause(false);
    for (int i = 0; i < 4; ++i) current.replay();
    current.sync();
    require(heat.picks[0] == 4 && heat.picks[1] == 16, "graph captured during warmup did not record real picks");
    require(current.window->stats[tier::S_COLD] == 32, "record stats did not survive graph replay");
    tier::Admission control({{1, 0}}, opts);
    control.window(heat.picks, 20);
    const auto swaps = control.tick();
    require(swaps.size() == 1 && swaps[0].in == 1 && swaps[0].out == 0, "real replay did not yield a promotion");
    control.finish(swaps[0]);
    require(control.resident(0, 1) && !control.resident(0, 0), "positive control did not change placement");
}
}  // namespace

int main() {
    ModelHeat* heat = nullptr;
    try {
        cuda_check(cudaMallocManaged(&heat, sizeof(*heat)));
        run_controls(*heat);
        cuda_check(cudaFree(std::exchange(heat, nullptr)));
        std::puts("PASS: warmup keeps pending real heat and replay records real picks");
        return 0;
    } catch (const std::exception& e) {
        if (heat) cudaFree(heat);
        std::fprintf(stderr, "ds41 admission graph test: %s\n", e.what());
        return 1;
    }
}
