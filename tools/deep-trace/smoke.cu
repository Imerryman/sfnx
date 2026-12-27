// Known answer for the first approved capture: one kernel in one graph, one copy.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void deep_trace_write(int* value) { *value = 730; }

int main() {
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    int *value, *answer;
    check(cudaSetDevice(0));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&value, sizeof(int)));
    check(cudaMallocHost(&answer, sizeof(int)));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    deep_trace_write<<<1, 1, 0, stream>>>(value);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiateWithFlags(&executable, graph, 0));
    const auto range = nvtxRangeStartA("deep_trace_capture");
    check(cudaGraphLaunch(executable, stream));
    check(cudaMemcpyAsync(answer, value, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    nvtxRangeEnd(range);
    const bool correct = *answer == 730;
    return correct ? 0 : 1;
}
