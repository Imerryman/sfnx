// Two ordered CUDA nodes and a four-byte download with a known answer.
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

__global__ void deep_trace_write(int* value) { *value = 729; }
__global__ void deep_trace_increment(int* value) { ++*value; }

int main() {
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    if (devices != 1) {
        std::fprintf(stderr, "Expected one visible CUDA device, saw %d\n", devices);
        return 1;
    }
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0));
    if (properties.major != 7 || properties.minor != 0) {
        std::fprintf(stderr, "Expected GV100 (sm_70), saw %s (sm_%d%d)\n",
                     properties.name, properties.major, properties.minor);
        return 1;
    }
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
    deep_trace_increment<<<1, 1, 0, stream>>>(value);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiateWithFlags(&executable, graph, 0));
    const auto range = nvtxRangeStartA("deep_trace_capture");
    check(cudaGraphLaunch(executable, stream));
    check(cudaMemcpyAsync(answer, value, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    const bool correct = *answer == 730;
    if (correct) nvtxMarkA("deep_trace: one GV100, answer 730");
    nvtxRangeEnd(range);
    return correct ? 0 : 1;
}
