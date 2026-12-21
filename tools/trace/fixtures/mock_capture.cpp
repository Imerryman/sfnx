// Real recorder and record layouts, with CPU-only implementations of the CUPTI entry points.
#define SFNX_TRACE_TEST_CAP (16 << 10)
#include "../cupti_capture.cpp"

#include <cassert>
#include <fstream>
#include <iterator>

static CUpti_BuffersCallbackRequestFunc request;
static CUpti_BuffersCallbackCompleteFunc complete;
static CUpti_ActivityKernel9 kernel;
static unsigned returned;

CUptiResult CUPTIAPI cuptiGetVersion(uint32_t* version) {
    *version = CUPTI_API_VERSION;
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivitySetAttribute(CUpti_ActivityAttribute, size_t*, void*) {
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityRegisterCallbacks(CUpti_BuffersCallbackRequestFunc req,
                                                   CUpti_BuffersCallbackCompleteFunc done) {
    request = req;
    complete = done;
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityEnable(CUpti_ActivityKind) { return CUPTI_SUCCESS; }
CUptiResult CUPTIAPI cuptiActivityDisable(CUpti_ActivityKind) { return CUPTI_SUCCESS; }

CUptiResult CUPTIAPI cuptiGetTimestamp(uint64_t* stamp) {
    *stamp = nanos(CLOCK_MONOTONIC);
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiGetCallbackName(CUpti_CallbackDomain, CUpti_CallbackId, const char**) {
    return CUPTI_ERROR_INVALID_PARAMETER;
}

CUptiResult CUPTIAPI cuptiActivityGetNumDroppedRecords(CUcontext, uint32_t, size_t* dropped) {
    *dropped = 4;
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityGetNextRecord(uint8_t*, size_t, CUpti_Activity** activity) {
    if (!*activity) returned = 0;
    if (returned++ == 128) return CUPTI_ERROR_MAX_LIMIT_REACHED;
    *activity = reinterpret_cast<CUpti_Activity*>(&kernel);
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityFlushAll(uint32_t flag) {
    assert(flag == CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    uint8_t* buffers[buffer_count + 1]{};
    size_t size = 0, count = 0;
    for (unsigned i = 0; i <= buffer_count; ++i) {
        request(&buffers[i], &size, &count);
        assert(count == 0);
        assert(i == buffer_count ? !buffers[i] && !size : buffers[i] && size == buffer_size);
    }
    kernel.kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
    kernel.start = nanos(CLOCK_MONOTONIC);
    kernel.end = kernel.start + 15;
    kernel.graphId = 8;
    kernel.graphNodeId = UINT64_MAX;
    kernel.name = "a\"symbol";
    for (unsigned i = 0; i < buffer_count; ++i)
        complete(nullptr, 0, buffers[i], buffer_size, i == 0 ? 128 * sizeof kernel : 0);
    return CUPTI_SUCCESS;
}

static std::string slurp(const std::string& path) {
    std::ifstream stream(path);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

int main(int argc, char** argv) {
    assert(argc == 2);
    setenv("SFNX_CUDA_TRACE_DIR", argv[1], 1);
    setenv("SFNX_CUDA_TRACE_MS", "80", 1);
    assert(InitializeInjection() == 1);
    const std::string dir = std::string(argv[1]) + "/";
    const std::string pid = std::to_string(getpid());
    const std::string output = dir + "cuda." + pid + ".jsonl";
    std::this_thread::sleep_for(150ms);
    assert(slurp(output).find("\"point\":\"start\"") == std::string::npos);
    std::ofstream(dir + "start." + pid).close();
    std::string data;
    for (int i = 0; i < 200; ++i) {
        data = slurp(output);
        if (data.find("\"kind\":\"footer\"") != std::string::npos && data.back() == '\n') break;
        std::this_thread::sleep_for(10ms);
    }
    assert(data.size() <= file_limit);
    assert(data.find("\"reason\":\"byte_limit\"") != std::string::npos);
    assert(data.find("\"capped\":true") != std::string::npos);
    assert(data.find("\"buffer_exhaustion\":1") != std::string::npos);
    assert(data.find("\"outstanding_buffers\":0") != std::string::npos);
    assert(data.find("\"cupti_dropped\":68") != std::string::npos);
    assert(data.find("\"graph_node_id\":18446744073709551615") != std::string::npos);
    assert(data.find("a\\\"symbol") != std::string::npos);
}
