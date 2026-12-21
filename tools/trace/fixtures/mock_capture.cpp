// Real recorder and record layouts, with CPU-only implementations of CUPTI entry points.
#define SFNX_TRACE_TEST_CAP (16 << 10)
#include "../cupti_capture.cpp"

#include <cassert>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <sys/syscall.h>

static CUpti_BuffersCallbackRequestFunc request;
static CUpti_BuffersCallbackCompleteFunc complete;
static CUpti_TimestampCallbackFunc timestamp;
static CUpti_ActivityKernel9 kernel;
static unsigned returned;
static const char* scenario;
static std::atomic<bool> stall_write{false}, writer_in_write{false}, release_flush{false}, callbacks_done{false};
static std::atomic<unsigned> enabled_count{0};
static std::atomic<bool> close_entered{false}, release_close{false};

static bool is(const char* name) { return scenario && std::strcmp(scenario, name) == 0; }

// Stall an actual recorder output write, while allowing the separate control receipt.
extern "C" ssize_t write(int fd, const void* data, size_t size) {
    if (capture && fd == capture->fd && !capture->writer_done_ns) {
        std::string_view line(static_cast<const char*>(data), size);
        if ((is("slow_writer_ack") && line.find("\"point\":\"start\"") != line.npos) ||
            (is("late_ack_write") && line.find("\"kind\":\"start_ack\"") != line.npos))
            std::this_thread::sleep_for(140ms);
        if (stall_write.load()) {
            writer_in_write = true;
            while (stall_write.load()) std::this_thread::sleep_for(1ms);
        }
    }
    return syscall(SYS_write, fd, data, size);
}

extern "C" ssize_t read(int fd, void* data, size_t size) {
    ssize_t n = syscall(SYS_read, fd, data, size);
    if (n > 0 && is("late_stop") && std::string_view(static_cast<const char*>(data), n).find(
            "SFNX-CUDA-TRACE/2 stop ") == 0) std::this_thread::sleep_for(140ms);
    return n;
}

extern "C" int close(int fd) {
    if (capture && fd == capture->fd && capture->end_reason &&
        (is("slow_close") || is("close_timeout") || is("close_error")) && !close_entered.exchange(true)) {
        if (!is("close_error")) {
            while (!release_close) std::this_thread::sleep_for(1ms);
        } else {
            assert(syscall(SYS_close, fd) == 0);
            errno = EIO;
            return -1;
        }
    }
    return syscall(SYS_close, fd);
}

CUptiResult CUPTIAPI cuptiGetVersion(uint32_t* version) {
    *version = CUPTI_API_VERSION;
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityRegisterTimestampCallback(CUpti_TimestampCallbackFunc callback) {
    timestamp = callback;
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiSetThreadIdType(CUpti_ActivityThreadIdType type) {
    assert(type == CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM);
    return is("setup_failed") ? CUPTI_ERROR_NOT_SUPPORTED : CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiGetThreadIdType(CUpti_ActivityThreadIdType* type) {
    *type = CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM;
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivitySetAttribute(CUpti_ActivityAttribute, size_t*, void*) { return CUPTI_SUCCESS; }

CUptiResult CUPTIAPI cuptiActivityRegisterCallbacks(CUpti_BuffersCallbackRequestFunc req,
                                                   CUpti_BuffersCallbackCompleteFunc done) {
    assert(timestamp);
    request = req;
    complete = done;
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityEnable(CUpti_ActivityKind) {
    assert(timestamp);
    ++enabled_count;
    if (is("enable_deadline")) std::this_thread::sleep_for(55ms);
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityDisable(CUpti_ActivityKind) { return CUPTI_SUCCESS; }

CUptiResult CUPTIAPI cuptiGetTimestamp(uint64_t* stamp) {
    if (is("slow_anchor")) std::this_thread::sleep_for(20ms);
    *stamp = timestamp();
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiGetCallbackName(CUpti_CallbackDomain, CUpti_CallbackId, const char**) {
    return CUPTI_ERROR_INVALID_PARAMETER;
}

CUptiResult CUPTIAPI cuptiActivityGetNumDroppedRecords(CUcontext context, uint32_t stream, size_t* dropped) {
    assert(!context && !stream && callbacks_done);
    *dropped = is("cap") || is("backpressure") || is("writer_stall") ? 4 : 0;
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityGetNextRecord(uint8_t*, size_t valid, CUpti_Activity** activity) {
    if (!*activity) returned = 0;
    if (returned++ == valid / sizeof kernel) return CUPTI_ERROR_MAX_LIMIT_REACHED;
    *activity = reinterpret_cast<CUpti_Activity*>(&kernel);
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityFlushAll(uint32_t flag) {
    assert(flag == CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    if (is("flush_stall")) {
        while (!release_flush) std::this_thread::sleep_for(1ms);
    }
    if (is("cap") || is("backpressure") || is("writer_stall")) {
        kernel.kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
        kernel.start = nanos(CLOCK_MONOTONIC);
        kernel.end = kernel.start + 15;
        kernel.graphId = 8;
        kernel.graphNodeId = UINT64_MAX;
        kernel.name = "a\"symbol";
        uint8_t* buffers[buffer_count + 1]{};
        size_t size = 0, count = 0;
        for (unsigned i = 0; i <= buffer_count; ++i) {
            request(&buffers[i], &size, &count);
            assert(count == 0);
            assert(i == buffer_count ? !buffers[i] && !size : buffers[i] && size == buffer_size);
        }
        if (!is("cap")) stall_write = true;
        complete(nullptr, 0, buffers[0], buffer_size, (is("cap") ? 128 : 1) * sizeof kernel);
        if (!is("cap")) {
            while (!writer_in_write) std::this_thread::sleep_for(1ms);
        }
        // A wedged writer must not block any delivery path, even with all client slots borrowed.
        for (unsigned i = 1; i < buffer_count; ++i)
            complete(nullptr, 0, buffers[i], buffer_size, is("cap") ? 0 : sizeof kernel);
    }
    callbacks_done = true;
    return CUPTI_SUCCESS;
}

static std::string slurp(const std::string& path) {
    std::ifstream stream(path);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

static std::string wait_for(const std::string& path, const std::string& pattern) {
    for (int i = 0; i < 240; ++i) {
        std::string data = slurp(path);
        if (data.find(pattern) != std::string::npos && data.back() == '\n') return data;
        std::this_thread::sleep_for(5ms);
    }
    std::fprintf(stderr, "%s never recorded %s\n", scenario, pattern.c_str());
    std::abort();
}

static void marker(const std::string& dir, const std::string& action, const std::string& body) {
    const std::string temp = dir + "/../marker.tmp";
    {
        std::ofstream file(temp);
        file << body;
    }
    assert(chmod(temp.c_str(), 0600) == 0);
    assert(rename(temp.c_str(), (dir + "/" + action).c_str()) == 0);
}

int main(int argc, char** argv) {
    assert(argc == 3);
    scenario = argv[2];
    const std::string dir = argv[1], pid = std::to_string(getpid());
    const std::string output = dir + "/cuda." + pid + ".jsonl";
    const std::string terminal = dir + "/terminal." + pid + ".json";
    uint64_t ticks = process_start_ticks();
    const std::string prefix = "SFNX-CUDA-TRACE/2 ";
    const std::string identity = " " + pid + " " + std::to_string(ticks) + "\n";
    setenv("SFNX_CUDA_TRACE_DIR", argv[1], 1);
    setenv("SFNX_CUDA_TRACE_MS", "80", 1);
    if (is("bad_mode")) assert(chmod(dir.c_str(), 0755) == 0);
    if (is("stale")) marker(dir, "start", prefix + "start" + identity);
    if (is("bad_mode") || is("symlink") || is("wrong_exe")) {
        assert(!InitializeInjection());
        assert(access(output.c_str(), F_OK) != 0);
        return 0;
    }
    if (is("stale") || is("setup_failed")) {
        assert(!InitializeInjection());
        wait_for(output, is("stale") ? "INVALID_MARKER" : "SETUP_FAILED");
        assert(!enabled_count);
        return 0;
    }
    assert(InitializeInjection() == 1);
    wait_for(output, "\"kind\":\"armed\"");
    assert(!enabled_count);
    if (is("late")) {
        std::this_thread::sleep_for(400ms);
        marker(dir, "start", prefix + "start" + identity);
        wait_for(output, "ARM_TIMEOUT");
        assert(!enabled_count);
        return 0;
    }
    if (is("wrong_pid") || is("wrong_ticks") || is("oversized") || is("unknown") || is("premature_stop")) {
        const std::string action = is("unknown") ? "other" : is("premature_stop") ? "stop" : "start";
        const std::string payload = is("oversized") ? std::string(200, 'a') : prefix + action +
            (is("wrong_pid") ? " 1 " + std::to_string(ticks) + "\n" :
             is("wrong_ticks") ? " " + pid + " " + std::to_string(ticks + 1) + "\n" : identity);
        marker(dir, action, payload);
        wait_for(output, "INVALID_MARKER");
        assert(!enabled_count);
        return 0;
    }
    marker(dir, "start", prefix + "start" + identity);
    if (is("bad_stop")) {
        wait_for(output, "\"kind\":\"start_ack\"");
        marker(dir, "stop", prefix + "stop " + pid + " " + std::to_string(ticks + 1) + "\n");
        wait_for(output, "INVALID_MARKER");
    } else if (is("valid_stop")) {
        wait_for(output, "\"kind\":\"start_ack\"");
        marker(dir, "stop", prefix + "stop" + identity);
        wait_for(output, "\"reason\":\"STOP\"");
    } else if (is("late_stop")) {
        wait_for(output, "\"kind\":\"start_ack\"");
        marker(dir, "stop", prefix + "stop" + identity);
        wait_for(terminal, "\"reason\":\"DURATION\"");
    } else if (is("slow_anchor") || is("slow_writer_ack") || is("late_ack_write")) {
        if (is("late_ack_write")) {
            auto data = wait_for(output, "\"kind\":\"start_ack\"");
            auto ack = data.find("\"kind\":\"start_ack\"");
            std::string field = "\"deadline_mono_ns\":";
            uint64_t deadline = std::stoull(data.substr(data.find(field, ack) + field.size()));
            // The mock parent performs the prescribed deadline check before dispatch.
            bool would_dispatch = nanos(CLOCK_MONOTONIC) < deadline;
            assert(!would_dispatch);
        }
        wait_for(terminal, "\"reason\":\"CAPTURE_TIMEOUT\"");
        assert(!capture->start_ack_ns);
        if (!is("late_ack_write"))
            assert(slurp(output).find("\"kind\":\"start_ack\"") == std::string::npos);
    } else if (is("slow_close") || is("close_timeout") || is("close_error")) {
        auto data = wait_for(output, "\"kind\":\"footer\"");
        assert(data.find("\"reason\":\"DURATION\"") != std::string::npos);
        if (is("slow_close")) {
            assert(access(terminal.c_str(), F_OK) != 0);
            assert(!capture->writer_done_ns);
            release_close = true;
            wait_for(terminal, "\"status\":\"FINALIZED\"");
        } else {
            auto receipt = wait_for(terminal, is("close_error") ? "IO_ERROR" : "WRITER_TIMEOUT");
            assert(receipt.find("\"status\":\"PARTIAL\"") != std::string::npos);
            release_close = true;
            if (is("close_timeout")) {
                for (int i = 0; i < 50 && !capture->writer_done_ns; ++i) std::this_thread::sleep_for(1ms);
                assert(capture->writer_done_ns);
                assert(slurp(terminal) == receipt);
            }
        }
    } else if (is("flush_stall")) {
        wait_for(terminal, "FLUSH_TIMEOUT");
        assert(!capture->flush_done_ns && !callbacks_done);
        wait_for(output, "FLUSH_TIMEOUT");
        release_flush = true;
    } else if (is("writer_stall") || is("backpressure")) {
        auto limit = Clock::now() + 100ms;
        while (!callbacks_done && Clock::now() < limit) std::this_thread::sleep_for(1ms);
        if (is("writer_stall")) {
            wait_for(terminal, "WRITER_TIMEOUT");
        } else {
            // Capture duration was 80 ms. Allow the flush worker to start on a busy CI VM.
            for (int i = 0; !callbacks_done && i < 50; ++i) std::this_thread::sleep_for(1ms);
        }
        assert(writer_in_write && callbacks_done);
        stall_write = false;
        auto data = wait_for(output, "\"kind\":\"footer\"");
        assert(data.find("\"queue_dropped_buffers\":8") != std::string::npos);
        assert(data.find("\"buffer_exhaustion\":1") != std::string::npos);
        assert(data.find("\"outstanding_buffers\":0") != std::string::npos);
        assert(data.size() <= file_limit);
    } else if (is("enable_deadline")) {
        wait_for(output, "ENABLE_DEADLINE");
        assert(enabled_count == 2);
        assert(slurp(output).find("\"point\":\"start\"") == std::string::npos);
    } else if (is("cap")) {
        auto data = wait_for(output, "\"kind\":\"footer\"");
        assert(data.size() <= file_limit);
        assert(data.find("\"reason\":\"BYTE_LIMIT\"") != std::string::npos);
        assert(data.find("\"capped\":true") != std::string::npos);
        assert(data.find("\"cupti_dropped\":4") != std::string::npos);
        assert(data.find("\"graph_node_id\":18446744073709551615") != std::string::npos);
        assert(data.find("a\\\"symbol") != std::string::npos);
    } else {
        std::abort();
    }
}
