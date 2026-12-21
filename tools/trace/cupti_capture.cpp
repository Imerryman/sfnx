// A one-shot CUDA injection recorder. Keep the lab's kernel CSV tracer independent.
#include <cupti.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef SFNX_TRACE_SOURCE
#define SFNX_TRACE_SOURCE "unsealed"
#endif

namespace {

constexpr size_t buffer_size = 1 << 20;
constexpr unsigned buffer_count = 16;
#ifndef SFNX_TRACE_TEST_CAP
constexpr size_t file_limit = 128 << 20;
#else
constexpr size_t file_limit = SFNX_TRACE_TEST_CAP;
#endif
constexpr size_t footer_reserve = 4096;
static_assert(file_limit > 2 * footer_reserve);
constexpr int max_ms = 15000;
constexpr int arm_ms = 900000;
constexpr size_t device_buffer_size = 1 << 20;
constexpr size_t device_buffer_pool = 8;
constexpr size_t device_buffer_preallocate = 2;

struct Kind {
    CUpti_ActivityKind id;
    const char* name;
};
constexpr Kind kinds[] = {
    {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, "kernel"},
    {CUPTI_ACTIVITY_KIND_MEMCPY, "memcpy"},
    {CUPTI_ACTIVITY_KIND_MEMCPY2, "peer_copy"},
    {CUPTI_ACTIVITY_KIND_MEMSET, "memset"},
    {CUPTI_ACTIVITY_KIND_RUNTIME, "runtime"},
    {CUPTI_ACTIVITY_KIND_DRIVER, "driver"},
};

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

struct Recorder {
    // CUDA owns the requested slots until it returns them. No allocation in request_buffer.
    alignas(64) uint8_t buffers[buffer_count][buffer_size];
    std::atomic<uint32_t> used{0};
    std::atomic<uint64_t> buffer_misses{0};
    std::atomic<bool> capped{false};
    std::atomic<bool> io_failed{false};
    std::mutex output;
    int dir = -1, fd = -1, pid = 0, duration_ms = 0;
    char start_marker[48], stop_marker[48];
    size_t bytes = 0, records = 0;
    uint64_t dropped = 0, discarded = 0, incomplete = 0, unknown = 0;
    uint64_t read_errors = 0, drop_errors = 0, flush_errors = 0, disable_errors = 0;
};

// CUDA can call buffer callbacks during teardown. The library lives until process exit.
Recorder* capture = nullptr;
std::once_flag initialize_once;
int injected = 0;

uint64_t nanos(clockid_t clock) {
    timespec value{};
    if (clock_gettime(clock, &value) != 0) return 0;
    return uint64_t(value.tv_sec) * 1000000000 + value.tv_nsec;
}

void emit_locked(bool activity, const char* fmt, ...) {
    auto& c = *capture;
    if (c.fd < 0 || c.io_failed) return;
    char line[2048];
    va_list args;
    va_start(args, fmt);
    int length = std::vsnprintf(line, sizeof line, fmt, args);
    va_end(args);
    if (length < 0 || size_t(length) >= sizeof line) {
        c.io_failed = true;
        return;
    }
    if (activity && (c.capped || c.bytes + length > file_limit - footer_reserve)) {
        c.capped = true;
        ++c.discarded;
        return;
    }
    if (c.bytes + length > file_limit) {
        c.io_failed = true;
        return;
    }
    for (int offset = 0; offset < length;) {
        ssize_t n = write(c.fd, line + offset, length - offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            c.io_failed = true;
            return;
        }
        offset += n;
        c.bytes += n;
    }
    if (activity) ++c.records;
}

void CUPTIAPI request_buffer(uint8_t** buffer, size_t* size, size_t* max_records) {
    auto& c = *capture;
    *buffer = nullptr;
    *size = *max_records = 0;
    uint32_t occupied = c.used.load();
    while (occupied != (1u << buffer_count) - 1) {
        unsigned i = __builtin_ctz(~occupied);
        if (c.used.compare_exchange_weak(occupied, occupied | (1u << i))) {
            *buffer = c.buffers[i];
            *size = buffer_size;
            return;
        }
    }
    ++c.buffer_misses;
}

// Limit names to printable symbol text. Arguments, memory addresses and memcpy/memset data
// are never read. The Memset4 fill value is also omitted.
void symbol_json(char (&quoted)[257], const char* name) {
    if (!name) {
        std::strcpy(quoted, "null");
        return;
    }
    size_t out = 0;
    quoted[out++] = '"';
    for (size_t i = 0; i < 127 && name[i]; ++i) {
        unsigned char ch = name[i];
        if (ch == '"' || ch == '\\') quoted[out++] = '\\';
        quoted[out++] = ch < 32 || ch > 126 ? '?' : ch;
    }
    quoted[out++] = '"';
    quoted[out] = 0;
}

template <typename Record>
void gpu(const char* kind, const Record& r, const char* extra) {
    if (!r.start || !r.end || r.end < r.start) ++capture->incomplete;
    emit_locked(true, "{\"kind\":\"%s\",\"start_ns\":%llu,\"end_ns\":%llu,"
                      "\"device\":%u,\"context\":%u,\"stream\":%u,\"correlation\":%u,"
                      "\"graph_id\":%u,\"graph_node_id\":%llu%s}\n",
                kind, (unsigned long long)r.start, (unsigned long long)r.end,
                r.deviceId, r.contextId, r.streamId, r.correlationId, r.graphId,
                (unsigned long long)r.graphNodeId, extra);
}

void record(const CUpti_Activity* activity) {
    char extra[512];
    switch (activity->kind) {
    case CUPTI_ACTIVITY_KIND_KERNEL:
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
        const auto& r = *reinterpret_cast<const CUpti_ActivityKernel9*>(activity);
        char name[257];
        symbol_json(name, r.name);
        std::snprintf(extra, sizeof extra, ",\"name\":%s", name);
        gpu("kernel", r, extra);
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY: {
        const auto& r = *reinterpret_cast<const CUpti_ActivityMemcpy6*>(activity);
        std::snprintf(extra, sizeof extra, ",\"bytes\":%llu,\"copy_kind\":%u,\"runtime_correlation\":%u",
                      (unsigned long long)r.bytes, unsigned(r.copyKind), r.runtimeCorrelationId);
        gpu("memcpy", r, extra);
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY2: {
        const auto& r = *reinterpret_cast<const CUpti_ActivityMemcpyPtoP4*>(activity);
        std::snprintf(extra, sizeof extra, ",\"bytes\":%llu,\"copy_kind\":%u,\"src_device\":%u,"
                                           "\"dst_device\":%u,\"src_context\":%u,\"dst_context\":%u",
                      (unsigned long long)r.bytes, unsigned(r.copyKind), r.srcDeviceId, r.dstDeviceId,
                      r.srcContextId, r.dstContextId);
        gpu("peer_copy", r, extra);
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMSET: {
        const auto& r = *reinterpret_cast<const CUpti_ActivityMemset4*>(activity);
        std::snprintf(extra, sizeof extra, ",\"bytes\":%llu", (unsigned long long)r.bytes);
        gpu("memset", r, extra);
        break;
    }
    case CUPTI_ACTIVITY_KIND_DRIVER:
    case CUPTI_ACTIVITY_KIND_RUNTIME: {
        const auto& r = *reinterpret_cast<const CUpti_ActivityAPI*>(activity);
        bool driver = activity->kind == CUPTI_ACTIVITY_KIND_DRIVER;
        const char* name = nullptr;
        if (cuptiGetCallbackName(driver ? CUPTI_CB_DOMAIN_DRIVER_API : CUPTI_CB_DOMAIN_RUNTIME_API,
                                 r.cbid, &name) != CUPTI_SUCCESS) name = nullptr;
        char quoted[257];
        symbol_json(quoted, name);
        if (!r.start || !r.end || r.end < r.start) ++capture->incomplete;
        emit_locked(true, "{\"kind\":\"%s\",\"start_ns\":%llu,\"end_ns\":%llu,"
                          "\"api_pid\":%u,\"tid\":%u,\"correlation\":%u,\"cbid\":%u,\"result\":%u,\"name\":%s}\n",
                    driver ? "driver" : "runtime", (unsigned long long)r.start, (unsigned long long)r.end,
                    r.processId, r.threadId, r.correlationId, r.cbid, r.returnValue, quoted);
        break;
    }
    default:
        ++capture->unknown;
    }
}

void CUPTIAPI complete_buffer(CUcontext context, uint32_t stream, uint8_t* buffer,
                              size_t, size_t valid) {
    auto& c = *capture;
    {
        std::lock_guard<std::mutex> lock(c.output);
        if (c.fd >= 0) {
            CUpti_Activity* activity = nullptr;
            if (buffer && valid) {
                CUptiResult status;
                while ((status = cuptiActivityGetNextRecord(buffer, valid, &activity)) == CUPTI_SUCCESS) {
                    if (c.capped || c.io_failed) ++c.discarded;
                    else record(activity);
                }
                if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) ++c.read_errors;
            }
            size_t dropped = 0;
            if (cuptiActivityGetNumDroppedRecords(context, stream, &dropped) == CUPTI_SUCCESS)
                c.dropped += dropped;
            else
                ++c.drop_errors;
        }
    }
    if (buffer) {
        auto index = (reinterpret_cast<uintptr_t>(buffer) -
                      reinterpret_cast<uintptr_t>(c.buffers)) / buffer_size;
        c.used.fetch_and(~(1u << index));
    }
}

bool marker(const char* name) {
    struct stat status{};
    return fstatat(capture->dir, name, &status, AT_SYMLINK_NOFOLLOW) == 0 &&
           S_ISREG(status.st_mode) && status.st_size == 0 && status.st_uid == geteuid();
}

bool clock_anchor(const char* point) {
    auto& c = *capture;
    uint64_t cupti = 0, lo = 0, hi = 0, utc = 0, utc_lo = 0, utc_hi = 0;
    uint64_t best = UINT64_MAX;
    // Choose the tightest bracket to bound scheduler jitter on a busy host.
    for (int sample = 0; sample < 7; ++sample) {
        uint64_t first = nanos(CLOCK_MONOTONIC), stamp = 0;
        if (cuptiGetTimestamp(&stamp) != CUPTI_SUCCESS) continue;
        uint64_t last = nanos(CLOCK_MONOTONIC);
        uint64_t wall_first = nanos(CLOCK_MONOTONIC);
        uint64_t wall = nanos(CLOCK_REALTIME);
        uint64_t wall_last = nanos(CLOCK_MONOTONIC);
        if (first && last >= first && stamp && wall_first && wall_last >= wall_first && wall &&
            last - first + wall_last - wall_first < best) {
            best = last - first + wall_last - wall_first;
            cupti = stamp;
            lo = first;
            hi = last;
            utc = wall;
            utc_lo = wall_first;
            utc_hi = wall_last;
        }
    }
    std::lock_guard<std::mutex> lock(c.output);
    emit_locked(false, "{\"kind\":\"clock\",\"point\":\"%s\",\"cupti_ns\":%llu,"
                       "\"mono_before_ns\":%llu,\"mono_after_ns\":%llu,\"utc_ns\":%llu,"
                       "\"utc_mono_before_ns\":%llu,\"utc_mono_after_ns\":%llu}\n",
                point, (unsigned long long)cupti, (unsigned long long)lo, (unsigned long long)hi,
                (unsigned long long)utc, (unsigned long long)utc_lo, (unsigned long long)utc_hi);
    return best != UINT64_MAX && !c.io_failed;
}

void finish(const char* reason, bool registered) {
    auto& c = *capture;
    size_t pending = 0;
    bool drop_ok = !registered || cuptiActivityGetNumDroppedRecords(nullptr, 0, &pending) == CUPTI_SUCCESS;
    std::lock_guard<std::mutex> lock(c.output);
    c.dropped += pending;
    if (!drop_ok) ++c.drop_errors;
    emit_locked(false, "{\"kind\":\"footer\",\"reason\":\"%s\",\"activity_records\":%zu,"
                       "\"cupti_dropped\":%llu,\"buffer_exhaustion\":%llu,\"discarded\":%llu,"
                       "\"incomplete\":%llu,\"unknown_kinds\":%llu,\"read_errors\":%llu,"
                       "\"drop_query_errors\":%llu,\"flush_errors\":%llu,\"disable_errors\":%llu,"
                       "\"outstanding_buffers\":%u,\"capped\":%s}\n",
                reason, c.records, (unsigned long long)c.dropped, (unsigned long long)c.buffer_misses.load(),
                (unsigned long long)c.discarded, (unsigned long long)c.incomplete, (unsigned long long)c.unknown,
                (unsigned long long)c.read_errors, (unsigned long long)c.drop_errors,
                (unsigned long long)c.flush_errors, (unsigned long long)c.disable_errors,
                unsigned(__builtin_popcount(c.used.load())), c.capped ? "true" : "false");
    if (c.io_failed) std::fprintf(stderr, "sfnx CUDA capture: incomplete output for pid %d\n", c.pid);
    close(c.fd);
    c.fd = -1;
    close(c.dir);
    c.dir = -1;
}

void collect() {
    auto& c = *capture;
    const auto arm_deadline = Clock::now() + std::chrono::milliseconds(arm_ms);
    while (!marker(c.start_marker)) {
        if (marker(c.stop_marker) || Clock::now() >= arm_deadline) {
            finish("disarmed", false);
            return;
        }
        std::this_thread::sleep_for(20ms);
    }
    if (marker(c.stop_marker)) {
        finish("disarmed", false);
        return;
    }
    CUptiResult status = cuptiActivityRegisterCallbacks(request_buffer, complete_buffer);
    if (status != CUPTI_SUCCESS) {
        emit_locked(false, "{\"kind\":\"setup_error\",\"call\":\"register\",\"status\":%d}\n", status);
        finish("setup_error", false);
        return;
    }
    bool enabled[sizeof kinds / sizeof *kinds]{};
    bool all_enabled = true;
    for (size_t i = 0; i < sizeof kinds / sizeof *kinds; ++i) {
        status = cuptiActivityEnable(kinds[i].id);
        enabled[i] = status == CUPTI_SUCCESS;
        all_enabled &= enabled[i];
        std::lock_guard<std::mutex> lock(c.output);
        emit_locked(false, "{\"kind\":\"activity_status\",\"activity\":\"%s\",\"status\":%d}\n",
                    kinds[i].name, status);
    }
    const char* reason = "setup_error";
    if (all_enabled && clock_anchor("start")) {
        reason = "duration";
        const auto deadline = Clock::now() + std::chrono::milliseconds(c.duration_ms);
        auto next_anchor = Clock::now() + 500ms;
        while (!c.capped && !c.io_failed && !marker(c.stop_marker) && Clock::now() < deadline) {
            if (Clock::now() >= next_anchor) {
                if (!clock_anchor("sample")) {
                    reason = "clock_error";
                    break;
                }
                next_anchor = Clock::now() + 500ms;
            }
            std::this_thread::sleep_for(10ms);
        }
        if (c.capped) reason = "byte_limit";
        else if (c.io_failed) reason = "io_error";
        else if (marker(c.stop_marker) && std::strcmp(reason, "clock_error") != 0) reason = "stop";
        if (!clock_anchor("stop")) reason = "clock_error";
    }
    for (size_t i = sizeof kinds / sizeof *kinds; i > 0; --i) {
        if (enabled[i - 1] && cuptiActivityDisable(kinds[i - 1].id) != CUPTI_SUCCESS) ++c.disable_errors;
    }
    if (cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) != CUPTI_SUCCESS) ++c.flush_errors;
    finish(c.capped ? "byte_limit" : reason, true);
}

bool set_limit(CUpti_ActivityAttribute attribute, size_t value, const char* name) {
    size_t size = sizeof value;
    auto status = cuptiActivitySetAttribute(attribute, &size, &value);
    emit_locked(false, "{\"kind\":\"buffer_limit\",\"attribute\":\"%s\",\"value\":%zu,\"status\":%d}\n",
                name, value, status);
    return status == CUPTI_SUCCESS;
}

uint64_t process_start_ticks() {
    std::FILE* stat = std::fopen("/proc/self/stat", "r");
    if (!stat) return 0;
    char row[4096];
    bool read = std::fgets(row, sizeof row, stat) != nullptr;
    std::fclose(stat);
    if (!read) return 0;
    char* field = std::strrchr(row, ')');
    if (!field) return 0;
    // The command name can contain spaces and parentheses. Count from field three (state).
    for (int index = 3; index <= 22; ++index) {
        field = std::strchr(field, ' ');
        if (!field) return 0;
        ++field;
    }
    return std::strtoull(field, nullptr, 10);
}

int arm() {
    const char* directory = std::getenv("SFNX_CUDA_TRACE_DIR");
    const char* duration = std::getenv("SFNX_CUDA_TRACE_MS");
    if (!directory || directory[0] != '/') return 0;
    char* end = nullptr;
    long ms = duration ? std::strtol(duration, &end, 10) : 6000;
    if ((duration && *end) || ms <= 0 || ms > max_ms) return 0;
    int dir = open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dir < 0) return 0;
    int pid = getpid();
    char filename[64];
    std::snprintf(filename, sizeof filename, "cuda.%d.jsonl", pid);
    int fd = openat(dir, filename, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) {
        close(dir);
        return 0;
    }
    try {
        capture = new Recorder;
    } catch (...) {
        close(fd);
        close(dir);
        return 0;
    }
    auto& c = *capture;
    c.dir = dir;
    c.fd = fd;
    c.pid = pid;
    c.duration_ms = static_cast<int>(ms);
    std::snprintf(c.start_marker, sizeof c.start_marker, "start.%d", pid);
    std::snprintf(c.stop_marker, sizeof c.stop_marker, "stop.%d", pid);
    uint32_t version = 0;
    CUptiResult status = cuptiGetVersion(&version);
    uint64_t start_ticks = process_start_ticks();
    emit_locked(false, "{\"kind\":\"header\",\"schema\":1,\"pid\":%d,\"start_ticks\":%llu,\"source\":\"%s\","
                       "\"cupti_header_api\":%u,\"cupti_runtime_api\":%u,\"max_ms\":%d,"
                       "\"file_limit_bytes\":%zu,\"client_buffer_bytes\":%zu,\"client_buffer_count\":%u,"
                       "\"cuda_graph_mode\":\"node_activity\",\"graph_id_scope\":\"native_process\"}\n",
                pid, (unsigned long long)start_ticks, SFNX_TRACE_SOURCE, CUPTI_API_VERSION, version, c.duration_ms,
                file_limit, buffer_size, buffer_count);
    if (!start_ticks || status != CUPTI_SUCCESS || version != CUPTI_API_VERSION ||
        !set_limit(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE, device_buffer_size, "device_bytes") ||
        !set_limit(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_PRE_ALLOCATE_VALUE, device_buffer_preallocate, "device_preallocate") ||
        !set_limit(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_POOL_LIMIT, device_buffer_pool, "device_pool_limit") ||
        marker(c.start_marker) || marker(c.stop_marker) || c.io_failed) {
        finish("setup_error", false);
        return 0;
    }
    emit_locked(false, "{\"kind\":\"armed\",\"unix_ns\":%llu}\n",
                (unsigned long long)nanos(CLOCK_REALTIME));
    try {
        std::thread(collect).detach();
    } catch (...) {
        finish("setup_error", false);
        return 0;
    }
    return 1;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int InitializeInjection() {
    std::call_once(initialize_once, [] { injected = arm(); });
    return injected;
}
