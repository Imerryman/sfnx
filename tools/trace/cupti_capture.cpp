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

#include <dirent.h>
#include <fcntl.h>
#include <sys/random.h>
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
#ifdef SFNX_TRACE_TEST_CAP
constexpr size_t footer_reserve = 4096;
constexpr auto arm_wait = std::chrono::milliseconds(350);
constexpr auto flush_wait = std::chrono::milliseconds(120);
constexpr auto writer_wait = std::chrono::milliseconds(400);
#else
constexpr size_t footer_reserve = 32768;
constexpr auto arm_wait = std::chrono::minutes(15);
constexpr auto flush_wait = std::chrono::seconds(2);
constexpr auto writer_wait = std::chrono::seconds(2);
#endif
static_assert(file_limit > 2 * footer_reserve);
constexpr int max_ms = 15000;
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

constexpr unsigned queue_limit = 8;
constexpr unsigned note_limit = 48;

struct Recorder {
    // A slot belongs to CUPTI from request through completion, then to the writer
    // until decoding and output finish. Publishing ready transfers that ownership.
    alignas(64) uint8_t buffers[buffer_count][buffer_size];
    size_t valid[buffer_count]{};
    std::atomic<uint32_t> used{0}, ready{0};
    std::atomic<unsigned> queued{0};
    std::atomic<uint64_t> buffer_misses{0}, queue_losses{0}, queue_loss_bytes{0};
    std::atomic<bool> accepting{true}, capped{false}, io_failed{false};
    // Single producer (arm, then collect) and single consumer (writer).
    char notes[note_limit][640]{};
    std::atomic<unsigned> published{0};
    uint64_t note_deadlines[note_limit]{};
    std::atomic<uint64_t> start_ack_ns{0};
    std::atomic<const char*> end_reason{nullptr};
    std::atomic<uint64_t> writer_done_ns{0}, flush_done_ns{0};
    std::atomic<uint64_t> dropped{0}, drop_errors{0}, flush_errors{0}, disable_errors{0};
    int dir = -1, fd = -1, pid = 0, duration_ms = 0;
    uint64_t start_ticks = 0;
    char filename[64], terminal[64], trace_id[33];
    const char* footer_reason = nullptr;
    bool writer_clean = false;
    Clock::time_point arm_deadline;
    // Writer-owned after it starts.
    size_t bytes = 0, records = 0;
    uint64_t discarded = 0, incomplete = 0, unknown = 0, read_errors = 0;
};

static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free);
// CUDA can call buffer callbacks during teardown. The library lives until process exit.
Recorder* capture = nullptr;
std::once_flag initialize_once;
int injected = 0;

uint64_t nanos(clockid_t clock) {
    timespec value{};
    if (clock_gettime(clock, &value) != 0) return 0;
    return uint64_t(value.tv_sec) * 1000000000 + value.tv_nsec;
}

__attribute__((format(printf, 1, 2)))
void note(const char* fmt, ...) {
    auto& c = *capture;
    unsigned i = c.published.load(std::memory_order_relaxed);
    if (i == note_limit) {
        c.io_failed = true;
        return;
    }
    va_list args;
    va_start(args, fmt);
    int size = std::vsnprintf(c.notes[i], sizeof c.notes[i], fmt, args);
    va_end(args);
    if (size < 0 || size_t(size) >= sizeof c.notes[i]) c.io_failed = true;
    else c.published.store(i + 1, std::memory_order_release);
}

bool write_line(const char* line, size_t length, bool activity, uint64_t deadline = 0) {
    auto& c = *capture;
    if (c.fd < 0 || c.io_failed) return false;
    if (activity && (c.capped || c.bytes + length > file_limit - footer_reserve)) {
        c.capped = true;
        ++c.discarded;
        return false;
    }
    if (c.bytes + length > file_limit) {
        c.io_failed = true;
        return false;
    }
    for (size_t offset = 0; offset < length;) {
        if (!offset && deadline && nanos(CLOCK_MONOTONIC) >= deadline) return false;
        ssize_t n = write(c.fd, line + offset, length - offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            c.io_failed = true;
            return false;
        }
        offset += n;
        c.bytes += n;
    }
    if (activity) ++c.records;
    return true;
}

__attribute__((format(printf, 2, 3)))
void emit(bool activity, const char* fmt, ...) {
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
    write_line(line, static_cast<size_t>(length), activity);
}

void CUPTIAPI request_buffer(uint8_t** buffer, size_t* size, size_t* max_records) {
    auto& c = *capture;
    *buffer = nullptr;
    *size = *max_records = 0;
    if (!c.accepting.load(std::memory_order_relaxed)) return;
    uint32_t occupied = c.used.load();
    for (unsigned attempt = 0; attempt < buffer_count && occupied != (1u << buffer_count) - 1; ++attempt) {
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
    emit(true, "{\"kind\":\"%s\",\"start_ns\":%llu,\"end_ns\":%llu,"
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
        emit(true, "{\"kind\":\"%s\",\"start_ns\":%llu,\"end_ns\":%llu,"
                          "\"api_pid\":%u,\"tid\":%u,\"correlation\":%u,\"cbid\":%u,\"result\":%u,\"name\":%s}\n",
                    driver ? "driver" : "runtime", (unsigned long long)r.start, (unsigned long long)r.end,
                    r.processId, r.threadId, r.correlationId, r.cbid, r.returnValue, quoted);
        break;
    }
    default:
        ++capture->unknown;
    }
}

void CUPTIAPI complete_buffer(CUcontext, uint32_t, uint8_t* buffer, size_t size, size_t valid) {
    if (!buffer) return;
    auto& c = *capture;
    auto index = (reinterpret_cast<uintptr_t>(buffer) -
                  reinterpret_cast<uintptr_t>(c.buffers)) / buffer_size;
    const uint32_t bit = 1u << index;
    if (valid && valid <= size && size == buffer_size && c.accepting.load(std::memory_order_relaxed)) {
        if (c.queued.fetch_add(1) < queue_limit) {
            c.valid[index] = valid;
            c.ready.fetch_or(bit, std::memory_order_release);
            return;
        }
        c.queued.fetch_sub(1);
    }
    if (valid) {
        ++c.queue_losses;
        c.queue_loss_bytes.fetch_add(valid);
    }
    c.used.fetch_and(~bit, std::memory_order_release);
}

void write_buffer(unsigned index) {
    auto& c = *capture;
    CUpti_Activity* activity = nullptr;
    CUptiResult status;
    while ((status = cuptiActivityGetNextRecord(c.buffers[index], c.valid[index], &activity)) == CUPTI_SUCCESS) {
        if (c.capped || c.io_failed) ++c.discarded;
        else record(activity);
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) ++c.read_errors;
    c.queued.fetch_sub(1);
    c.used.fetch_and(~(1u << index), std::memory_order_release);
}

enum class Marker { absent, valid, invalid };

Marker read_marker(const char* action) {
    auto& c = *capture;
    int fd = openat(c.dir, action, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT ? Marker::absent : Marker::invalid;
    char expected[128], actual[128];
    int length = std::snprintf(expected, sizeof expected, "SFNX-CUDA-TRACE/2 %s %d %llu\n",
                               action, c.pid, (unsigned long long)c.start_ticks);
    struct stat st{};
    bool regular = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
                   (st.st_mode & 07777) == 0600 && st.st_nlink == 1 && st.st_size == length;
    ssize_t got = regular ? read(fd, actual, sizeof actual) : -1;
    close(fd);
    return got == length && std::memcmp(actual, expected, length) == 0 ? Marker::valid : Marker::invalid;
}

bool known_entries(bool armed) {
    auto& c = *capture;
    int fd = openat(c.dir, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return false;
    DIR* dir = fdopendir(fd);
    if (!dir) {
        close(fd);
        return false;
    }
    bool valid = true;
    errno = 0;
    while (auto* entry = readdir(dir)) {
        const char* name = entry->d_name;
        if (!std::strcmp(name, ".") || !std::strcmp(name, "..") || !std::strcmp(name, c.filename) ||
            (armed && (!std::strcmp(name, "start") || !std::strcmp(name, "stop")))) continue;
        valid = false;
        break;
    }
    valid = valid && errno == 0;
    closedir(dir);
    return valid;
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
    note("{\"kind\":\"clock\",\"point\":\"%s\",\"cupti_ns\":%llu,"
                       "\"mono_before_ns\":%llu,\"mono_after_ns\":%llu,\"utc_ns\":%llu,"
                       "\"utc_mono_before_ns\":%llu,\"utc_mono_after_ns\":%llu}\n",
                point, (unsigned long long)cupti, (unsigned long long)lo, (unsigned long long)hi,
                (unsigned long long)utc, (unsigned long long)utc_lo, (unsigned long long)utc_hi);
    return best != UINT64_MAX && !c.io_failed;
}

// Keep the start clock observation distinct from authorization to dispatch. The
// writer checks the deadline again when its output actually reaches this note.
void write_start_ack(uint64_t deadline) {
    auto& c = *capture;
    uint64_t now = nanos(CLOCK_MONOTONIC);
    if (!now || now >= deadline || c.end_reason.load(std::memory_order_acquire)) return;
    char line[160];
    int length = std::snprintf(line, sizeof line,
                               "{\"kind\":\"start_ack\",\"published_mono_ns\":%llu,\"deadline_mono_ns\":%llu}\n",
                               (unsigned long long)now, (unsigned long long)deadline);
    if (length > 0 && size_t(length) < sizeof line && write_line(line, size_t(length), false, deadline) &&
        nanos(CLOCK_MONOTONIC) < deadline) c.start_ack_ns = now;
}

bool queue_start_ack(uint64_t deadline) {
    auto& c = *capture;
    unsigned i = c.published.load(std::memory_order_relaxed);
    if (i == note_limit) return false;
    if (nanos(CLOCK_MONOTONIC) >= deadline) return false;
    c.note_deadlines[i] = deadline;
    c.published.store(i + 1, std::memory_order_release);
    return true;
}

void writer_footer(const char* reason) {
    auto& c = *capture;
    bool normally_stopped = !std::strcmp(reason, "STOP") || !std::strcmp(reason, "DURATION");
    c.footer_reason = c.capped && normally_stopped ? "BYTE_LIMIT" : reason;
    unsigned outstanding = __builtin_popcount(c.used.load());
    emit(false, "{\"kind\":\"footer\",\"reason\":\"%s\",\"activity_records\":%zu,"
                "\"cupti_dropped\":%llu,\"buffer_exhaustion\":%llu,\"queue_dropped_buffers\":%llu,"
                "\"queue_dropped_bytes\":%llu,\"discarded\":%llu,\"incomplete\":%llu,"
                "\"unknown_kinds\":%llu,\"read_errors\":%llu,\"drop_query_errors\":%llu,"
                "\"flush_errors\":%llu,\"disable_errors\":%llu,\"outstanding_buffers\":%u,\"capped\":%s}\n",
         c.footer_reason, c.records, (unsigned long long)c.dropped.load(), (unsigned long long)c.buffer_misses.load(),
         (unsigned long long)c.queue_losses.load(), (unsigned long long)c.queue_loss_bytes.load(),
         (unsigned long long)c.discarded, (unsigned long long)c.incomplete, (unsigned long long)c.unknown,
         (unsigned long long)c.read_errors, (unsigned long long)c.drop_errors.load(),
         (unsigned long long)c.flush_errors.load(), (unsigned long long)c.disable_errors.load(),
         outstanding, c.capped ? "true" : "false");
    c.writer_clean = normally_stopped && !c.capped && !c.dropped && !c.buffer_misses && !c.queue_losses &&
                     !c.discarded && !c.incomplete && !c.unknown && !c.read_errors && !c.drop_errors &&
                     !c.flush_errors && !c.disable_errors && !outstanding;
    // Linux releases the descriptor even on close failure. A successful write
    // of the footer alone is never evidence of successful finalization.
    if (close(c.fd) != 0) c.io_failed = true;
    c.writer_done_ns.store(nanos(CLOCK_MONOTONIC), std::memory_order_release);
}

void writer() {
    auto& c = *capture;
    unsigned consumed = 0;
    for (;;) {
        const char* stop = c.end_reason.load(std::memory_order_acquire);
        unsigned published = c.published.load(std::memory_order_acquire);
        while (consumed < published) {
            if (c.note_deadlines[consumed]) write_start_ack(c.note_deadlines[consumed]);
            else emit(false, "%s", c.notes[consumed]);
            ++consumed;
        }
        uint32_t ready = c.ready.exchange(0, std::memory_order_acquire);
        if (ready) {
            while (ready) {
                unsigned index = __builtin_ctz(ready);
                ready &= ready - 1;
                write_buffer(index);
            }
        } else if (stop) {
            writer_footer(stop);
            return;
        } else {
            std::this_thread::sleep_for(2ms);
        }
    }
}

void terminal_ack(const char* status, const char* reason, bool closed) {
    auto& c = *capture;
    // Publish a fully written, closed receipt once. On an I/O failure the
    // outer controller sees no terminal acknowledgement and marks it partial.
    constexpr const char* temporary = ".terminal.tmp";
    int fd = openat(c.dir, temporary, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return;
    char bytes[32] = "null";
    if (closed) std::snprintf(bytes, sizeof bytes, "%zu", c.bytes);
    char line[640];
    int length = std::snprintf(line, sizeof line,
                               "{\"schema\":3,\"status\":\"%s\",\"reason\":\"%s\",\"pid\":%d,"
                               "\"start_ticks\":%llu,\"source\":\"%s\",\"trace_id\":\"%s\","
                               "\"trace_file\":\"%s\",\"trace_bytes\":%s}\n",
                               status, reason, c.pid, (unsigned long long)c.start_ticks, SFNX_TRACE_SOURCE,
                               c.trace_id, c.filename, bytes);
    int offset = 0;
    while (length > 0 && size_t(length) < sizeof line && offset < length) {
        ssize_t n = write(fd, line + offset, length - offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        offset += n;
    }
    if (close(fd) == 0 && length > 0 && offset == length &&
        linkat(c.dir, temporary, c.dir, c.terminal, 0) != 0)
        std::fprintf(stderr, "sfnx CUDA capture: could not publish terminal receipt for pid %d\n", c.pid);
    unlinkat(c.dir, temporary, 0);
}

void finish(const char* reason) {
    auto& c = *capture;
    c.accepting = false;
    c.end_reason.store(reason, std::memory_order_release);
    uint64_t deadline = nanos(CLOCK_MONOTONIC) + std::chrono::duration_cast<std::chrono::nanoseconds>(writer_wait).count();
    while (!c.writer_done_ns && nanos(CLOCK_MONOTONIC) < deadline) std::this_thread::sleep_for(5ms);
    uint64_t done = c.writer_done_ns.load(std::memory_order_acquire);
    if (!done || done > deadline) terminal_ack("PARTIAL", "WRITER_TIMEOUT", false);
    else if (c.io_failed) terminal_ack("PARTIAL", "IO_ERROR", false);
    else terminal_ack(c.writer_clean ? "FINALIZED" : "PARTIAL", c.footer_reason, true);
    close(c.dir);
}

struct Enabled {
    bool active[sizeof kinds / sizeof *kinds]{};
};

void flush(Enabled enabled) {
    auto& c = *capture;
    for (size_t i = sizeof kinds / sizeof *kinds; i > 0; --i) {
        if (enabled.active[i - 1] && cuptiActivityDisable(kinds[i - 1].id) != CUPTI_SUCCESS) ++c.disable_errors;
    }
    if (cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) != CUPTI_SUCCESS) ++c.flush_errors;
    // CUPTI 12.9 delivers global activity buffers. The query resets its global drop counter.
    size_t pending = 0;
    if (cuptiActivityGetNumDroppedRecords(nullptr, 0, &pending) == CUPTI_SUCCESS) c.dropped += pending;
    else ++c.drop_errors;
    c.flush_done_ns.store(nanos(CLOCK_MONOTONIC), std::memory_order_release);
}

void collect() {
    auto& c = *capture;
    for (;;) {
        if (Clock::now() >= c.arm_deadline) return finish("ARM_TIMEOUT");
        Marker start = read_marker("start"), stop = read_marker("stop");
        if (Clock::now() >= c.arm_deadline) return finish("ARM_TIMEOUT");
        if (!known_entries(true) || start == Marker::invalid || stop != Marker::absent)
            return finish("INVALID_MARKER");
        if (Clock::now() >= c.arm_deadline) return finish("ARM_TIMEOUT");
        if (start == Marker::valid) break;
        std::this_thread::sleep_for(10ms);
    }
    CUptiResult status = cuptiActivityRegisterCallbacks(request_buffer, complete_buffer);
    if (status != CUPTI_SUCCESS) {
        note("{\"kind\":\"setup_error\",\"call\":\"register\",\"status\":%d}\n", status);
        return finish("SETUP_FAILED");
    }
    if (Clock::now() >= c.arm_deadline) return finish("ARM_TIMEOUT");
    Enabled enabled;
    uint64_t first_enable = nanos(CLOCK_MONOTONIC);
    uint64_t deadline = first_enable + uint64_t(c.duration_ms) * 1000000;
    const char* reason = "DURATION";
    bool all_enabled = true;
    for (size_t i = 0; i < sizeof kinds / sizeof *kinds; ++i) {
        if (nanos(CLOCK_MONOTONIC) >= deadline) {
            all_enabled = false;
            reason = "ENABLE_DEADLINE";
            break;
        }
        status = cuptiActivityEnable(kinds[i].id);
        enabled.active[i] = status == CUPTI_SUCCESS;
        if (!enabled.active[i]) {
            all_enabled = false;
            reason = "SETUP_FAILED";
        }
        note("{\"kind\":\"activity_status\",\"activity\":\"%s\",\"status\":%d}\n", kinds[i].name, status);
    }
    note("{\"kind\":\"budget\",\"first_enable_mono_ns\":%llu,\"deadline_mono_ns\":%llu}\n",
         (unsigned long long)first_enable, (unsigned long long)deadline);
    if (all_enabled && nanos(CLOCK_MONOTONIC) >= deadline) reason = "ENABLE_DEADLINE";
    else if (all_enabled && !clock_anchor("start")) reason = "CLOCK_ERROR";
    else if (all_enabled && !queue_start_ack(deadline)) reason = "CAPTURE_TIMEOUT";
    else if (all_enabled) {
        uint64_t next_anchor = nanos(CLOCK_MONOTONIC) + 500000000;
        while (!c.capped && !c.io_failed && nanos(CLOCK_MONOTONIC) < deadline) {
            Marker stop = read_marker("stop");
            bool valid = known_entries(true) && read_marker("start") == Marker::valid && stop != Marker::invalid;
            if (nanos(CLOCK_MONOTONIC) >= deadline) break;
            if (!valid) {
                reason = "INVALID_MARKER";
                break;
            }
            if (stop == Marker::valid) {
                reason = "STOP";
                break;
            }
            if (nanos(CLOCK_MONOTONIC) >= next_anchor) {
                if (!clock_anchor("sample")) {
                    reason = "CLOCK_ERROR";
                    break;
                }
                next_anchor = nanos(CLOCK_MONOTONIC) + 500000000;
            }
            std::this_thread::sleep_for(5ms);
        }
        if (!c.start_ack_ns && !std::strcmp(reason, "DURATION")) reason = "CAPTURE_TIMEOUT";
        if (c.capped) reason = "BYTE_LIMIT";
        if (c.io_failed) reason = "IO_ERROR";
        if (!clock_anchor("stop")) reason = "CLOCK_ERROR";
    }
    uint64_t expires = nanos(CLOCK_MONOTONIC) + std::chrono::duration_cast<std::chrono::nanoseconds>(flush_wait).count();
    try {
        std::thread(flush, enabled).detach();
    } catch (...) {
        return finish("FLUSH_WORKER_FAILED");
    }
    while (!c.flush_done_ns && nanos(CLOCK_MONOTONIC) < expires) std::this_thread::sleep_for(5ms);
    uint64_t done = c.flush_done_ns.load(std::memory_order_acquire);
    if (!done || done > expires) {
        return finish("FLUSH_TIMEOUT");
    }
    finish(reason);
}

bool set_limit(CUpti_ActivityAttribute attribute, size_t value, const char* name) {
    size_t size = sizeof value;
    auto status = cuptiActivitySetAttribute(attribute, &size, &value);
    note("{\"kind\":\"buffer_limit\",\"attribute\":\"%s\",\"value\":%zu,\"status\":%d}\n",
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

uint64_t CUPTIAPI trace_timestamp() { return nanos(CLOCK_MONOTONIC); }

int private_directory(const char* path) {
    if (!path || path[0] != '/' || std::strlen(path) >= 4096) return -1;
    char copy[4096];
    std::strcpy(copy, path);
    int fd = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    char* save = nullptr;
    for (char* part = strtok_r(copy, "/", &save); fd >= 0 && part; part = strtok_r(nullptr, "/", &save)) {
        int child = (std::strcmp(part, ".") && std::strcmp(part, "..")) ?
                    openat(fd, part, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC) : -1;
        close(fd);
        fd = child;
    }
    struct stat st{};
    if (fd >= 0 && (fstat(fd, &st) != 0 || st.st_uid != geteuid() || (st.st_mode & 07777) != 0700)) {
        close(fd);
        return -1;
    }
    return fd;
}

bool native_executable() {
    char path[4096];
    ssize_t size = readlink("/proc/self/exe", path, sizeof path - 1);
    if (size <= 0 || size >= ssize_t(sizeof path - 1)) return false;
    path[size] = 0;
#ifdef SFNX_TRACE_TEST_CAP
    return std::strcmp(std::strrchr(path, '/'), "/mock-capture") == 0;
#else
    return std::strcmp(std::strrchr(path, '/'), "/sfnx") == 0;
#endif
}

int arm() {
    if (!native_executable()) return 0;
    const char* duration = std::getenv("SFNX_CUDA_TRACE_MS");
    char* end = nullptr;
    long ms = duration ? std::strtol(duration, &end, 10) : 6000;
    if ((duration && *end) || ms <= 0 || ms > max_ms) return 0;
    uint64_t start_ticks = process_start_ticks();
    if (!start_ticks) return 0;
    int dir = private_directory(std::getenv("SFNX_CUDA_TRACE_DIR"));
    if (dir < 0) return 0;
    try {
        capture = new Recorder;
    } catch (...) {
        close(dir);
        return 0;
    }
    auto& c = *capture;
    c.dir = dir;
    c.pid = getpid();
    c.start_ticks = start_ticks;
    c.duration_ms = static_cast<int>(ms);
    std::snprintf(c.filename, sizeof c.filename, "cuda.%d.jsonl", c.pid);
    std::snprintf(c.terminal, sizeof c.terminal, "terminal.%d.json", c.pid);
    unsigned char random[16];
    if (getrandom(random, sizeof random, GRND_NONBLOCK) != static_cast<ssize_t>(sizeof random)) {
        close(dir);
        return 0;
    }
    for (unsigned i = 0; i < sizeof random; ++i) std::snprintf(c.trace_id + 2 * i, 3, "%02x", unsigned(random[i]));
    c.fd = openat(dir, c.filename, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (c.fd < 0) {
        close(dir);
        return 0;
    }
    uint32_t version = 0;
    CUptiResult status = cuptiGetVersion(&version);
    note("{\"kind\":\"header\",\"schema\":3,\"pid\":%d,\"start_ticks\":%llu,\"source\":\"%s\",\"trace_id\":\"%s\","
         "\"cupti_header_api\":%u,\"cupti_runtime_api\":%u,\"max_ms\":%d,\"file_limit_bytes\":%zu,"
         "\"client_buffer_bytes\":%zu,\"client_buffer_count\":%u,\"queue_limit\":%u,"
         "\"timestamp_clock\":\"CLOCK_MONOTONIC\",\"timestamp_unit\":\"ns\",\"tid_type\":\"linux_gettid\","
         "\"cuda_graph_mode\":\"node_activity\",\"graph_id_scope\":\"native_process\"}\n",
         c.pid, (unsigned long long)start_ticks, SFNX_TRACE_SOURCE, c.trace_id, CUPTI_API_VERSION, version,
         c.duration_ms, file_limit, buffer_size, buffer_count, queue_limit);
    bool clean = known_entries(false);
    auto timestamp_status = cuptiActivityRegisterTimestampCallback(trace_timestamp);
    auto tid_status = cuptiSetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM);
    CUpti_ActivityThreadIdType tid = CUPTI_ACTIVITY_THREAD_ID_TYPE_DEFAULT;
    auto read_tid_status = cuptiGetThreadIdType(&tid);
    note("{\"kind\":\"clock_setup\",\"timestamp_status\":%d,\"tid_status\":%d,"
         "\"read_tid_status\":%d,\"tid_type\":%d}\n", timestamp_status, tid_status, read_tid_status, tid);
    bool configured = status == CUPTI_SUCCESS && version == CUPTI_API_VERSION &&
        timestamp_status == CUPTI_SUCCESS && tid_status == CUPTI_SUCCESS &&
        read_tid_status == CUPTI_SUCCESS && tid == CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM &&
        set_limit(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE, device_buffer_size, "device_bytes") &&
        set_limit(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_PRE_ALLOCATE_VALUE, device_buffer_preallocate, "device_preallocate") &&
        set_limit(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_POOL_LIMIT, device_buffer_pool, "device_pool_limit");
    try {
        std::thread(writer).detach();
    } catch (...) {
        close(c.fd);
        terminal_ack("PARTIAL", "SETUP_FAILED", false);
        close(c.dir);
        return 0;
    }
    if (!clean || !configured || c.io_failed) {
        finish(clean ? "SETUP_FAILED" : "INVALID_MARKER");
        return 0;
    }
    c.arm_deadline = Clock::now() + arm_wait;
    note("{\"kind\":\"armed\",\"unix_ns\":%llu}\n", (unsigned long long)nanos(CLOCK_REALTIME));
    try {
        std::thread(collect).detach();
    } catch (...) {
        finish("SETUP_FAILED");
        return 0;
    }
    return 1;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int InitializeInjection() {
    std::call_once(initialize_once, [] { injected = arm(); });
    return injected;
}
