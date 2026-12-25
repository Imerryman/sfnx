// The two processes' shared file (FNX_PIPE_SHM; ds41 WP5b, pipe.hpp): its header, the command ring the first stage's
// process writes and the last stage's process reads, the result ring back, then the regions of the hand-off links (the
// windows' and the prompt chunks' rows and flags, which the cards of both processes read and write in place: each
// process registers the whole file with CUDA, page-locked and mapped). Host-side only, so tools/pipe_chan_test.cpp runs
// it between two processes without cards.
//
// The first stage's process makes the file once (its first engine; FNX_PIPE_ID names the pair), lays it out and writes
// the magic last; the last stage's process waits for the magic and its pair's id. Commands carry the first's engine
// calls in its order, each numbered from 1; a command that answers (a window's tokens, top_tokens, logits, a draft, an
// engine made) gets its result record. Each engine the first process makes starts with PK_ENGINE (its settings; the
// last makes its own engine with them and answers PK_READY) and ends with PK_END, so one pair of processes serves engine
// after engine (fnx_run's runs). Either process that stops on an error says why in the header and sets the abort word:
// from then on every wait of both throws with that reason, whatever is ready for it. A wait throws as well when the other
// process has ended (its pid), and when what it waits for does not come in limit_s: a process can hang without ending. The
// last's wait for its next command alone has no limit.
#pragma once

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fnx {

constexpr uint64_t PIPE_SHM_MAGIC = 0x3270'6970'786e'6673ull;   // "sfnxpip2", little-endian
constexpr uint32_t PIPE_SHM_VERSION = 6;

// the command and result kinds (tools/sfnx_stage.cpp carries the commands out)
enum PipeKind : uint32_t {
    PK_PAD = 0,        // the ring's end: the next record is at its start
    PK_ADD_LANE = 1,   // add_lane()
    PK_USE_LANE,       // use_lane(i)
    PK_RESET,          // reset()
    PK_WINDOW,         // a window: kind (0 verify, 1 step, 2 rows), its hand-off number, lanes, counts, tokens -> PK_TOKENS
    PK_COMMIT,         // commit(n), and the pages the lane then holds (-1: the first runs its next window already; version 5)
    PK_COMMIT_ROWS,    // commit_rows(keep)
    PK_DRAFT,          // draft(...) -> PK_DRAFTED
    PK_TOP,            // top_tokens(T, penalties) -> PK_TOPS
    PK_LOGITS,         // last_logits(T) -> PK_FLOATS
    PK_PREFILL,        // one pass of a prompt (prompt_passes.hpp): its tokens in the first's chunks, the rows from the prompt link
    PK_SAVE,           // save_state(kv) kept under an id
    PK_LOAD,           // load_state(the id's)
    PK_DROP,           // the id's state freed
    PK_IMAGES,         // set_images(the images' cells, no rows)
    PK_WARM,           // warm_graphs()
    PK_STOP,           // the first stage's process is done: exit
    PK_ENGINE,         // an engine: max_ctx, lanes, the first's last layer + 1, its prompt chunk rows -> PK_READY
    PK_END,            // that engine is gone
    PK_RECLAIM,        // arena_reclaim(hold_s): the last lends its own experts, by the same lanes' pages (version 3)
    PK_DRAFT_LANES,    // draft_lanes(...) -> PK_DRAFTED_LANES (version 4)
    PK_PAGES,          // pages_told(n): a prompt read is over, or stopped: the pages the lane holds (version 5)
    // results
    PK_TOKENS = 64,
    PK_DRAFTED,
    PK_TOPS,
    PK_FLOATS,
    PK_READY = 68,     // preserve the original result ordinal
    PK_SAVED = 69,     // save_state: the last process's byte count (version 2)
    PK_DRAFTED_LANES = 70,
};

// a message's payload: 32-bit words (ints, and floats by their bits)
struct PipeMsg {
    std::vector<int32_t> w;
    size_t rd = 0;
    void put(int32_t v) { w.push_back(v); }
    void put_u64(uint64_t v) {
        w.push_back((int32_t) (uint32_t) v);
        w.push_back((int32_t) (uint32_t) (v >> 32));
    }
    void put_f(float f) {
        int32_t v;
        std::memcpy(&v, &f, 4);
        w.push_back(v);
    }
    void put_list(const std::vector<int>& v) {
        w.push_back((int32_t) v.size());
        w.insert(w.end(), v.begin(), v.end());
    }
    void put_floats(const std::vector<float>& v) {
        w.push_back((int32_t) v.size());
        const size_t at = w.size();
        w.resize(at + v.size());
        if (!v.empty()) std::memcpy(&w[at], v.data(), v.size() * 4);
    }
    int32_t get() {
        if (rd >= w.size()) throw std::runtime_error("pipe: a message shorter than its kind");
        return w[rd++];
    }
    uint64_t get_u64() {
        const uint64_t lo = (uint32_t) get(), hi = (uint32_t) get();
        return lo | (hi << 32);
    }
    float get_f() {
        const int32_t v = get();
        float f;
        std::memcpy(&f, &v, 4);
        return f;
    }
    std::vector<int> get_list() {
        const int32_t n = get();
        if (n < 0 || (size_t) n > w.size() - rd) throw std::runtime_error("pipe: a list longer than its message");
        std::vector<int> v(w.begin() + (long) rd, w.begin() + (long) rd + n);
        rd += (size_t) n;
        return v;
    }
    std::vector<float> get_floats() {
        const int32_t n = get();
        if (n < 0 || (size_t) n > w.size() - rd) throw std::runtime_error("pipe: a list longer than its message");
        std::vector<float> v((size_t) n);
        if (n) std::memcpy(v.data(), &w[rd], (size_t) n * 4);
        rd += (size_t) n;
        return v;
    }
    void done() const {
        if (rd != w.size()) throw std::runtime_error("pipe: a message longer than its kind");
    }
};

// A commit carries a counted list, just as the stage worker's get_list expects. At most MAXT lanes
// can share a window; the length word is in addition to their keep counts (draft rows included).
inline PipeMsg pipe_commit_rows(const std::vector<int>& keep) {
    PipeMsg m;
    m.put_list(keep);
    return m;
}

// One PK_PREFILL may cover only the rows supplied before the next progress callback.
// The serial stage worker must be free to handle that callback's decode window.
template <class Chunk> PipeMsg pipe_prefill_pass(const std::vector<Chunk>& chunks) {
    if (chunks.empty()) throw std::logic_error("pipe: empty prompt pass");
    PipeMsg m;
    m.put(chunks.back().after);
    int rows = 0;
    for (const auto& c : chunks) rows += (int) c.tokens.size();
    m.put(rows);
    for (const auto& c : chunks) m.w.insert(m.w.end(), c.tokens.begin(), c.tokens.end());
    // Keep the v2 counted pass plan: one chunk count followed by its chunk sizes.
    m.put(1 + (int) chunks.size());
    m.put((int) chunks.size());
    for (const auto& c : chunks) m.put((int) c.tokens.size());
    return m;
}

// A pass of a prompt on the first of two processes: run() reads it and sends its rows, progress() tells the caller, who
// may decode other lanes' windows there (or end the read by throwing), tell() hands the pass to the last stage. Told
// before the windows, the last stage reads the pass first and the first stage waits with them: the two take turns (a 73k
// prompt beside one decoding lane: 22.8 s, 16.0 alone). late: told after them, so they wait only for what the last
// stage still has of the pass before, which it read while this one ran. Either way the last stage is told every pass
// that ran, the one a read ends on included
template <class Tell, class Run, class Progress> void pipe_pass_told(bool late, Tell tell, Run run, Progress progress) {
    if (!late) tell();
    run();
    if (!late) return progress();
    try {
        progress();
    } catch (...) {
        tell();
        throw;
    }
    tell();
}

inline PipeMsg pipe_window(int kind, unsigned seq, const std::vector<int>& lanes, const std::vector<int>& counts,
                           const std::vector<int>& tokens) {
    PipeMsg m;
    m.put(kind), m.put((int) seq);
    m.put_list(lanes), m.put_list(counts), m.put_list(tokens);
    return m;
}

// what both processes' builds must agree on (each fills it from its own constants; the first's goes in the header)
struct PipeLayout {
    int32_t d = 0, maxt = 0, nl = 0, row_bytes = 0;      // compile-time: the row, the window, the layers
    int32_t win_slots = 0, win_senders = 0;               // the windows' link: slots, the first stage's cards
    int32_t pf_slots = 0, pf_rows = 0;                    // the prompt chunks' link: slots, rows a chunk at most
    int64_t cmd_bytes = 0, res_bytes = 0;
};

struct PipeHdr {
    uint64_t magic;        // written last by the first stage's process: the layout below is in place
    uint32_t version, hdr_bytes;
    uint64_t total;        // the file's bytes
    uint64_t id;           // FNX_PIPE_ID (or 0): a process attaches only to its own pair's file
    PipeLayout lay;
    uint64_t cmd_off, res_off, win_flags_off, win_rows_off, pf_flags_off, pf_rows_off;
    int32_t pid[2];        // each stage's process, once attached
    int32_t state[2];      // first: 1 = laid out; last: 1 = attached, 2 = stopped cleanly
    int32_t abort;         // nonzero: 1 + the stage whose process stopped on an error (err says why); minus that while it writes err
    char err[2048];
    alignas(64) uint64_t cmd_w;      // bytes written to the command ring (the first)
    alignas(64) uint64_t cmd_r;      // bytes read from it (the last)
    alignas(64) uint64_t res_w;      // (the last)
    alignas(64) uint64_t res_r;      // (the first)
    alignas(64) uint64_t win_read;   // the last window whose rows the last stage's cards have read (the link's slot reuse)
    alignas(64) uint64_t pf_read;    // the last prompt chunk whose rows they have read
    alignas(64) uint64_t done;       // the last command the last stage carried out
    alignas(64) int32_t watched[2];  // by each stage's process: 1 while it reads a prompt under its own watch (pass_watch.hpp). The other one's limit rests meanwhile
};

inline uint64_t pipe_ld(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void pipe_st(uint64_t* p, uint64_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline int32_t pipe_ld32(const int32_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void pipe_st32(int32_t* p, int32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

// a process's state by /proc: 'Z' or 'X' for one that has ended and that its parent has not reaped yet (kill(pid, 0) still finds it), 'T' or 't' for one that a signal or a debugger holds still. 0: there is none.
// '?': no /proc here
inline char pipe_state_of(int32_t pid) {
    if (::kill(pid, 0) != 0 && errno == ESRCH) return 0;
    char at[48], s[512];
    std::snprintf(at, sizeof at, "/proc/%d/stat", pid);
    const int fd = ::open(at, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return '?';
    const ssize_t n = ::read(fd, s, sizeof s - 1);
    ::close(fd);
    if (n <= 0) return '?';
    s[n] = 0;
    const char* p = std::strrchr(s, ')');   // the state follows the name, which may hold anything
    return p && p[1] == ' ' && p[2] ? p[2] : '?';
}
inline bool pipe_ended(int32_t pid) {
    const char s = pipe_state_of(pid);
    return !s || s == 'Z' || s == 'X';
}

class PipeChan {
public:
    static constexpr size_t ALIGN = 4096;
    PipeChan() = default;
    PipeChan(const PipeChan&) = delete;
    PipeChan& operator=(const PipeChan&) = delete;
    ~PipeChan() {
        if (base_) ::munmap(base_, bytes_);
    }

    // the file's bytes for a layout, and the regions' offsets
    static uint64_t layout_bytes(const PipeLayout& L, uint64_t* off = nullptr) {
        auto up = [](uint64_t x) { return (x + ALIGN - 1) / ALIGN * ALIGN; };
        uint64_t at = up(sizeof(PipeHdr));
        uint64_t o[6];
        o[0] = at, at = up(at + (uint64_t) L.cmd_bytes);
        o[1] = at, at = up(at + (uint64_t) L.res_bytes);
        o[2] = at, at = up(at + (uint64_t) L.win_slots * L.win_senders * 32 * 4);
        o[3] = at, at = up(at + (uint64_t) L.win_slots * L.maxt * L.row_bytes);
        o[4] = at, at = up(at + (uint64_t) L.pf_slots * L.win_senders * 32 * 4);
        o[5] = at, at = up(at + (uint64_t) L.pf_slots * L.pf_rows * L.row_bytes);
        if (off) std::memcpy(off, o, sizeof(o));
        return at;
    }

    // the first stage's process: the file made (or its pair's old one emptied), laid out, the magic written last
    void create(const std::string& path, const PipeLayout& L, uint64_t id) {
        if (L.cmd_bytes < 65536 || L.res_bytes < 65536 || L.cmd_bytes % 8 || L.res_bytes % 8 || L.win_slots < 1 || L.pf_slots < 1)
            throw std::runtime_error("pipe: a bad layout");
        uint64_t off[6];
        const uint64_t total = layout_bytes(L, off);
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0600);
        if (fd < 0) throw std::runtime_error("FNX_PIPE_SHM " + path + ": " + std::strerror(errno));
        // a fresh file: a reader attached to an old one sees its magic vanish (truncated to 0 first)
        if (::ftruncate(fd, 0) != 0 || ::ftruncate(fd, (off_t) total) != 0) {
            const int e = errno;
            ::close(fd);
            throw std::runtime_error("FNX_PIPE_SHM " + path + ": sizing it to " + std::to_string(total >> 20) + " MiB: " + std::strerror(e));
        }
        map(fd, total, path);
        PipeHdr* h = hdr();
        std::memset((void*) h, 0, sizeof(PipeHdr));
        h->version = PIPE_SHM_VERSION;
        h->hdr_bytes = (uint32_t) sizeof(PipeHdr);
        h->total = total;
        h->id = id;
        h->lay = L;
        h->cmd_off = off[0], h->res_off = off[1], h->win_flags_off = off[2], h->win_rows_off = off[3], h->pf_flags_off = off[4], h->pf_rows_off = off[5];
        h->pid[0] = (int32_t) ::getpid();
        me_ = 0;
        __atomic_store_n(&h->magic, PIPE_SHM_MAGIC, __ATOMIC_RELEASE);
        pipe_st32(&h->state[0], 1);
    }

    // the last stage's process: waits (up to timeout_s; the first's process alive) for its pair's laid-out file
    void attach(const std::string& path, uint64_t id, int timeout_s) {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            const int fd = ::open(path.c_str(), O_RDWR);
            if (fd >= 0) {
                struct stat st {};
                if (::fstat(fd, &st) == 0 && (size_t) st.st_size >= sizeof(PipeHdr)) {
                    void* m = ::mmap(nullptr, sizeof(PipeHdr), PROT_READ, MAP_SHARED, fd, 0);
                    if (m != MAP_FAILED) {
                        const PipeHdr* h = (const PipeHdr*) m;
                        const bool ok = __atomic_load_n(&h->magic, __ATOMIC_ACQUIRE) == PIPE_SHM_MAGIC && h->id == id &&
                                        h->version == PIPE_SHM_VERSION && (size_t) st.st_size >= h->total && h->total > 0;
                        const uint64_t total = ok ? h->total : 0;
                        const int32_t first = ok ? h->pid[0] : 0;
                        ::munmap(m, sizeof(PipeHdr));
                        if (ok && first > 0 && !pipe_ended(first)) {
                            map(fd, total, path);
                            me_ = 1;
                            hdr()->pid[1] = (int32_t) ::getpid();
                            pipe_st32(&hdr()->state[1], 1);
                            return;
                        }
                    }
                }
                ::close(fd);
            }
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(timeout_s))
                throw std::runtime_error("FNX_PIPE_SHM " + path + ": the first stage's process did not lay it out in " + std::to_string(timeout_s) +
                                         " s (FNX_PIPE_ID " + std::to_string(id) + ")");
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }

    PipeHdr* hdr() const { return (PipeHdr*) base_; }
    char* base() const { return base_; }
    uint64_t bytes() const { return bytes_; }
    int me() const { return me_; }

    // ---- stopping and liveness
    // the pair stops on an error of this process: the reason, for both (the first one wins)
    void fail(const std::string& why) {
        PipeHdr* h = hdr();
        if (!h) return;
        int32_t expect = 0;
        if (!__atomic_compare_exchange_n(&h->abort, &expect, -(1 + me_), false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return;
        std::strncpy(h->err, why.c_str(), sizeof(h->err) - 1);
        h->err[sizeof(h->err) - 1] = 0;
        pipe_st32(&h->abort, 1 + me_);   // the reason is whole
    }
    // throws when the pair was stopped, by either process: one that goes on after its own fail() (a destructor's) as well
    void check_stopped() const {
        const PipeHdr* h = hdr();
        int32_t a = pipe_ld32(&h->abort);
        if (!a) return;
        // its reason is on the way, a memory copy long; a second at most, for that process may have ended over it
        for (const auto t0 = std::chrono::steady_clock::now(); a < 0 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1);) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            a = pipe_ld32(&h->abort);
        }
        throw std::runtime_error("pipeline stage " + std::to_string(std::abs(a) - 1) + " stopped: " + (a > 0 ? h->err : "it did not get to say why"));
    }
    // and when the other process is gone. Whether it is held still
    bool check_peer() const {
        check_stopped();
        const int32_t pid = __atomic_load_n(&hdr()->pid[1 - me_], __ATOMIC_ACQUIRE);
        if (pid <= 0) return false;
        const char s = pipe_state_of(pid);
        if (!s || s == 'Z' || s == 'X') throw std::runtime_error("pipeline stage " + std::to_string(1 - me_) + "'s process " + std::to_string(pid) + " is gone");
        return s == 'T' || s == 't';
    }
    // until done(): a spin, then yielding the core for the first 50 ms (a window's answer comes within that: a sleep's
    // wake-up would add ~50 us to every round trip), then 20 us sleeps (an idle process); the other process checked every
    // ~20 ms; what: for the messages; at most timeout_s (0: limit_s). A pair that was stopped gives nothing, not what is
    // ready either: a process that hung and runs again must not carry out what was sent before the other gave up on it
    static constexpr double NO_LIMIT = -1.0;
    // longer than anything the other process does between two answers: a window's first capture, a state of tens of GB, experts read back from disk. FNX_PIPE_REPLY_S (PipeRemote).
    // It is for a process that does nothing and does not say so: it starts anew after a prompt's read there, which has a watch of its own that can say why (pass_watch.hpp). One that a signal or a debugger holds
    // still is waited for five times as long. And it does not run on while this process is held still itself: from one look to the next it counts a second at most
    double limit_s = 60;
    // Called over and over by a wait: the engine's other work (Engine::stage_idle), and so on its thread alone, the one that made this. Another thread, on which a saved state is freed and dropped, waits without it
    std::function<void()> idle;
    bool engines_thread() const { return std::this_thread::get_id() == own_; }
    // For the block of 26 December alone, once a process: whether whoever waits is the engine's own thread, or idle() would never run
    static void tell_idle(bool mine) {
        static std::atomic<int> said{0};
        const int bit = mine ? 1 : 2;
        if (!(said.load(std::memory_order_relaxed) & bit) && !(said.fetch_or(bit) & bit))
            std::fprintf(stderr, "fnx: pipe: a wait on %s\n", mine ? "the engine's own thread, which does its other work meanwhile" : "another thread, without the engine's other work");
    }
    template <typename F> void wait(F done, const char* what, double timeout_s = 0) const {
        if (timeout_s == 0) timeout_s = limit_s;
        const bool mine = engines_thread();
        const auto ready = [&] {
            if (!done()) return false;
            check_stopped();
            return true;
        };
        for (int i = 0; i < 4096; ++i) {
            if (ready()) return;
            if (idle) tell_idle(mine);
            if (mine && idle) idle();
            __builtin_ia32_pause();
        }
        const auto t0 = std::chrono::steady_clock::now();
        auto last = t0;
        double waited = 0;   // of the limit
        for (;;) {
            if (ready()) return;
            if (idle) tell_idle(mine);
            if (mine && idle) idle();
            const auto now = std::chrono::steady_clock::now();
            if (now - last > std::chrono::milliseconds(20)) {
                const double passed = std::min(1.0, std::chrono::duration<double>(now - last).count());
                last = now;
                try {
                    if (check_peer()) waited += passed / 5;
                    else waited = pipe_ld32(&hdr()->watched[1 - me_]) ? 0 : waited + passed;
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string(e.what()) + " (waiting for " + what + ")");
                }
                if (timeout_s > 0 && waited > timeout_s)
                    throw std::runtime_error(std::string("pipe: ") + std::to_string((int) timeout_s) + " s waiting for " + what);
            }
            if (now - t0 < std::chrono::milliseconds(50)) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    }

    // ---- the rings. post: the first's command (its number); next_cmd: the last's next one (blocks)
    // the first: whether a command of this size finds room now (one that no ring can hold is post()'s to refuse)
    bool has_room(const PipeMsg& m) const {
        const uint64_t ring = (uint64_t) hdr()->lay.cmd_bytes, need = rec_bytes(m), w = pipe_ld(&hdr()->cmd_w);
        return need > ring / 2 || w + pad_at(w, ring, need) + need - pipe_ld(&hdr()->cmd_r) <= ring;
    }
    uint64_t post(uint32_t kind, const PipeMsg& m) {
        // numbered once it is in the ring: one that found no room leaves no gap for the next
        put(hdr()->cmd_off, (uint64_t) hdr()->lay.cmd_bytes, &hdr()->cmd_w, &hdr()->cmd_r, kind, posted_ + 1, m, "room in the command ring");
        return ++posted_;
    }
    uint64_t posted() const { return posted_; }   // (any thread)
    void next_cmd(uint32_t& kind, uint64_t& num, PipeMsg& m) {
        take(hdr()->cmd_off, (uint64_t) hdr()->lay.cmd_bytes, &hdr()->cmd_w, &hdr()->cmd_r, kind, num, m, "the first stage's next call", NO_LIMIT);
        if (num != ++taken_) throw std::runtime_error("pipe: command " + std::to_string(num) + " where " + std::to_string(taken_) + " belongs");
    }
    void reply(uint32_t kind, uint64_t num, const PipeMsg& m) {
        put(hdr()->res_off, (uint64_t) hdr()->lay.res_bytes, &hdr()->res_w, &hdr()->res_r, kind, num, m, "room in the result ring");
    }
    // the first: the next result record (its kind and command number)
    void take_result(uint32_t& kind, uint64_t& num, PipeMsg& m, double timeout_s = 0) {
        take(hdr()->res_off, (uint64_t) hdr()->lay.res_bytes, &hdr()->res_w, &hdr()->res_r, kind, num, m, "the last stage's result", timeout_s);
    }
    bool answered() const { return pipe_ld(&hdr()->res_w) != pipe_ld(&hdr()->res_r); }   // the first: a result is there, and take_result() waits for nothing
    // the last: the windows' and prompt chunks' rows read, so the first may write their link slots again
    void set_read(uint64_t* p, uint64_t num) { pipe_st(p, num); }

private:
    char* base_ = nullptr;
    uint64_t bytes_ = 0;
    int me_ = -1;
    const std::thread::id own_ = std::this_thread::get_id();
    std::atomic<uint64_t> posted_{0};
    uint64_t taken_ = 0;

    void map(int fd, uint64_t total, const std::string& path) {
        void* m = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        const int e = errno;
        ::close(fd);
        if (m == MAP_FAILED) throw std::runtime_error("FNX_PIPE_SHM " + path + ": mmap: " + std::strerror(e));
        base_ = (char*) m;
        bytes_ = total;
    }
    // a record: [bytes u32][kind u32][num u64][words u32][0 u32][payload words], 8-byte multiples; a PK_PAD record (its
    // first 8 bytes) fills a ring's end that cannot hold the next record
    static constexpr uint64_t REC_HDR = 24;
    static uint64_t rec_bytes(const PipeMsg& m) { return (REC_HDR + m.w.size() * 4 + 7) / 8 * 8; }
    static uint64_t pad_at(uint64_t w, uint64_t ring, uint64_t need) { return w % ring + need > ring ? ring - w % ring : 0; }   // what is left over at the ring's end
    void put(uint64_t off, uint64_t ring, uint64_t* wp, uint64_t* rp, uint32_t kind, uint64_t num, const PipeMsg& m, const char* what) {
        const uint64_t need = rec_bytes(m);
        if (need > ring / 2) throw std::runtime_error("pipe: a record of " + std::to_string(need) + " bytes outgrows its ring");
        uint64_t w = pipe_ld(wp);   // this process alone writes it
        const uint64_t at = w % ring;
        const uint64_t pad = pad_at(w, ring, need);
        wait([&] { return w + pad + need - pipe_ld(rp) <= ring; }, what);
        char* r = base_ + off;
        if (pad) {
            const uint32_t hd[2] = {(uint32_t) pad, PK_PAD};
            std::memcpy(r + at, hd, 8);
            w += pad;
        }
        char* p = r + w % ring;
        const uint32_t hd[2] = {(uint32_t) need, kind};
        const uint32_t nw[2] = {(uint32_t) m.w.size(), 0u};
        std::memcpy(p, hd, 8);
        std::memcpy(p + 8, &num, 8);
        std::memcpy(p + 16, nw, 8);
        if (!m.w.empty()) std::memcpy(p + REC_HDR, m.w.data(), m.w.size() * 4);
        pipe_st(wp, w + need);
    }
    void take(uint64_t off, uint64_t ring, uint64_t* wp, uint64_t* rp, uint32_t& kind, uint64_t& num, PipeMsg& m, const char* what,
              double timeout_s) {
        uint64_t r = pipe_ld(rp);   // this process alone writes it
        for (;;) {
            wait([&] { return pipe_ld(wp) > r; }, what, timeout_s);
            const char* p = base_ + off + r % ring;
            uint32_t hd[2];
            std::memcpy(hd, p, 8);
            if (hd[0] < 8 || hd[0] % 8 || hd[0] > ring) throw std::runtime_error("pipe: a record of " + std::to_string(hd[0]) + " bytes");
            if (hd[1] == PK_PAD) {
                r += hd[0];
                pipe_st(rp, r);
                continue;
            }
            if (hd[0] < REC_HDR) throw std::runtime_error("pipe: a record shorter than its header");
            kind = hd[1];
            std::memcpy(&num, p + 8, 8);
            uint32_t nw[2];
            std::memcpy(nw, p + 16, 8);
            if (REC_HDR + (uint64_t) nw[0] * 4 > hd[0]) throw std::runtime_error("pipe: a record's words past its bytes");
            m.w.assign((const int32_t*) (p + REC_HDR), (const int32_t*) (p + REC_HDR) + nw[0]);
            m.rd = 0;
            pipe_st(rp, r + hd[0]);
            return;
        }
    }
};

}  // namespace fnx
