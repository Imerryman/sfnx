// The saved states' transactions (pipe_state.hpp) as Engine and sfnx_stage make them, over the real rings between two real
// processes, with the actual Engine::SeqState accounting; no Engine, model or CUDA context.
//   save: both halves' bytes budgeted, copied at the same time; a dropped state freed in the other process too, also after a
//         local copy that failed; a missing or wrong answer an error within its time
//   load: both halves copied at the same time, back only once the other's is in; a half that fails, here or there, or never
//         comes, stops the pair
#include "../src/engine.hpp"
#include "../src/pipe_state.hpp"
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>
#include <map>
#include <cstdio>
#include <functional>

using namespace fnx;
static void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
static PipeLayout layout() {
    PipeLayout l;
    l.d = 64, l.maxt = 4, l.nl = 2, l.row_bytes = 256, l.win_slots = 2, l.win_senders = 1, l.pf_slots = 2, l.pf_rows = 8;
    l.cmd_bytes = 1 << 16, l.res_bytes = 1 << 16;
    return l;
}
constexpr uint32_t ASK_HELD = 900;   // how many states the worker holds, and how many it has loaded
enum class Worker { good, silent, wrong, refuses, hangs };

static int worker(const std::string& path, Worker mode) {
    PipeRemote r;
    r.chan.attach(path, 77, 3);
    std::map<uint64_t, std::shared_ptr<Engine::SeqState>> states;
    int loaded = 0;
    try {
        for (;;) {
            uint32_t kind;
            uint64_t number;
            PipeMsg msg;
            r.chan.next_cmd(kind, number, msg);
            if (mode == Worker::hangs)
                for (;;) pause();
            if (kind == PK_STOP) return 0;
            if (kind == ASK_HELD) {
                PipeMsg o;
                o.put((int) states.size()), o.put(loaded);
                r.chan.reply(PK_TOKENS, number, o);
            } else if (kind == PK_SAVE) {
                if (mode == Worker::silent) continue;   // taken, never answered, and the process goes on
                if (mode == Worker::wrong) {
                    r.chan.reply(PK_TOKENS, number, PipeMsg{});
                    continue;
                }
                pipe_save_reply(r, number, msg, states, [](bool kv) {
                    auto s = std::make_shared<Engine::SeqState>();
                    s->kv = kv, s->bytes = kv ? std::vector<size_t>{41, 59} : std::vector<size_t>{7, 13};
                    return s;
                });
            } else if (kind == PK_LOAD) {
                check(states.count(msg.get_u64()) == (mode == Worker::good), "a load of a state that is held");
                __atomic_store_n(&r.chan.hdr()->win_read, 1, __ATOMIC_RELEASE);   // its copy is running
                if (mode == Worker::silent) continue;   // and never done
                if (mode == Worker::refuses) throw std::runtime_error("the worker's half would not go in");
                usleep(200000);
                ++loaded;
                __atomic_store_n(&r.chan.hdr()->win_read, 2, __ATOMIC_RELEASE);
            } else if (kind == PK_DROP) {
                states.erase(msg.get_u64());
            }
            pipe_st(&r.chan.hdr()->done, number);
        }
    } catch (const std::exception& e) {   // as sfnx_stage ends
        r.chan.fail(e.what());
        return 5;
    }
}

// what(remote) against a worker, which must end with `code`: 0 told to stop, 5 stopped by an error of its own or the pair's,
// -1 not by itself
static void with(Worker mode, int code, const std::function<void(const std::shared_ptr<PipeRemote>&)>& what) {
    auto remote = std::make_shared<PipeRemote>();
    const std::string path = "/dev/shm/pipe_state_test." + std::to_string(getpid());
    remote->chan.create(path, layout(), 77);
    const pid_t child = fork();
    if (child == 0) {
        try {
            _exit(worker(path, mode));
        } catch (...) {
            _exit(3);
        }
    }
    check(child > 0, "fork failed");
    struct Reap {
        pid_t pid;
        ~Reap() {
            if (pid > 0) kill(pid, SIGKILL), waitpid(pid, nullptr, 0);
        }
    } reap{child};
    what(remote);
    if (code == 0) remote->post(PK_STOP, PipeMsg{});
    if (code < 0) return (void) unlink(path.c_str());
    int status = 0;
    waitpid(child, &status, 0);
    reap.pid = 0;
    check(WIFEXITED(status) && WEXITSTATUS(status) == code, "the worker ended another way");
    unlink(path.c_str());
}
static std::string error_of(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}
static bool says(const std::string& e, const char* what) {
    if (e.find(what) != std::string::npos) return true;
    std::fprintf(stderr, "said: \"%s\", not \"%s\"\n", e.c_str(), what);
    return false;
}

int main() {
    alarm(30);
    try {
        check(PK_READY == 68 && PK_SAVED == 69, "existing result ordinals must stay stable");
        with(Worker::good, 0, [](const std::shared_ptr<PipeRemote>& remote) {
            auto held = [&] {
                PipeMsg r = remote->call(ASK_HELD, PipeMsg{}, PK_TOKENS);
                return r.get();
            };
            {
                Engine::SeqState state;
                state.bytes = {11, 19};
                pipe_save_remote(remote, state, true, [] {}, 2);
                check(state.remote_bytes == 100 && state.total() == 130, "actual SeqState total must budget both stages");
                Engine::SeqState checkpoint;
                checkpoint.bytes = {2, 3};
                bool meanwhile = false;   // the other process's half is saved while this one copies its own
                pipe_save_remote(remote, checkpoint, false, [&] {
                    const PipeHdr* h = remote->chan.hdr();
                    for (int i = 0; i < 2000 && !meanwhile; ++i) usleep(1000), meanwhile = pipe_ld(&h->res_w) != pipe_ld(&h->res_r);
                }, 1);
                check(meanwhile, "the last stage waited for the first's copy before its own");
                check(checkpoint.remote_id != state.remote_id && checkpoint.total() == 25, "checkpoint transaction/accounting");
                check(held() == 2, "the other process holds each state saved");
            }
            check(held() == 0, "a dropped state stays in the other process");   // the destructors posted PK_DROP
            // a local copy that fails once the other process was asked: its error comes out, the other's half goes with the
            // state, and the answer nobody waits for is in nobody's way
            {
                Engine::SeqState state;
                check(says(error_of([&] { pipe_save_remote(remote, state, true, [] { throw std::runtime_error("no room here"); }, 2); }), "no room here"),
                      "a failed local copy is the save's error");
            }
            check(held() == 0, "a save that failed here leaves its half in the other process");
            Engine::SeqState state;
            state.bytes = {1};
            pipe_save_remote(remote, state, true, [] {}, 2);
            // back into both: the other's copy runs beside this one's, and the load is over when both are in
            uint64_t beside = 0;
            const uint64_t* at = &remote->chan.hdr()->win_read;
            pipe_load_remote(*remote, state.remote_id, [&] {
                for (int i = 0; i < 2000 && !beside; ++i) usleep(1000), beside = pipe_ld(at);
            }, 2);
            check(beside == 1, "the other's half is copied beside this one's");
            check(pipe_ld(at) == 2, "a load is over before the other's half is in");
            PipeMsg r = remote->call(ASK_HELD, PipeMsg{}, PK_TOKENS);
            check(r.get() == 1 && r.get() == 1, "the state loaded stays held until it is dropped");
        });
        with(Worker::silent, 0, [](const std::shared_ptr<PipeRemote>& remote) {
            Engine::SeqState state;
            check(says(error_of([&] { pipe_save_remote(remote, state, true, [] {}, 0.1); }), "waiting for"), "a save never answered is an error in its time");
        });
        with(Worker::wrong, 0, [](const std::shared_ptr<PipeRemote>& remote) {
            Engine::SeqState state;
            check(says(error_of([&] { pipe_save_remote(remote, state, true, [] {}, 2); }), "kind"), "a save's wrong answer is an error");
        });
        // no time named, which is how the engine calls them: the channel's limit, FNX_PIPE_REPLY_S
        with(Worker::silent, 5, [](const std::shared_ptr<PipeRemote>& remote) {
            remote->chan.limit_s = 0.3;
            const auto t0 = std::chrono::steady_clock::now();
            Engine::SeqState state;
            check(says(error_of([&] { pipe_save_remote(remote, state, true, [] {}); }), "waiting for"), "a save's wait has the channel's limit");
            check(says(error_of([&] { pipe_load_remote(*remote, 1, [] {}); }), "half of a restored state"), "and so has a load's");
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            check(s > 0.5 && s < 10, "each of them that limit");
        });
        // a drop that finds no room in its time: the other process holds a state that nobody will ask for again, and the pair
        // stops for it instead of going on
        with(Worker::hangs, -1, [](const std::shared_ptr<PipeRemote>& remote) {
            remote->post(PK_SAVE, PipeMsg{});   // taken, and nothing after it
            remote->chan.wait([&] { return pipe_ld(&remote->chan.hdr()->cmd_r) == pipe_ld(&remote->chan.hdr()->cmd_w); }, "the worker", 10);
            {
                Engine::SeqState state;
                state.remote_id = 7, state.remote = remote;
                PipeMsg fill;
                fill.w.assign(1000, 0);
                remote->chan.limit_s = 0.2;
                while (error_of([&] { remote->post(800, fill); }).empty()) {}
                fill.w.clear();
                while (error_of([&] { remote->post(800, fill); }).empty()) {}   // to the last bytes
                check(pipe_ld32(&remote->chan.hdr()->abort) == 0, "a full ring alone stops nobody");
            }
            check(pipe_ld32(&remote->chan.hdr()->abort) == 1 && says(remote->chan.hdr()->err, "could not be dropped"), "a drop that is not delivered stops the pair");
        });
        // a half that does not come back: the pair stops, so the lane never decodes on from it
        with(Worker::refuses, 5, [](const std::shared_ptr<PipeRemote>& remote) {
            check(says(error_of([&] { pipe_load_remote(*remote, 1, [] {}, 2); }), "would not go in"), "the other's failed half is the load's error");
        });
        with(Worker::silent, 5, [](const std::shared_ptr<PipeRemote>& remote) {
            check(says(error_of([&] { pipe_load_remote(*remote, 1, [] {}, 0.1); }), "half of a restored state"), "a load never confirmed is an error in its time");
        });
        with(Worker::good, 5, [](const std::shared_ptr<PipeRemote>& remote) {
            Engine::SeqState state;
            pipe_save_remote(remote, state, true, [] {}, 2);
            check(says(error_of([&] { pipe_load_remote(*remote, state.remote_id, [] { throw std::runtime_error("half of it lost"); }, 2); }), "half of it lost"),
                  "a failed local half is the load's error");
        });
        std::puts("pipe_state_test: saves (totals of both stages, side by side, drops, a failed copy, missing and wrong answers) and loads "
                  "(side by side, over when both are in, either half failing or missing stops the pair): ok");
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "pipe_state_test: %s\n", ex.what());
        return 1;
    }
}
