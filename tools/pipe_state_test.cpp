// The saved states' transactions (pipe_state.hpp) as Engine and sfnx_stage make them, over the real rings between two real
// processes, with the actual Engine::SeqState accounting; no Engine, model or CUDA context.
//   save: both halves' bytes budgeted, copied at the same time; a dropped state freed in the other process too, also after a
//         local copy that failed; a missing or wrong answer an error within its time, one that nobody waited for as well
//   through: back once the other process has done all it was told, an error within its time if it does not
//   load: both halves copied at the same time, back only once the other's is in; a half that fails, here or there, or never
//         comes, stops the pair
//   end:  a last stage that fails says why and is gone, though it holds a card that nobody can wait for, and whatever becomes of its message
#include "../src/engine.hpp"
#include "../src/pipe_state.hpp"
#include <sys/eventfd.h>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>
#include <chrono>
#include <map>
#include <memory>
#include <vector>
#include <cstdio>
#include <functional>
#include <thread>
#include <atomic>

using namespace fnx;
static void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
static PipeLayout layout() {
    PipeLayout l;
    l.d = 64, l.maxt = 4, l.nl = 2, l.row_bytes = 256, l.win_slots = 2, l.win_senders = 1, l.pf_slots = 2, l.pf_rows = 8;
    l.cmd_bytes = 1 << 16, l.res_bytes = 1 << 16;
    return l;
}
constexpr uint32_t ASK_HELD = 900;   // how many states the worker holds, and how many it has loaded
constexpr uint32_t HANG = 901;       // it does nothing more until pf_read says 1 (a process that a signal holds still is waited for without a limit)
enum class Worker { good, silent, wrong, refuses };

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
            if (kind == PK_STOP) return pipe_st(&r.chan.hdr()->done, number), 0;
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
            } else if (kind == HANG) {
                while (pipe_ld(&r.chan.hdr()->pf_read) != 1) usleep(1000);
                continue;
            }
            pipe_st(&r.chan.hdr()->done, number);
        }
    } catch (const std::exception& e) {   // as sfnx_stage ends
        r.chan.fail(e.what());
        return 5;
    }
}

// what(remote) against a worker, which must end with `code`: 0 told to stop, 5 stopped by an error of its own or the pair's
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
    int status = 0;
    waitpid(child, &status, 0);
    reap.pid = 0;
    check(WIFEXITED(status) && WEXITSTATUS(status) == code, "the worker ended another way");
    unlink(path.c_str());
}
// what it holds, as sfnx_stage its engine: whoever lets go of it waits for its card, and that one's stream waits for a flag that never comes
struct StuckCard {
    ~StuckCard() {
        for (;;) pause();
    }
};
// where a process's messages go: to somebody who reads them; to nobody any more, with a thread of it already waiting there and the C library's lock in its hands; and to something that says there is room and then
// keeps whoever writes there, from a thread that lets no alarm come (kernels from 6.10 on refuse such a write)
enum class Out { read, full, keeps };
static void out_goes(Out o) {
    if (o == Out::full) {
        int p[2];
        if (pipe(p) || dup2(p[1], STDERR_FILENO) < 0) _exit(4);
        std::thread([] {
            static const std::string lots(1 << 20, 'x');
            std::fputs(lots.c_str(), stderr);
        }).detach();
        usleep(200000);
    } else if (o == Out::keeps) {
        const uint64_t most = 0xfffffffffffffffdull;   // (one more would still go in)
        const int e = eventfd(0, 0);
        if (e < 0 || write(e, &most, 8) != 8 || dup2(e, STDERR_FILENO) < 0) _exit(4);
        signal(SIGALRM, SIG_IGN);
        sigset_t all;
        sigfillset(&all);
        pthread_sigmask(SIG_BLOCK, &all, nullptr);
    }
}
static void a_last_stage_that_fails(const std::function<std::string(const std::function<void()>&)>& error_of, Out out, double within_s) {
    PipeRemote remote;
    const std::string path = "/dev/shm/pipe_state_test." + std::to_string(getpid());
    remote.chan.create(path, layout(), 77);
    remote.chan.limit_s = 3;   // (one that says nothing)
    const pid_t child = fork();
    if (child == 0) {
        PipeRemote r;
        r.chan.attach(path, 77, 3);
        out_goes(out);
        StuckCard card;
        pipe_serve(r, "pipe_state_test's worker, as it should", [&] {
            uint32_t kind;
            uint64_t number;
            PipeMsg msg;
            r.chan.next_cmd(kind, number, msg);
            throw std::runtime_error("a prompt's read stands still for 60 s");
        });
        _exit(3);
    }
    check(child > 0, "fork failed");
    const std::string said = error_of([&] { (void) remote.call(ASK_HELD, PipeMsg{}, PK_TOKENS); });
    const auto t0 = std::chrono::steady_clock::now();   // it has told the other one
    const auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    int status = 0;
    pid_t gone = 0;
    while (!(gone = waitpid(child, &status, WNOHANG)) && since() < 9) usleep(1000);
    const double took = since();
    if (gone != child) kill(child, SIGKILL), waitpid(child, nullptr, 0);
    unlink(path.c_str());
    check(said.find("pipeline stage 1 stopped: a prompt's read stands still for 60 s") == 0, "what a last stage failed over");
    check(gone == child && took < within_s && (WIFEXITED(status) ? WEXITSTATUS(status) == EXIT_FAILURE : out == Out::keeps), "a last stage that failed is held up on its way out");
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
    alarm(60);
    try {
        check(PK_READY == 68 && PK_SAVED == 69, "existing result ordinals must stay stable");
        a_last_stage_that_fails(error_of, Out::read, 1);
        a_last_stage_that_fails(error_of, Out::full, 3);
        a_last_stage_that_fails(error_of, Out::keeps, 7);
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
        // a checkpoint nobody waits for: back while the other process stands still, with the size the last one had. The other one saves it in its turn, before whatever is
        // asked behind it, and its answer is let go where a wait comes by it
        with(Worker::good, 0, [](const std::shared_ptr<PipeRemote>& remote) {
            auto held = [&] {
                PipeMsg r = remote->call(ASK_HELD, PipeMsg{}, PK_TOKENS);
                return r.get();
            };
            Engine::SeqState first, whole;
            first.bytes = {2, 3};
            pipe_save_remote(remote, first, false, [] {}, 2, true);   // (the first of all: its size is not known yet)
            check(first.total() == 25 && remote->unwaited.empty(), "the first checkpoint's size is the other process's word");
            const pid_t other = remote->chan.hdr()->pid[1];   // (it has answered, so it has signed on)
            check(other > 0, "the worker's process");
            int status = 0;
            check(kill(other, SIGSTOP) == 0 && waitpid(other, &status, WUNTRACED) == other && WIFSTOPPED(status), "the worker held");
            {
                std::vector<std::unique_ptr<Engine::SeqState>> more;
                bool copied = false;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 3; ++i) {
                    more.push_back(std::make_unique<Engine::SeqState>());
                    more.back()->bytes = {2, 3};
                    pipe_save_remote(remote, *more.back(), false, [&] { copied = true; }, 2, true);
                }
                check(copied && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1), "a checkpoint waits for the other process");
                check(more[2]->total() == 25 && remote->unwaited.size() == 3, "its size, before the other process says it");
                check(says(error_of([&] { pipe_save_remote(remote, whole, true, [] {}, 0.1, true); }), "waiting for"), "a whole conversation is waited for all the same");
                check(kill(other, SIGCONT) == 0, "the worker let go on");
                check(held() == 5, "every one of them saved, ahead of what was asked behind them");
                check(remote->unwaited.empty(), "their answers are let go");
            }
            check(held() == 2, "and dropped like the others");
        });
        // the other's half is of another size than what is booked for it: the cache's budget would be wrong from there on
        with(Worker::good, 0, [](const std::shared_ptr<PipeRemote>& remote) {
            Engine::SeqState state;
            remote->checkpoint_bytes = 19;
            pipe_save_remote(remote, state, false, [] {}, 2, true);
            check(says(error_of([&] { (void) remote->call(ASK_HELD, PipeMsg{}, PK_TOKENS); }), "is 20 bytes, and 19 are booked"), "a checkpoint of another size than the one before");
        });
        // the same where nothing is asked behind it: found by whoever waits for the last stage to be through, or stops it
        for (const bool stop : {false, true})
            with(Worker::good, 0, [stop](const std::shared_ptr<PipeRemote>& remote) {
                Engine::SeqState state;
                remote->checkpoint_bytes = 19;
                pipe_save_remote(remote, state, false, [] {}, 2, true);
                check(says(error_of([&] { remote->await(stop ? remote->post(PK_STOP, PipeMsg{}) : remote->chan.posted(), 2); }), "is 20 bytes, and 19 are booked"), "a checkpoint of another size, and nobody hears of it");
            });
        // more answers than the ring holds, and the save's behind them: whoever waits for the last stage to be through takes them in, or it would wait for room to answer in for good
        with(Worker::good, 0, [](const std::shared_ptr<PipeRemote>& remote) {
            Engine::SeqState first, state;
            pipe_save_remote(remote, first, false, [] {}, 2, true);   // (its size is known from here on)
            const int asked = (int) layout().res_bytes / 32 + 40;     // (32 bytes an answer)
            uint64_t last = 0;
            for (int i = 0; i < asked; ++i) last = remote->post(ASK_HELD, PipeMsg{});
            pipe_save_remote(remote, state, false, [] {}, 2, true);
            check(remote->unwaited.size() == 1, "a save whose answer nobody waits for");
            remote->await(remote->chan.posted(), 5);
            check(remote->unwaited.empty() && remote->early.size() == (size_t) asked, "the save's answer checked, and the others kept for who waits for them");
            PipeMsg r = remote->wait(last, PK_TOKENS);
            check(r.get() == 1 && remote->early.size() == (size_t) asked - 1, "each of them is still there");
        });
        // a state brought back behind them, or something in the link that is waited for: no other wait of the first stage's is any different
        for (const bool link : {false, true})
            with(Worker::good, 0, [link](const std::shared_ptr<PipeRemote>& remote) {
                Engine::SeqState state;
                state.bytes = {1};
                pipe_save_remote(remote, state, true, [] {}, 2);
                const int asked = (int) layout().res_bytes / 32 + 40;
                for (int i = 0; i < asked; ++i) (void) remote->post(ASK_HELD, PipeMsg{});
                if (link) {   // (the worker writes win_read when it loads a state)
                    PipeMsg m;
                    m.put_u64(state.remote_id);
                    (void) remote->post(PK_LOAD, m);
                    remote->until([&] { return pipe_ld(&remote->chan.hdr()->win_read) >= 1; }, "a free slot in the link", 5);
                } else pipe_load_remote(*remote, state.remote_id, [] {}, 5);
                check(remote->early.size() == (size_t) asked, "the answers kept for who waits for them");
            });
        // both rings full: answers that nobody has taken, and behind them more commands than the ring holds. Whoever posts the next one takes the answers in, or each process would wait for the other to make room
        with(Worker::good, 0, [](const std::shared_ptr<PipeRemote>& remote) {
            remote->chan.limit_s = 5;
            const int asked = 3 * (int) layout().res_bytes / 32;
            for (int i = 0; i < asked; ++i) (void) remote->post(ASK_HELD, PipeMsg{});
            remote->await(remote->post(PK_STOP, PipeMsg{}), 5);
            check(remote->early.size() == (size_t) asked, "every answer kept");
        });
        // the same where another thread has something to post, a saved state that is freed there: it takes no answers in, and must not keep the engine's thread from it. Nor is the engine's other work its own (idle),
        // which a wait on the engine's thread does meanwhile
        with(Worker::good, 0, [](const std::shared_ptr<PipeRemote>& remote) {
            remote->chan.limit_s = 5;
            const pid_t other = (remote->call(ASK_HELD, PipeMsg{}, PK_TOKENS), remote->chan.hdr()->pid[1]);
            int status = 0;
            check(kill(other, SIGSTOP) == 0 && waitpid(other, &status, WUNTRACED) == other && WIFSTOPPED(status), "the worker held");
            PipeMsg none;
            while (remote->chan.has_room(none)) (void) remote->post(ASK_HELD, none);
            std::string failed;
            const std::thread::id engine = std::this_thread::get_id();
            std::atomic<long> own{0}, others{0};
            remote->chan.idle = [&] { ++(std::this_thread::get_id() == engine ? own : others); };
            std::thread frees([&] { failed = error_of([&] { PipeMsg m; m.put_u64(1); (void) remote->post(PK_DROP, m); }); });
            usleep(50000);   // (it waits for room, and nobody else does anything)
            const long without = others;
            std::thread goes_on([&] { usleep(50000), kill(other, SIGCONT); });
            remote->await(remote->post(ASK_HELD, none), 5);
            frees.join(), goes_on.join();
            check(!without && !others && own > 0, "the engine's other work, done on a thread that only frees a state, or by nobody");
            check(failed.empty(), ("a state freed on another thread: " + failed).c_str());
        });
        // done with a save, and it never said so
        with(Worker::silent, 0, [](const std::shared_ptr<PipeRemote>& remote) {
            Engine::SeqState state;
            remote->checkpoint_bytes = 20;
            pipe_save_remote(remote, state, false, [] {}, 2, true);
            (void) remote->call(ASK_HELD, PipeMsg{}, PK_TOKENS);
            check(says(error_of([&] { remote->await(remote->chan.posted(), 2); }), "was never answered"), "a save without an answer passes for one with it");
        });
        with(Worker::good, 0, [](const std::shared_ptr<PipeRemote>& remote) {   // until it is through with what it was told, and no longer than the time for it
            remote->await(remote->chan.posted(), 0.5);   // (nothing: at once)
            (void) remote->call(ASK_HELD, PipeMsg{}, PK_TOKENS);
            remote->await(remote->chan.posted(), 2);
            const pid_t other = remote->chan.hdr()->pid[1];
            int status = 0;
            check(other > 0 && kill(other, SIGSTOP) == 0 && waitpid(other, &status, WUNTRACED) == other && WIFSTOPPED(status), "the worker held");
            const uint64_t told = remote->post(PK_DROP, [] { PipeMsg m; m.put_u64(1); return m; }());
            const auto t0 = std::chrono::steady_clock::now();
            check(says(error_of([&] { remote->await(told, 0.2); }), "waiting for the last stage to be through") && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2),
                  "a last stage that stands still is an error in its time");
            check(!remote->through(told) && remote->through(told - 1) && remote->chan.posted() == told, "it has not done it, and all before it");
            check(kill(other, SIGCONT) == 0, "the worker let go on");
            remote->await(told, 2);
            check(pipe_ld(&remote->chan.hdr()->done) >= told, "back before the other process was through");
        });
        with(Worker::wrong, 0, [](const std::shared_ptr<PipeRemote>& remote) {
            Engine::SeqState state;
            remote->checkpoint_bytes = 20;
            pipe_save_remote(remote, state, false, [] {}, 2, true);
            check(says(error_of([&] { (void) remote->call(ASK_HELD, PipeMsg{}, PK_TOKENS); }), "'s result is of kind 64, not 69"), "the wrong answer to a save nobody waited for is an error where it is found");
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
        // stops for it, both of them. This one at its next call, its next wait, though the answer is there, and where it looks
        // between two requests; the other, which hangs meanwhile, once it goes on: it takes none of the commands that wait
        with(Worker::good, 5, [](const std::shared_ptr<PipeRemote>& remote) {
            const PipeHdr* h = remote->chan.hdr();
            const uint64_t early = remote->post(ASK_HELD, PipeMsg{}), first = remote->post(ASK_HELD, PipeMsg{}), asked = remote->post(ASK_HELD, PipeMsg{});
            (void) remote->wait(first, PK_TOKENS, 10);   // the answer to `early` read before it, and kept for whoever waits for it
            remote->chan.wait([&] { return pipe_ld(&h->done) == asked; }, "the worker", 10);
            const pid_t other = h->pid[1];
            remote->post(HANG, PipeMsg{});
            remote->chan.wait([&] { return pipe_ld(&h->cmd_r) == pipe_ld(&h->cmd_w); }, "the worker to take it", 10);
            {
                Engine::SeqState state;
                state.remote_id = 7, state.remote = remote;
                PipeMsg fill;
                fill.w.assign(1000, 0);
                remote->chan.limit_s = 0.2;
                while (error_of([&] { remote->post(ASK_HELD, fill); }).empty()) {}
                fill.w.clear();
                while (error_of([&] { remote->post(ASK_HELD, fill); }).empty()) {}   // to the last bytes
                check(pipe_ld32(&h->abort) == 0, "a full ring alone stops nobody");
            }
            check(pipe_ld32(&h->abort) == 1 && says(h->err, "could not be dropped"), "a drop that is not delivered stops the pair");
            remote->chan.limit_s = 20;
            const auto t0 = std::chrono::steady_clock::now();
            check(says(error_of([&] { remote->post(ASK_HELD, PipeMsg{}); }), "could not be dropped"), "the next call of the process that gave up");
            check(says(error_of([&] { (void) remote->wait(asked, PK_TOKENS); }), "could not be dropped"), "a wait of it, its answer there");
            check(says(error_of([&] { (void) remote->wait(early, PK_TOKENS); }), "could not be dropped"), "a wait of it for an answer read already");
            check(says(error_of([&] { remote->chan.check_peer(); }), "could not be dropped"), "a look of it at the pair");
            check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), "at once, not at a limit");
            const uint64_t taken = pipe_ld(&h->cmd_r), done = pipe_ld(&h->done), said = pipe_ld(&h->res_w);
            remote->chan.set_read(&remote->chan.hdr()->pf_read, 1);   // it goes on
            for (int i = 0; i < 10000 && !pipe_ended(other); ++i) usleep(1000);
            check(pipe_ended(other) && pipe_ld(&h->cmd_r) == taken && pipe_ld(&h->done) == done && pipe_ld(&h->res_w) == said,
                  "the other process, going on again, carries out what was sent before");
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
