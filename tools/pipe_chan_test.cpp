// pipe_chan_test: the two processes' channel (src/pipe_chan.hpp, src/pipe_remote.hpp; ds41 WP5b) between two real
// processes on the CPU alone (no cards):
//   1. order and contents: thousands of commands of random sizes (the rings wrap many times, records padded at their
//      ends), some answered, every answer the command's payload transformed, checked in order;
//   2. results waited for out of their commands' order (PipeRemote keeps the early ones);
//   3. the other process stopping on an error: the waiter's exception carries its reason;
//   4. the other process gone (killed): the waiter's exception says so; a wait with a deadline that passes throws;
//   5. a stale pair: a process with another FNX_PIPE_ID does not attach.
// A step limit (alarm) turns a hang into a failure. Exit 0 when all pass.
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/pipe_remote.hpp"

using namespace fnx;

namespace {

int fails = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++fails;
    }
}

PipeLayout small_layout() {
    PipeLayout L;
    L.d = 64, L.maxt = 4, L.nl = 2, L.row_bytes = 256;
    L.win_slots = 4, L.win_senders = 2, L.pf_slots = 4, L.pf_rows = 8;
    L.cmd_bytes = 1 << 20, L.res_bytes = 1 << 20;
    return L;
}

// the last stage's side: answers every command whose first word is odd with the payload reversed and plus one; kind
// 900 fails with a reason; kind 901 sleeps a while (the first's deadline test)
int child(const std::string& path, uint64_t id) {
    try {
        PipeChan ch;
        ch.attach(path, id, 30);
        int pos = 37;   // resume at a nonzero cell
        for (;;) {
            uint32_t kind = 0;
            uint64_t num = 0;
            PipeMsg m;
            ch.next_cmd(kind, num, m);
            if (kind == PK_STOP) return 0;
            if (kind == 900) {
                ch.fail("the test's reason, command " + std::to_string(num));
                return 1;
            }
            if (kind == 901) {
                usleep(1500 * 1000);
                continue;
            }
            if (kind == PK_PREFILL) {
                // Like the stage worker, finish the advertised rows before accepting the next command.
                const int after = m.get();
                const auto tokens = m.get_list(), plan = m.get_list();
                m.done();
                if (plan.empty() || plan[0] != (int) plan.size() - 1) throw std::runtime_error("expected one pass");
                int rows = 0;
                for (size_t i = 1; i < plan.size(); ++i) rows += plan[i];
                if (rows != (int) tokens.size() || tokens.empty() || after != tokens.back() + 1)
                    throw std::runtime_error("wrong pass length or following token");
                // The receiver starts with no host embeddings. Compare the exact shifted
                // slice read by prefill_draft and its final lookahead to the unsplit prompt.
                int start = 0;
                for (size_t i = 1; i < plan.size(); ++i) {
                    const int n = plan[i], end = start + n;
                    std::vector<int> chunk(tokens.begin() + start, tokens.begin() + end);
                    std::vector<float> emb(2 * (n + 1), -1.f);
                    auto embed = [](int id, int cell, float* row) { row[0] = (float) id; row[1] = (float) cell; };
                    pipe_prefill_draft<2>(chunk, pos + start, emb.data(), embed);
                    if (emb[0] != -1 || emb[1] != -1 || emb[2 * n] != -1 || emb[2 * n + 1] != -1)
                        throw std::runtime_error("draft wrote outside the shifted slice");
                    embed(end < rows ? tokens[end] : after, pos + end, emb.data() + 2 * n);
                    for (int r = 1; r <= n; ++r)
                        if (emb[2 * r] != tokens[start + r - 1] + 1 || emb[2 * r + 1] != pos + start + r)
                            throw std::runtime_error("wrong draft embedding or absolute cell");
                    start = end;
                }
                pos += rows;
                pipe_st(&ch.hdr()->pf_read, pipe_ld(&ch.hdr()->pf_read) + plan[0]);
            } else if (kind == PK_COMMIT_ROWS) {
                const auto keep = m.get_list();
                m.done();
                PipeMsg o;
                o.put_list(keep);
                ch.reply(PK_TOKENS, num, o);
            } else if (kind == PK_WINDOW && !m.w.empty() && m.w[0] == 2) {
                const int wk = m.get(), seq = m.get();
                const auto lanes = m.get_list(), counts = m.get_list(), tokens = m.get_list();
                m.done();
                ch.reply(PK_TOKENS, num, pipe_window(wk, (unsigned) seq, lanes, counts, tokens));
            } else if (!m.w.empty() && (m.w[0] & 1)) {
                PipeMsg o;
                for (size_t i = m.w.size(); i-- > 0;) o.w.push_back(m.w[i] + 1);
                ch.reply(PK_TOKENS, num, o);
            }
            pipe_st(&ch.hdr()->done, num);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "child: %s\n", e.what());
        return 2;
    }
}

pid_t spawn(const std::string& path, uint64_t id) {
    const pid_t p = fork();
    if (p == 0) _exit(child(path, id));
    return p;
}

}  // namespace

int main() {
    alarm(240);   // the step limit: a hang is a failure
    const std::string path = "/dev/shm/pipe_chan_test." + std::to_string(getpid());
    // ---- 1 and 2
    {
        auto r = std::make_shared<PipeRemote>();
        r->chan.create(path, small_layout(), 7);
        const pid_t kid = spawn(path, 7);
        // A disk prompt starts with a single chunk. Progress has to get a window back
        // before any of the next pass's rows exist. Also exercise a short final chunk.
        struct Chunk { std::vector<int> tokens; int after; };
        int token = 100;
        unsigned sent = 0;
        for (const auto& sizes : std::vector<std::vector<int>>{{8}, {8, 8}, {8, 3}, {1}}) {
            std::vector<Chunk> pass;
            for (int size : sizes) {
                std::vector<int> ids;
                while (size-- > 0) ids.push_back(token++);
                pass.push_back({ids, token});
            }
            const PipeMsg request = pipe_prefill_pass(pass);
            PipeMsg copy = request;
            check(copy.get() == token, "MTP token after this pass");
            const auto payload = copy.get_list();
            std::vector<int> expected;
            for (const auto& c : pass) expected.insert(expected.end(), c.tokens.begin(), c.tokens.end());
            check(payload == expected, "pass token order");
            auto plan = sizes;
            plan.insert(plan.begin(), (int) sizes.size());
            check(copy.get_list() == plan, "preserve chunk boundaries");
            copy.done();
            r->post(PK_PREFILL, request);
            sent += (unsigned) pass.size();
            const PipeMsg window = pipe_window(2, sent, {0}, {1}, {42});
            const auto result = r->wait(r->post(PK_WINDOW, window), PK_TOKENS, 5);
            check(result.w == window.w && pipe_ld(&r->chan.hdr()->pf_read) == sent,
                  "progress window completed before sending the next pass");
        }
        // pipe_pass_told: whether a pass is told before or after its progress call, that call's window comes back with the
        // last stage told no pass this one has not run; told after, the window waits for the passes before it alone.
        // A read that progress ends leaves the last stage told of the pass it ended on
        for (const bool late : {false, true}) {
            struct Ended {};
            for (const int passes : {1, 4}) {
                bool ended = false;
                try {
                    for (int k = 0; k < passes; ++k) {
                        std::vector<Chunk> pass;
                        for (int c = 0; c < 2; ++c) {
                            std::vector<int> ids;
                            for (int j = 0; j < 8; ++j) ids.push_back(token++);
                            pass.push_back({ids, token});
                        }
                        const uint64_t before = sent;
                        bool ran = false;
                        pipe_pass_told(
                            late,
                            [&] {
                                r->post(PK_PREFILL, pipe_prefill_pass(pass));
                                sent += (unsigned) pass.size();
                            },
                            [&] { ran = true; },
                            [&] {
                                const PipeMsg window = pipe_window(2, sent, {0}, {1}, {42});
                                const auto result = r->wait(r->post(PK_WINDOW, window), PK_TOKENS, 5);
                                check(ran && result.w == window.w, "a window after the pass ran, answered");
                                check(pipe_ld(&r->chan.hdr()->pf_read) == (late ? before : before + pass.size()),
                                      late ? "a window told before its pass waits for the passes before" : "a window told after its pass waits for it");
                                if (k == 3) throw Ended{};
                            });
                    }
                } catch (const Ended&) {
                    ended = true;
                }
                check(ended == (passes == 4), "progress ends the read");
                r->chan.wait([&] { return pipe_ld(&r->chan.hdr()->pf_read) == sent; }, "every pass that ran read by the last stage", 5);
            }
        }
        std::mt19937 rng(12345);
        long answered = 0, words = 0;
        for (int k = 0; k < 6000; ++k) {
            PipeMsg m;
            const int n = (int) (rng() % 3 == 0 ? rng() % 60000 : rng() % 40);
            for (int i = 0; i < n; ++i) m.w.push_back((int32_t) rng());
            words += n;
            const uint64_t num = r->post(800, m);
            if (n && (m.w[0] & 1)) {
                PipeMsg o = r->wait(num, PK_TOKENS);
                bool same = o.w.size() == m.w.size();
                for (size_t i = 0; same && i < m.w.size(); ++i) same = o.w[i] == m.w[m.w.size() - 1 - i] + 1;
                check(same, "command " + std::to_string(num) + "'s answer is its payload reversed plus one");
                ++answered;
            }
        }
        // out of order: three answered commands, waited for 3, 1, 2
        uint64_t n3[3];
        for (int i = 0; i < 3; ++i) {
            PipeMsg m;
            m.put(2 * i + 1);
            m.put(100 + i);
            n3[i] = r->post(800, m);
        }
        for (int i : {2, 0, 1}) {
            PipeMsg o = r->wait(n3[i], PK_TOKENS);
            check(o.w.size() == 2 && o.w[0] == 101 + i && o.w[1] == 2 * i + 2, "an answer waited for out of order is its own");
        }
        // Real command encoders and the worker's counted-list decoder, through both rings.
        // MAXT one-row lanes, then draft windows with every possible number of lanes and
        // MAXT rows in all; the list length must precede every keep count.
        for (int nl = 1; nl <= MAXT; ++nl) {
            std::vector<int> lanes((size_t) nl), counts((size_t) nl, 1);
            for (int i = 0; i < nl; ++i) lanes[(size_t) i] = i;
            counts.back() += MAXT - nl;
            std::vector<int> tokens((size_t) MAXT);
            for (int i = 0; i < MAXT; ++i) tokens[(size_t) i] = 1000 + i;
            const PipeMsg w = pipe_window(2, (unsigned) nl, lanes, counts, tokens);
            check(w.w.size() == (size_t) (5 + 2 * nl + MAXT), "window size includes three length words");
            PipeMsg out = r->wait(r->post(PK_WINDOW, w), PK_TOKENS);
            check(out.w == w.w, "maximum-row window round trip with " + std::to_string(nl) + " lanes");
            for (int accepted : {0, 1, 2, MAXT}) {
                auto keep = counts;
                for (int& k : keep) k = std::min(k, accepted);
                const PipeMsg c = pipe_commit_rows(keep);
                check(c.w.size() == (size_t) nl + 1, "commit size includes the lane count");
                PipeMsg back = r->wait(r->post(PK_COMMIT_ROWS, c), PK_TOKENS);
                check(back.get_list() == keep, "commit round trip with " + std::to_string(nl) + " lanes");
                back.done();
            }
        }
        std::printf("window/commit payloads: 1..%d lanes, %d rows including drafts, zero/one/multiple/all accepted: ok\n", MAXT, MAXT);
        r->chan.wait([&] { return pipe_ld(&r->chan.hdr()->done) >= r->chan.posted(); }, "the child's last command", 30);
        r->post(PK_STOP, PipeMsg{});
        int st = 0;
        waitpid(kid, &st, 0);
        check(WIFEXITED(st) && WEXITSTATUS(st) == 0, "the child stops when told");
        std::printf("order: %d commands (%ld words, %ld answered; the 1 MiB rings wrapped ~%ld times), out-of-order waits: %s\n", 6000 + 3, words,
                    answered, words * 4 / (1 << 20), fails ? "FAIL" : "ok");
    }
    // ---- 3: the other process stops on an error
    {
        auto r = std::make_shared<PipeRemote>();
        r->chan.create(path, small_layout(), 8);
        const pid_t kid = spawn(path, 8);
        PipeMsg m;
        m.put(1);
        r->post(900, m);
        bool threw = false;
        try {
            PipeMsg q;
            q.put(3);
            (void) r->wait(r->post(800, q), PK_TOKENS, 30);
        } catch (const std::exception& e) {
            threw = std::strstr(e.what(), "the test's reason, command 1") != nullptr;
            if (!threw) std::printf("  (it said: %s)\n", e.what());
        }
        check(threw, "the waiter throws with the other process's reason");
        int st = 0;
        waitpid(kid, &st, 0);
        std::printf("the other process's error reaches the waiter: %s\n", threw ? "ok" : "FAIL");
    }
    // ---- 4: the other process gone; a deadline that passes
    {
        auto r = std::make_shared<PipeRemote>();
        r->chan.create(path, small_layout(), 9);
        const pid_t kid = spawn(path, 9);
        r->chan.wait([&] { return __atomic_load_n(&r->chan.hdr()->pid[1], __ATOMIC_ACQUIRE) != 0; }, "the child to attach", 30);
        bool late = false;
        try {
            PipeMsg q;
            q.put(901);
            r->post(901, q);
            PipeMsg a;
            a.put(5);
            (void) r->wait(r->post(800, a), PK_TOKENS, 0.5);
        } catch (const std::exception& e) {
            late = std::strstr(e.what(), "0 s waiting for") != nullptr || std::strstr(e.what(), "waiting for") != nullptr;
        }
        check(late, "a wait past its deadline throws");
        kill(kid, SIGKILL);
        int st = 0;
        waitpid(kid, &st, 0);
        bool gone = false;
        try {
            PipeMsg q;
            q.put(7);
            (void) r->wait(r->post(800, q), PK_TOKENS, 30);
        } catch (const std::exception& e) {
            gone = std::strstr(e.what(), "is gone") != nullptr;
            if (!gone) std::printf("  (it said: %s)\n", e.what());
        }
        check(gone, "the waiter throws when the other process is gone");
        std::printf("a deadline passes: %s; the other process killed: %s\n", late ? "ok" : "FAIL", gone ? "ok" : "FAIL");
    }
    // ---- 5: another pair's id does not attach
    {
        PipeChan a;
        a.create(path, small_layout(), 10);
        bool refused = false;
        try {
            PipeChan b;
            b.attach(path, 11, 1);
        } catch (const std::exception&) {
            refused = true;
        }
        check(refused, "a process of another pair does not attach");
        std::printf("another pair's id: %s\n", refused ? "ok" : "FAIL");
        a.hdr()->version = PIPE_SHM_VERSION - 1;
        bool mixed=false;
        try { PipeChan old; old.attach(path,10,1); } catch(const std::exception&) { mixed=true; }
        check(mixed,"mixed protocol versions must not attach");
    }
    unlink(path.c_str());
    std::printf(fails ? "pipe_chan_test: %d failure(s)\n" : "pipe_chan_test: ok\n", fails);
    return fails ? 1 : 0;
}
