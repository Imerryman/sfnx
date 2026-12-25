// pipe_chan_test: the two processes' channel (src/pipe_chan.hpp, src/pipe_remote.hpp; ds41 WP5b) between two real
// processes on the CPU alone (no cards):
//   1. order and contents: thousands of commands of random sizes (the rings wrap many times, records padded at their
//      ends), some answered, every answer the command's payload transformed, checked in order;
//   2. results waited for out of their commands' order (PipeRemote keeps the early ones);
//   3. the other process stopping on an error: the waiter's exception carries its reason;
//   4. the other process taking a command and never answering: every wait of the engine's ends at the channel's limit; the
//      other process gone (killed, its parent having reaped it or not): the waiter's exception says so. But none ends for
//      one that reads a prompt under its own watch, or while either process is held still (limits);
//   5. a stale pair: a process with another FNX_PIPE_ID does not attach;
//   6. how a prompt is cut into passes (cuts), and prompts read through Engine::prefill's own loop, windows and ended reads
//      between their passes (read_prompts);
//   7. a stop's reason: waited for by a process that looks while it is written, and a stop without one, its process killed
//      over it.
// A step limit (alarm) turns a hang into a failure. Exit 0 when all pass.
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../src/pass_watch.hpp"
#include "../src/pipe_remote.hpp"
#include "../src/prompt_passes.hpp"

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

constexpr uint32_t LATE = 901, HANG = 902, NAP = 903;
void embed_two(int id, int cell, float* row) { row[0] = (float) id, row[1] = (float) cell; }
// where card `sender` of the first stage says that chunk `seq`'s rows are in the prompt link
unsigned* flag_of(const PipeChan& ch, unsigned seq, int sender) {
    const PipeLayout& L = ch.hdr()->lay;
    return (unsigned*) (ch.base() + ch.hdr()->pf_flags_off) + ((size_t) (seq % (unsigned) L.pf_slots) * (size_t) L.win_senders + (size_t) sender) * PIPE_FLAG_WORDS;
}

unsigned pipe_flag(const PipeChan& ch, unsigned seq, int sender) { return __atomic_load_n(flag_of(ch, seq, sender), __ATOMIC_ACQUIRE); }

// the last stage's side: answers every command whose first word is odd with the payload reversed and plus one; kind
// 900 fails with a reason
int child(const std::string& path, uint64_t id) {
    try {
        PipeChan ch;
        ch.attach(path, id, 30);
        int pos = 37, token = 100;   // resume at a nonzero cell; the prompts' tokens are numbers that go on from pass to pass
        unsigned chunk = 0;
        if (std::getenv("CHILD_LIMIT")) ch.limit_s = 0.2;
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
            if (kind == LATE) {   // answers after more than its own waits' limit; it waited longer than that for this command
                PipeMsg o;
                o.put(ch.limit_s < 1.0);
                ch.reply(PK_TOKENS, num, o);
                continue;
            }
            if (kind == HANG)
                for (;;) pause();   // taken and never answered, the process alive
            if (kind == NAP) {      // the ring fills meanwhile
                usleep(700 * 1000);
                continue;
            }
            if (kind == PK_PREFILL) {
                // Like the stage worker: the pass's rows, a chunk's once every card of the first stage has raised its flag in
                // the link, then the draft layer's beside them; nothing else until all of it is read.
                const int after = m.get();
                const auto tokens = m.get_list(), plan = m.get_list();
                m.done();
                if (plan.empty() || plan[0] != (int) plan.size() - 1) throw std::runtime_error("expected one pass");
                std::vector<PfChunk> pass;
                size_t at = 0;
                for (size_t i = 1; i < plan.size(); ++i) {
                    if (plan[i] < 1 || at + (size_t) plan[i] > tokens.size()) throw std::runtime_error("chunks past the pass's tokens");
                    pass.push_back({std::vector<int>(tokens.begin() + (long) at, tokens.begin() + (long) at + plan[i]), 0, (int) i - 1, false});
                    at += (size_t) plan[i];
                    pass.back().after = at < tokens.size() ? tokens[at] : after;
                }
                if (at != tokens.size()) throw std::runtime_error("tokens in no chunk");
                for (const int t : tokens)
                    if (t != token++) throw std::runtime_error("the prompt's tokens out of order");
                if (after != token) throw std::runtime_error("another token after the pass");
                for (const PfChunk& c : pass) {
                    (void) c;
                    ++chunk;
                    ch.wait([&] { return pipe_flag(ch, chunk, 0) == chunk && pipe_flag(ch, chunk, 1) == chunk; }, "a chunk's rows", 5);
                    pipe_st(&ch.hdr()->win_read, chunk);   // the test's own word: this chunk is being read
                }
                // nothing here embedded the tokens: every row's next one is, at its cell, and nothing else is touched
                std::vector<std::vector<float>> rows(pass.size(), std::vector<float>(2 * 9, -1.f)), last(pass.size(), std::vector<float>(2, -1.f));
                size_t drafted = 0;
                int first = pos;
                prompt_drafts<2>(
                    pass, pos, [&](int set) { return rows[(size_t) set].data(); }, [&](int set) { return last[(size_t) set].data(); }, embed_two,
                    [&](size_t j) {
                        const PfChunk& c = pass[j];
                        const int n = (int) c.tokens.size();
                        if (j != drafted++ || rows[j][0] != -1 || rows[j][2 * (size_t) n] != -1) throw std::runtime_error("the draft layer's rows out of place");
                        for (int t = 0; t < n; ++t) {
                            const float* r = t + 1 < n ? &rows[j][2 * (size_t) (t + 1)] : last[j].data();
                            if (r[0] != (float) (c.tokens[(size_t) t] + 1) || r[1] != (float) (first + t + 1)) throw std::runtime_error("a wrong draft embedding or cell");
                        }
                        first += n;
                    });
                if (drafted != pass.size()) throw std::runtime_error("a chunk the draft layer did not read");
                pos = first;
                pipe_st(&ch.hdr()->pf_read, chunk);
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

// pass_plan: the cuts as they are by default, and what FNX_PF_EVEN and FNX_PF_TAIL make of them
void cuts() {
    using Plan = std::vector<std::vector<int>>;
    auto cut = [](size_t chunk, bool ramp, size_t even, size_t tail) { return PassCut{chunk, 2, ramp, even, 16, tail}; };
    auto is = [&](size_t nt, const PassCut& c, const Plan& want, const char* what) {
        const Plan got = pass_plan(nt, c);
        std::string s;
        for (const auto& p : got) {
            s += " [";
            for (const int n : p) s += " " + std::to_string(n);
            s += " ]";
        }
        check(got == want, std::string(what) + ": " + std::to_string(nt) + " rows as" + s);
    };
    is(0, cut(4096, true, 1200, 3072), {}, "no rows, no pass");
    is(20000, cut(4096, true, 0, 0), {{4096}, {4096, 4096}, {4096, 3616}}, "one chunk, then two a pass");
    is(20000, cut(4096, false, 0, 0), {{4096, 4096}, {4096, 4096}, {3616}}, "two chunks a pass");
    is(1199, cut(4096, true, 1200, 0), {{1199}}, "too short for two chunks");
    is(1373, cut(4096, true, 1200, 0), {{688, 685}}, "a pass of one chunk in two");
    is(12688, cut(4096, true, 1200, 0), {{2048, 2048}, {4096, 4096}, {400}}, "the last pass too short");
    is(4396, cut(4096, false, 1200, 0), {{2208, 2188}}, "two chunks of one size");
    is(4096, cut(4096, true, 0, 3072), {{2864}, {1232}}, "the last pass three tenths");
    is(3071, cut(4096, true, 0, 3072), {{3071}}, "too short for a last pass of its own");
    is(20000, cut(4096, true, 1200, 3072), {{2048, 2048}, {4096, 4096}, {2704, 2688}, {1168, 1152}}, "both");
    // FNX_PF_SUM=256 FNX_PF_BRIEF=1024: a pass a chunk, whatever a pass may have
    auto brief = [](size_t small, int per_pass, size_t even = 0) {
        PassCut c{1024, per_pass, false, even, 16, 0};
        c.brief = 1024, c.small = small;
        return c;
    };
    is(0, brief(256, 2), {}, "no rows, no pass");
    is(3, brief(256, 2), {{3}}, "a few rows");
    is(256, brief(256, 2), {{256}}, "one short chunk");
    is(257, brief(256, 2), {{144}, {113}}, "two short chunks");
    is(1000, brief(256, 4, 600), {{256}, {256}, {256}, {232}}, "four short chunks");
    is(1025, brief(256, 2), {{1024, 1}}, "too long for that");
    for (size_t nt = 1; nt <= 1024; ++nt)
        for (const size_t small : {16, 60, 128, 250, 256}) {
            const Plan plan = pass_plan(nt, brief(small, 2));
            // no more chunks than it takes, and none longer than its share, rounded up to whole tags
            const size_t cap = small / 16 * 16, want = (nt + cap - 1) / cap, share = std::min(cap, ((nt + want - 1) / want + 15) / 16 * 16);
            size_t rows = 0;
            bool ok = plan.size() <= want;
            for (const auto& p : plan) ok = ok && p.size() == 1 && p[0] > 0 && (size_t) p[0] <= share && (p[0] % 16 == 0 || &p == &plan.back()), rows += (size_t) p[0];
            check(ok && rows == nt, std::to_string(nt) + " rows in short chunks of " + std::to_string(small) + ": " + std::to_string(plan.size()) + " passes, " + std::to_string(rows) + " rows");
            if (fails > 5) return;
        }
    std::mt19937 rng(3);
    for (int k = 0; k < 20000; ++k) {
        const size_t chunk = 16 * (1 + rng() % 256), nt = rng() % 3 ? rng() % (6 * chunk) : rng() % 64;
        PassCut c{chunk, 1 + (int) (rng() % 4), rng() % 2 == 0, rng() % 2 ? rng() % (2 * chunk) : 0, 16, rng() % 2 ? rng() % (2 * chunk) : 0};
        size_t left = nt, cap = c.ramp ? chunk : c.per_pass * chunk;
        bool ok = true;
        for (const auto& p : pass_plan(nt, c)) {
            size_t rows = 0;
            for (size_t j = 0; j < p.size(); ++j) {
                ok = ok && p[j] > 0 && (size_t) p[j] <= chunk && (j + 1 == p.size() || p[j] % 16 == 0);
                rows += (size_t) p[j];
            }
            ok = ok && rows > 0 && rows <= std::min(left, cap) && p.size() <= (size_t) c.per_pass;
            // as many as fit, but for a tail's sake
            ok = ok && (rows == std::min(left, cap) ||
                        (c.tail && left >= c.tail && (rows == 16 || (rows * 10 + 160 > left * 7 && rows * 10 <= left * 7))));
            ok = ok && (!c.even || rows < c.even || c.per_pass < 2 || rows <= 16 || (p.size() > 1 && p[0] - p.back() < 16 * (int) p.size()));
            left -= std::min(left, rows), cap = std::min(c.per_pass * chunk, 2 * cap);
        }
        check(ok && left == 0, "a plan of " + std::to_string(nt) + " rows in chunks of " + std::to_string(chunk) + ", " + std::to_string(c.per_pass) + " a pass, even " +
                                   std::to_string(c.even) + ", tail " + std::to_string(c.tail));
        if (fails > 5) break;
    }
    // a setting that changes no prompt's cut: said of these, and of any as a look at every length says
    const auto acts = [](const PassCut& c, size_t PassCut::*of) { return cuts_otherwise(c, of); };
    PassCut both = cut(4096, false, 0, 3072);
    both.brief = 600, both.small = 256;
    check(acts(cut(2048, true, 2400, 0), &PassCut::even) && acts(cut(4096, false, 0, 3072), &PassCut::tail) && acts(brief(256, 2), &PassCut::brief) && acts(both, &PassCut::brief) && acts(both, &PassCut::tail),
          "settings that act");
    check(!acts(cut(256, false, 2000, 0), &PassCut::even) && !acts(cut(256, false, 0, 3072), &PassCut::tail), "settings for passes longer than there are");
    int idle = 0;
    for (int k = 0; k < 1500; ++k) {
        const size_t chunk = 16 * (1 + rng() % 12);
        PassCut c{chunk, 1 + (int) (rng() % 3), rng() % 2 == 0, 0, 16, 0};
        c.even = rng() % (4 * chunk), c.tail = rng() % (4 * chunk), c.brief = rng() % (3 * chunk), c.small = 16 * (1 + rng() % 16);
        for (size_t PassCut::*of : {&PassCut::even, &PassCut::tail, &PassCut::brief}) {
            PassCut without = c;
            without.*of = 0;
            bool any = false;
            for (size_t nt = 1; !any && nt < 40 * chunk; ++nt) any = pass_plan(nt, c) != pass_plan(nt, without);
            idle += !any;
            check(!(c.*of) || acts(c, of) == any, "whether a setting acts: chunks of " + std::to_string(chunk) + ", " + std::to_string(c.per_pass) + " a pass, even " + std::to_string(c.even) + ", tail " +
                                                      std::to_string(c.tail) + ", brief " + std::to_string(c.brief) + " in " + std::to_string(c.small));
        }
        if (fails > 5) break;
    }
    check(idle > 100, "few settings that do not act were drawn");
    std::printf("how prompts are cut into passes: 10 plans, 20000 drawn, %d settings that change nothing: %s\n", idle, fails ? "FAIL" : "ok");
}

// Prompts read by Engine::prefill's own loop (prompt_passes) over the real channel. Here a pass "runs" by raising its chunks'
// flags in the link, as the cards do once their rows are in it, and a lane that decodes beside the read has a window after
// every chunk. What is checked, against the chunks that ran, counted there and not where they are told:
//   - a window is answered in every report: the last stage was told of no pass whose rows are not there (the whole prompt told
//     at once leaves it waiting for the next pass's, and the window behind it)
//   - told before its windows, a pass is told before it runs: the last stage takes its first chunk while the next one runs
//   - told after them, the windows wait for none of it
//   - a read that a report ends has told the last stage of every pass that ran: the lane's next window comes after them
void read_prompts(const std::shared_ptr<PipeRemote>& r) {
    struct Ended {};
    const PipeHdr* h = r->chan.hdr();
    const unsigned slots = (unsigned) h->lay.pf_slots;
    int token = 100;
    unsigned ran = 0;   // chunks, over all the reads
    auto window = [&] {
        const PipeMsg w = pipe_window(2, ran, {0}, {1}, {42});
        const PipeMsg out = r->wait(r->post(PK_WINDOW, w), PK_TOKENS, 5);
        check(out.w == w.w, "a window's answer");
    };
    // as they are by default, and with even chunks and a last pass of its own
    for (const PassCut& cut : {PassCut{8, 2, false}, PassCut{8, 2, true}, PassCut{8, 2, true, 6, 2, 12}})
        for (const bool late : {false, true})
            for (const int rows : {1, 8, 11, 16, 43, 64})
                for (const int stop : {0, 1, 2, 3}) {   // a report that ends the read: none, or the one after so many chunks
                    std::vector<int> prompt;
                    for (int i = 0; i < rows; ++i) prompt.push_back(token + i);
                    size_t begun = 0, reported = 0, in_pass = 0, due = 0;
                    std::vector<bool> embedded((size_t) rows, false);
                    PassSteps f;
                    f.embed = [&](size_t i, const std::vector<PfChunk>& chunks) {
                        for (const PfChunk& c : chunks)
                            for (const int t : c.tokens) {
                                check(t == prompt[i] && !embedded[i], "each row embedded once, at its place");
                                embedded[i++] = true;
                            }
                    };
                    f.tell = [&](const PipeMsg& m) { r->post(PK_PREFILL, m); };
                    f.late = [&] { return late; };
                    f.run = [&](const std::vector<PfChunk>& pass, const std::function<void()>& between) {
                        between();
                        check(!due, "a pass's reports, one a chunk, before the next pass");
                        in_pass = due = pass.size();
                        for (size_t j = 0; j < pass.size(); ++j) {
                            for (const int t : pass[j].tokens) {
                                check(t == prompt[begun] && embedded[begun] && pass[j].embedded, "a pass's rows, embedded before it runs");
                                ++begun;
                            }
                            check(pass[j].after == (begun < prompt.size() ? prompt[begun] : token + rows), "the token after a chunk");
                            const unsigned seq = ++ran;
                            if (seq > slots) r->chan.wait([&] { return pipe_ld(&h->pf_read) >= seq - slots; }, "a free prompt slot in the link", 5);
                            for (int card = 0; card < h->lay.win_senders; ++card) __atomic_store_n(flag_of(r->chan, seq, card), seq, __ATOMIC_RELEASE);
                            if (!late && j == 0 && pass.size() > 1)
                                r->chan.wait([&] { return pipe_ld(&h->win_read) >= seq; }, "the last stage at a pass's first chunk while its next runs", 5);
                        }
                    };
                    int reports = 0;
                    f.report = [&](int upto) {
                        check(upto == (int) begun && upto >= (int) reported, "the rows that the lane holds, not those of the chunks reported so far");
                        reported = (size_t) upto, --due;
                        window();
                        check(pipe_ld(&h->pf_read) == (late ? ran - in_pass : ran), late ? "windows told before their pass wait for the passes before it alone"
                                                                                         : "windows told after their pass come after it");
                        if (++reports == stop) throw Ended{};
                    };
                    bool ended = false;
                    try {
                        prompt_passes(prompt, token + rows, cut, f);
                    } catch (const Ended&) {
                        ended = true;
                    }
                    check(reported == begun && (ended ? reports == stop : begun == prompt.size() && !due), "a whole read, or one ended where it says");
                    window();
                    check(pipe_ld(&h->pf_read) == ran, "the lane's next window comes after every pass that ran");
                    token += (int) begun;
                }
    // a chunk this process embedded for its own first layer: only the row after its last is new to the draft layer
    std::vector<float> rows(2 * 9), last(2);
    for (int t = 0; t < 8; ++t) embed_two(500 + t, 90 + t, &rows[2 * (size_t) t]);
    const std::vector<float> was = rows;
    int drafts = 0;
    prompt_drafts<2>(
        {{{500, 501, 502, 503, 504, 505, 506, 507}, 508, 0, true}}, 90, [&](int) { return rows.data(); }, [&](int) { return last.data(); }, embed_two,
        [&](size_t) { ++drafts; });
    check(rows == was && last[0] == 508 && last[1] == 98 && drafts == 1, "an embedded chunk's rows for the draft layer");
    std::printf("prompt reads: 144, %u chunks through the link, each pass told in its turn, a window after every chunk: %s\n", ran, fails ? "FAIL" : "ok");
}

// A reason in a page that cannot be read: hold(until), and whoever copies it stands still there for 50 ms, less when until()
// comes true (`early`); hold(nullptr), and it is killed there
struct Slow {
    static inline char* page = nullptr;
    static inline std::function<bool()> waiting;
    static inline bool copied = false, early = false;
    std::string text;
    Slow() {
        text.assign((size_t) 64 << 20, 'w');    // so long that malloc maps pages of its own for it
        text[sizeof(PipeHdr::err) - 2] = '!';   // the last that fits
        page = (char*) ((uintptr_t) text.data() & ~(uintptr_t) 4095);
        if (text.data() - page > 64) throw std::runtime_error("the reason shares its first page");
    }
    void hold(std::function<bool()> until) {
        waiting = std::move(until), copied = early = false;
        struct sigaction sa = {};
        sa.sa_flags = SA_SIGINFO, sa.sa_sigaction = fault;
        if (waiting) sigaction(SIGSEGV, &sa, nullptr);
        else signal(SIGSEGV, SIG_DFL);
        if (mprotect(page, 4096, PROT_NONE)) throw std::runtime_error("mprotect");
    }
    static void fault(int, siginfo_t* at, void*) {
        if ((char*) at->si_addr < page || (char*) at->si_addr >= page + 4096) {
            signal(SIGSEGV, SIG_DFL);   // somebody else's: it faults again
            return;
        }
        copied = true;
        for (int i = 0; i < 50 && !early; ++i) usleep(1000), early = waiting();
        mprotect(page, 4096, PROT_READ | PROT_WRITE);
        signal(SIGSEGV, SIG_DFL);
    }
};

// A pair of processes that live 20 s at most: `first` waits for something, `last` is what it waits for. It begins once both are there and, with `held`, the last one stands still (a signal); then `meanwhile` does something
// to the two (their ids). How the first one ended: 0 it came, 9 its limit was up, 8 another error, -1 it never ended
int pair_of(const std::string& path, uint64_t id, const std::function<void(PipeChan&)>& first, const std::function<void(PipeChan&)>& last, const std::function<void(pid_t, pid_t)>& meanwhile = nullptr, bool held = false) {
    int there[2], go[2];
    if (pipe(there) || pipe(go)) return -2;
    const auto lives = [&](const std::function<void(PipeChan&)>& f, bool makes) {
        const pid_t p = fork();
        if (p) return p;
        alarm(20);
        PipeChan ch;
        char x = 0;
        try {
            if (makes) {
                ch.create(path, small_layout(), id);
                ch.wait([&] { return __atomic_load_n(&ch.hdr()->pid[1], __ATOMIC_ACQUIRE) != 0; }, "the other process to attach", 10);
                if (write(there[1], &x, 1) != 1 || read(go[0], &x, 1) != 1) _exit(8);
            } else ch.attach(path, id, 10);
            f(ch);
        } catch (const std::exception& e) {
            _exit(std::strstr(e.what(), " s waiting for ") ? 9 : 8);
        }
        _exit(0);
    };
    const pid_t a = lives(first, true), b = lives(last, false);
    close(there[1]);   // (nobody writes there any more: the first one is gone)
    char x = 0;
    int st = 0;
    if (read(there[0], &x, 1) == 1) {
        if (held) kill(b, SIGSTOP), waitpid(b, &st, WUNTRACED);
        if (write(go[1], &x, 1) == 1 && meanwhile) meanwhile(a, b);
    }
    waitpid(a, &st, 0);
    kill(b, SIGKILL), waitpid(b, nullptr, 0);
    for (const int fd : {there[0], go[0], go[1]}) close(fd);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}
void nap(double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); }

// The limit of a wait is for a process that does nothing and does not say so: not for one that reads a long prompt under its own watch, nor for one that is held still by hand, the other or this one
void limits(const std::string& path) {
    const auto none_late = [] { _exit(7); };
    const auto answer = [](PipeChan& ch) { ch.set_read(&ch.hdr()->win_read, 1); };
    const auto waits = [](PipeChan& ch, double limit) {
        ch.limit_s = limit;
        ch.wait([&] { return pipe_ld(&ch.hdr()->win_read) >= 1; }, "the test's answer");
    };
    const auto reads = [](PipeChan& ch) { while (!pipe_ld32(&ch.hdr()->watched[1])) usleep(1000); };   // the first: until the last does
    const auto is = [&](const char* what, int got, int want) { check(got == want, std::string(what) + ": " + std::to_string(got) + ", not " + std::to_string(want)); };
    is("a wait for one that does nothing", pair_of(path, 21, [&](PipeChan& ch) { waits(ch, 0.5); }, [&](PipeChan&) { nap(10); }), 9);
    is("a wait beside a read that takes longer than the limit",
       pair_of(path, 22, [&](PipeChan& ch) { reads(ch), waits(ch, 0.5); },
               [&](PipeChan& ch) {
                   PassWatch w(30, nullptr, none_late, &ch.hdr()->watched[1]);
                   nap(2), answer(ch), nap(5);
               }), 0);
    is("a wait beside such a read, after which nothing comes",
       pair_of(path, 23, [&](PipeChan& ch) { reads(ch), waits(ch, 0.5); },
               [&](PipeChan& ch) {
                   { PassWatch w(30, nullptr, none_late, &ch.hdr()->watched[1]); nap(2); }
                   nap(10);
               }), 9);
    is("a wait for one that is held still",
       pair_of(path, 24, [&](PipeChan& ch) { waits(ch, 2); }, [&](PipeChan& ch) { nap(1), answer(ch), nap(5); }, [](pid_t, pid_t last) { nap(4), kill(last, SIGCONT); }, true), 0);
    std::chrono::steady_clock::time_point began;
    is("a wait for one that is held still for good",
       pair_of(path, 27, [&](PipeChan& ch) { waits(ch, 0.4); }, [&](PipeChan&) { nap(15); }, [&](pid_t, pid_t) { began = std::chrono::steady_clock::now(); }, true), 9);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    check(s > 1.8 && s < 10, "five times 0.4 s, not " + std::to_string(s));
    is("a wait in a process that is held still itself",
       pair_of(path, 25, [&](PipeChan& ch) { waits(ch, 3.5); }, [&](PipeChan& ch) { nap(5), answer(ch), nap(5); },
               [](pid_t first, pid_t) { nap(0.5), kill(first, SIGSTOP), nap(4), kill(first, SIGCONT); }), 0);
    // each in a read of its own, and each waits for the other: neither one's watch counts then, so the limit does
    const auto stands = [&](PipeChan& ch) {
        PassWatch w(30, nullptr, none_late, &ch.hdr()->watched[ch.me()]);
        const PassWatch::Rest its_own_limit(&w);
        ch.limit_s = 1 + ch.me();
        ch.wait([] { return false; }, "what never comes");
    };
    is("two that wait for each other", pair_of(path, 26, stands, stands), 9);
    std::printf("a wait's limit, for one that does nothing alone: %s\n", fails ? "FAIL" : "ok");
}

pid_t spawn(const std::string& path, uint64_t id) {
    const pid_t p = fork();
    if (p == 0) _exit(child(path, id));
    return p;
}

}  // namespace

static int run() {
    alarm(240);   // the step limit: a hang is a failure
    const std::string path = "/dev/shm/pipe_chan_test." + std::to_string(getpid());
    cuts();
    // ---- 1 and 2
    {
        auto r = std::make_shared<PipeRemote>();
        r->chan.create(path, small_layout(), 7);
        const pid_t kid = spawn(path, 7);
        read_prompts(r);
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
    // ---- 4: the other process hangs, or is gone. The waits are the engine's own: none names a time, the channel's limit holds
    {
        auto r = std::make_shared<PipeRemote>();
        check(r->chan.limit_s == 60, "a wait's limit unless FNX_PIPE_REPLY_S says another");
        r->chan.create(path, small_layout(), 9);
        const pid_t kid = spawn(path, 9);
        r->chan.wait([&] { return __atomic_load_n(&r->chan.hdr()->pid[1], __ATOMIC_ACQUIRE) != 0; }, "the child to attach", 30);
        r->chan.limit_s = 0.3;
        const uint64_t taken = r->post(HANG, PipeMsg{});   // a window's command, taken and never answered
        auto late = [&](const char* what, const std::function<void()>& f) {
            const auto t0 = std::chrono::steady_clock::now();
            std::string said;
            try {
                f();
            } catch (const std::exception& e) {
                said = e.what();
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            check(said.find(what) != std::string::npos && s >= 0.3 && s < 10, std::string("a wait for ") + what + " ends at its limit (it said: " + said + ")");
        };
        late("the last stage's result", [&] { (void) r->wait(taken, PK_TOKENS); });
        late("the last stage's result", [&] { (void) r->call(PK_TOP, PipeMsg{}, PK_TOPS); });
        late("a free window slot", [&] { r->chan.wait([&] { return pipe_ld(&r->chan.hdr()->win_read) >= 1; }, "a free window slot in the link"); });
        late("room in the command ring", [&] {
            PipeMsg m;
            m.w.assign(60000, 0);
            for (int i = 0; i < 100; ++i) r->post(800, m);
        });
        // killed, and not reaped: a zombie, which kill(pid, 0) still finds
        r->chan.limit_s = 60;
        kill(kid, SIGKILL);
        siginfo_t info;
        waitid(P_PID, (id_t) kid, &info, WEXITED | WNOWAIT);
        check(kill(kid, 0) == 0 && pipe_ended(kid) && !pipe_ended(getpid()), "a zombie has ended, this process has not");
        bool gone = false;
        const auto t0 = std::chrono::steady_clock::now();
        try {
            (void) r->wait(taken, PK_TOKENS);
        } catch (const std::exception& e) {
            gone = std::strstr(e.what(), "is gone") != nullptr;
            if (!gone) std::printf("  (it said: %s)\n", e.what());
        }
        check(gone && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), "the waiter throws when the other process is gone, reaped or not");
        waitpid(kid, nullptr, 0);
        check(pipe_ended(kid), "a process reaped has ended");
        setenv("FNX_PIPE_REPLY_S", "7", 1);
        check(PipeRemote().chan.limit_s == 7, "FNX_PIPE_REPLY_S");
        setenv("FNX_PIPE_REPLY_S", "0", 1);
        bool refused = false;
        try {
            PipeRemote none;
        } catch (const std::exception&) {
            refused = true;
        }
        unsetenv("FNX_PIPE_REPLY_S");
        check(refused, "no limit at all is refused");
        std::printf("a process that takes a command and hangs, and one killed: %s\n", fails ? "FAIL" : "ok");
    }
    // a command that found no room in its time was never sent, and takes no number: those after it follow the ones before
    {
        auto r = std::make_shared<PipeRemote>();
        r->chan.create(path, small_layout(), 13);
        const pid_t kid = spawn(path, 13);
        r->post(NAP, PipeMsg{});
        r->chan.wait([&] { return pipe_ld(&r->chan.hdr()->cmd_r) > 0; }, "the child to take it", 30);
        r->chan.limit_s = 0.1;
        PipeMsg big;
        big.w.assign(60000, 0);
        int sent = 0;
        bool full = false;
        try {
            for (; sent < 100; ++sent) r->post(800, big);
        } catch (const std::exception&) {
            full = true;
        }
        r->chan.limit_s = 60;
        PipeMsg q;
        q.put(9);
        PipeMsg o = r->wait(r->post(800, q), PK_TOKENS, 10);
        check(full && sent > 0 && r->chan.posted() == (uint64_t) sent + 2 && o.w.size() == 1 && o.w[0] == 10, "the command after one that found no room");
        r->post(PK_STOP, PipeMsg{});
        int st = 0;
        waitpid(kid, &st, 0);
        check(WIFEXITED(st) && WEXITSTATUS(st) == 0, "the child saw no gap in the commands' numbers");
        std::printf("a command that finds no room leaves no gap: %s\n", fails ? "FAIL" : "ok");
    }
    // the last stage's own wait for its next command has no limit: the first may have nothing to do for hours
    {
        auto r = std::make_shared<PipeRemote>();
        r->chan.create(path, small_layout(), 12);
        setenv("CHILD_LIMIT", "1", 1);
        const pid_t kid = spawn(path, 12);
        unsetenv("CHILD_LIMIT");
        usleep(700 * 1000);
        PipeMsg out = r->wait(r->post(LATE, PipeMsg{}), PK_TOKENS, 5);
        check(out.get() == 1, "a command after more than the other waits' limit");
        r->post(PK_STOP, PipeMsg{});
        int st = 0;
        waitpid(kid, &st, 0);
        check(WIFEXITED(st) && WEXITSTATUS(st) == 0, "an idle last stage stays");
    }
    limits(path);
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
        // nor does a process of another protocol: version 4's PK_COMMIT is a word shorter and it knows no PK_PAGES, so the
        // two would part at the first commit
        check(PIPE_SHM_VERSION == 6, "the protocol's number goes up with its messages");
        for (const uint32_t other : {5u, 7u}) {
            a.hdr()->version = other;
            bool mixed = false;
            try {
                PipeChan old;
                old.attach(path, 10, 1);
            } catch (const std::exception&) {
                mixed = true;
            }
            check(mixed, "a process of protocol 6 attaches to a file of protocol " + std::to_string(other));
        }
        a.hdr()->version = PIPE_SHM_VERSION;
        PipeChan same;
        same.attach(path, 10, 1);
    }
    // ---- 7: the reason a pair stopped for is there with the stop
    {
        auto said = [](const PipeChan& ch) {
            try {
                ch.check_stopped();
            } catch (const std::exception& e) {
                return std::string(e.what());
            }
            return std::string();
        };
        Slow why;
        {
            PipeChan a, b;
            a.create(path, small_layout(), 12);
            b.attach(path, 12, 1);
            std::string heard;
            std::atomic<bool> back{false};
            std::thread other([&] {   // looks all the time
                while ((heard = said(b)).empty()) {}
                back = true;
            });
            why.hold([&] { return back.load(); });
            a.fail(why.text);
            other.join();
            check(Slow::copied && !Slow::early, "the stop was told of before its reason was written");
            check(heard == "pipeline stage 0 stopped: " + why.text.substr(0, sizeof(PipeHdr::err) - 1), "the whole reason, not: " + heard.substr(0, 60));
        }
        // and one whose process is killed over it
        PipeChan a, b;
        a.create(path, small_layout(), 13);
        b.attach(path, 13, 1);
        const pid_t gone = fork();
        if (gone == 0) {
            const struct rlimit no_core = {0, 0};
            setrlimit(RLIMIT_CORE, &no_core);
            why.hold(nullptr);
            a.fail(why.text);
            _exit(0);
        }
        int st = 0;
        waitpid(gone, &st, 0);
        const auto t0 = std::chrono::steady_clock::now();
        const std::string none = said(b);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        check(WIFSIGNALED(st) && none == "pipeline stage 0 stopped: it did not get to say why" && s < 5,
              "a stop that never says why: '" + none.substr(0, 60) + "' after " + std::to_string(s) + " s");
        std::printf("a stop's reason: waited for while it is written, and for %.1f s when its process ended over it: %s\n", s, fails ? "FAIL" : "ok");
    }
    unlink(path.c_str());
    std::printf(fails ? "pipe_chan_test: %d failure(s)\n" : "pipe_chan_test: ok\n", fails);
    return fails ? 1 : 0;
}

int main() {
    try {
        return run();
    } catch (const std::exception& e) {
        std::printf("pipe_chan_test: FAILED: %s\n", e.what());
        return 1;
    }
}
