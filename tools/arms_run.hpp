// fnx_run lanes_decode's run "arms=PLAN,ARM,ARM[,ARM...]", for settings that a BatchDecoder reads when it is made: every arm writes the same words of recorded conversations, from the same state, with the
// same experts in VRAM. So only their time differs, and that by little enough to see three parts in a thousand.
//
// PLAN, a text file: "times N" if the arms are to go there and back again N times (else once), "lane FILE" for each conversation (its token ids, beside the plan), then "round KIND WORDS AT AT .." for each round: where each lane's words begin (their first one's place in the
// conversation; "-": the lane has no part). A lane is read on to there, and its state kept; what two conversations begin with is read once. Then the arms, one after another and back again (A B C C B A, the next round B C A A C B), each of them from
// that state: windows of two groups in turn as the server has them (FNX_PIPE_GROUPS, 2 with stages), until every lane has WORDS words. A lane that has them goes on in its text, so that all write until the last one has them,
// and each lane's time is counted to the window that brought its last one. Before the first round of as many streams every arm runs once without being counted: the graphs are made then.
// ARM: "-", or NAME=VALUE+NAME=VALUE.. (":" where a value has a comma).
//
// A line for every pass: "arms pass ROUND KIND LANES WORDS PASS ARM ms=.. got=.. windows=N rows=N look=N,ROWS,KEPT,MISSED block=N,ROWS,KEPT extra=N,STOOD by=.. watched=.. wait=MS draft=MS gap=MS". ms, got: each lane's time to that window and the
// words it had then. look and block, only over the windows that begin before a lane has its words: windows with lookups or the block source's words, their drafts, those that stood, and the lookups
// of which none did. extra: rows more than planned (FNX_DRAFT_EXTRA), and those that stood; by: the same by what decided them, a word that the plan left out or one under the cut by the chance that it begins
// with, by both, by what the stream has seen, each early and late in its words; watched: words under the cut that were watched, the block's first one and later ones, and how many of them would have come. gap: the longest time from one window to the next. serve/ds41/arms_table.py makes the table.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/batch.hpp"
#include "../src/engine.hpp"

namespace fnx {

struct ArmsPlan {
    struct Round {
        std::string kind;
        int words = 0;
        std::vector<int> at;   // -1: no part in it
    };
    struct Arm {
        std::string name;
        std::vector<std::pair<std::string, std::string>> set;
    };
    std::vector<std::vector<int>> text;
    std::vector<Round> rounds;
    std::vector<Arm> arms;
    int times = 1;
    int longest() const {
        size_t n = 0;
        for (const auto& t : text) n = std::max(n, t.size());
        return (int) n;
    }
};

// what stands behind "arms=". tokens: a file's ids. Throws what is wrong with it: a lab asks before it loads the model
inline ArmsPlan arms_plan(const std::string& what, const std::function<std::vector<int>(const std::string&)>& tokens) {
    ArmsPlan p;
    std::vector<std::string> a;
    std::istringstream in(what);
    for (std::string x; std::getline(in, x, ',');) a.push_back(x);
    if (a.size() < 2) throw std::runtime_error("arms=PLAN,ARM[,ARM...]");
    for (size_t i = 1; i < a.size(); ++i) {
        ArmsPlan::Arm arm{a[i], {}};
        std::istringstream one(a[i] == "-" ? "" : a[i]);
        for (std::string x; std::getline(one, x, '+');) {
            const size_t eq = x.find('=');
            if (eq == std::string::npos || x.rfind("FNX_", 0)) throw std::runtime_error("arms: - or FNX_NAME=VALUE+FNX_NAME=VALUE.., not '" + a[i] + "'");
            std::string value = x.substr(eq + 1);
            std::replace(value.begin(), value.end(), ':', ',');
            arm.set.push_back({x.substr(0, eq), value});
        }
        p.arms.push_back(std::move(arm));
    }
    std::ifstream f(a[0]);
    if (!f) throw std::runtime_error("arms: cannot read " + a[0]);
    const size_t slash = a[0].rfind('/');
    const std::string folder = slash == std::string::npos ? "" : a[0].substr(0, slash + 1);
    std::vector<int> last;
    int n = 0;
    for (std::string line; std::getline(f, line);) {
        const auto wrong = [&](const std::string& why) { return std::runtime_error("arms: " + a[0] + " line " + std::to_string(n) + ": " + why); };
        ++n;
        std::istringstream w(line);
        std::string first;
        if (!(w >> first) || first[0] == '#') continue;
        if (first == "times") {
            if (!(w >> p.times) || p.times < 1 || p.times > 8) throw wrong("times 1 to 8");
        } else if (first == "lane") {
            std::string file;
            if (!(w >> file) || !p.rounds.empty()) throw wrong("lane FILE, all of them before the first round");
            p.text.push_back(tokens(folder + file)), last.push_back(2);
        } else if (first == "round") {
            ArmsPlan::Round r;
            if (!(w >> r.kind >> r.words) || r.words < 8) throw wrong("round KIND WORDS AT.., 8 words or more");
            for (std::string x; w >> x;) {
                const size_t lane = r.at.size();
                if (lane >= p.text.size()) throw wrong("more places than lanes");
                if (x == "-") { r.at.push_back(-1); continue; }
                const int at = std::atoi(x.c_str());
                if (at < last[lane]) throw wrong("lane " + std::to_string(lane) + " is past " + x + " already");
                if ((size_t) at + (size_t) r.words > p.text[lane].size()) throw wrong("lane " + std::to_string(lane) + " has " + std::to_string(p.text[lane].size()) + " tokens");
                r.at.push_back(at), last[lane] = at;
            }
            if (r.at.size() != p.text.size()) throw wrong(std::to_string(r.at.size()) + " places for " + std::to_string(p.text.size()) + " lanes");
            if (std::all_of(r.at.begin(), r.at.end(), [](int x) { return x < 0; })) throw wrong("nobody has a part in it");
            p.rounds.push_back(std::move(r));
        } else throw wrong("times, lane or round, not '" + first + "'");
    }
    if (p.rounds.empty()) throw std::runtime_error("arms: " + a[0] + " has no round");
    return p;
}

// the arms of a round's passes, there and back again so many times
inline std::vector<size_t> arms_order(size_t arms, size_t round, int times = 1) {
    std::vector<size_t> o;
    for (int t = 0; t < times; ++t) {
        for (size_t i = 0; i < arms; ++i) o.push_back((i + round) % arms);
        for (size_t i = arms; i-- > 0;) o.push_back((i + round) % arms);
    }
    return o;
}

struct ArmsPass {
    std::vector<double> ms;   // each lane's time to the window with its last word
    std::vector<int> got;     // the words it had then
    long windows = 0, rows = 0, look[4] = {}, block[3] = {};
    ExtraStats extra;
    double wait_ms = 0, draft_ms = 0, gap_ms = 0;
};

class ArmsRun {
public:
    ArmsRun(Engine& e, const ArmsPlan& p, int K, int LK, const Sampling& s, int seed, int groups) : e_(e), p_(p), K_(K), LK_(LK), s_(s), seed_(seed), groups_(groups), held_(p.text.size()) {
        while (e_.lanes() < (int) p.text.size()) e_.add_lane();
    }

    // Every lane to where its conversation is its own: one that begins like an earlier one, by `least` tokens or more, takes over what that one holds up to there. -> the tokens that nobody had to read again
    size_t open(size_t least = 4096) {
        const size_t n = p_.text.size();
        std::vector<size_t> first(n, 0), like(n, 0), from(n, n);   // so many before its first round's words; as many as lane from[l] begins with, too
        for (size_t l = 0; l < n; ++l)
            for (size_t r = p_.rounds.size(); r-- > 0;)
                if (p_.rounds[r].at[l] >= 0) first[l] = (size_t) p_.rounds[r].at[l] - 1;
        for (size_t l = 0; l < n; ++l)
            for (size_t k = 0; k < l; ++k) {
                size_t c = 0;
                while (c < std::min(first[l], first[k]) && p_.text[l][c] == p_.text[k][c]) ++c;
                if (c >= least && c > like[l]) like[l] = c, from[l] = k;
            }
        std::vector<std::shared_ptr<Engine::SeqState>> whole(n);
        size_t saved = 0;
        for (size_t l = 0; l < n; ++l) {
            if (!first[l]) continue;
            e_.use_lane((int) l);
            if (whole[l]) e_.load_state(*whole[l]), whole[l].reset(), saved += like[l];
            else e_.reset();
            std::vector<size_t> next;   // the lanes that go on from this one, by how much they have of it
            for (size_t k = l + 1; k < n; ++k)
                if (from[k] == l && like[k] >= (size_t) e_.pos()) next.push_back(k);
            std::sort(next.begin(), next.end(), [&](size_t a, size_t b) { return like[a] < like[b]; });
            for (size_t i = 0; i < next.size(); ++i) {
                to(l, like[next[i]]);
                whole[next[i]] = i && like[next[i]] == like[next[i - 1]] ? whole[next[i - 1]] : e_.save_state(true);
            }
        }
        return saved;
    }

    // The round's lanes read on to where their words begin
    void read(const ArmsPlan::Round& r) {
        for (size_t l = 0; l < r.at.size(); ++l) {
            if (r.at[l] < 0) continue;
            e_.use_lane((int) l);
            if (held_[l]) e_.load_state(*held_[l]);
            to(l, (size_t) r.at[l] - 1);
            held_[l] = e_.save_state(false);
        }
    }

    ArmsPass pass(const ArmsPlan::Round& r, const ArmsPlan::Arm& arm) {
        const Settings was(arm.set);
        const size_t n = r.at.size();
        std::vector<std::vector<int>> words(n);
        std::vector<BatchLane> bl(n);
        std::vector<int> on;
        BatchDecoder dec(e_, K_, LK_, {-1}, BatchDrafts::block);
        for (size_t l = 0; l < n; ++l) {
            if (r.at[l] < 0) continue;
            const auto& t = p_.text[l];
            e_.use_lane((int) l), e_.load_state(*held_[l]);
            words[l].assign(t.begin() + r.at[l], t.end());
            bl[l].start((int) l, s_, std::mt19937_64((uint64_t) (seed_ + (int) l)), std::vector<int>(t.begin(), t.begin() + r.at[l]));
            bl[l].given = &words[l], bl[l].given_from = (size_t) r.at[l];
            on.push_back((int) l);
        }
        ArmsPass out;
        out.ms.assign(n, -1), out.got.assign(n, 0);
        std::vector<int> got(n, 0);
        std::vector<std::vector<int>> group((size_t) std::max(1, std::min(groups_, (int) on.size())));
        for (size_t i = 0; i < on.size(); ++i) group[i * group.size() / on.size()].push_back(on[i]);
        struct Fly {
            size_t g = 0;
            std::vector<int> lanes, limit, offered;
            std::vector<char> look;
            BatchDecoder::Pending p;
        };
        std::deque<Fly> fly;
        const auto t0 = std::chrono::steady_clock::now();
        const auto since = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
        const auto launch = [&](size_t g) {
            Fly f;
            f.g = g;
            std::vector<BatchLane*> ls;
            for (const int l : group[g])
                if (const int left = (int) words[(size_t) l].size() - got[(size_t) l]; left > 0) ls.push_back(&bl[(size_t) l]), f.lanes.push_back(l), f.limit.push_back(left);
            if (ls.empty()) return;
            dec.fit(ls, f.limit);
            for (const BatchLane* x : ls) f.offered.push_back((int) x->drafts.size()), f.look.push_back(!x->block);
            f.p = dec.launch(ls, f.limit);
            fly.push_back(std::move(f));
        };
        double last = 0;
        const auto settle = [&] {
            Fly f = std::move(fly.front());
            fly.pop_front();
            const auto told = dec.settle(f.p, f.limit, [](int, int) {}, fly.empty() ? Beside{} : Beside{(int) fly.front().p.rows.size(), (int) fly.front().p.lanes.size()});
            ++out.windows, out.rows += dec.last_rows, out.wait_ms += dec.last_verify_ms, out.draft_ms += dec.last_draft_ms, out.gap_ms = std::max(out.gap_ms, since() - last), last = since();
            for (size_t i = 0; i < f.lanes.size(); ++i) {
                const size_t l = (size_t) f.lanes[i];
                const int d = f.offered[i], a = told[i].n - 1;
                if (d && got[l] < r.words) {
                    if (f.look[i]) ++out.look[0], out.look[1] += d, out.look[2] += a, out.look[3] += !a;
                    else ++out.block[0], out.block[1] += d, out.block[2] += a;
                }
                got[l] += told[i].n;
                if (got[l] >= r.words && out.ms[l] < 0) out.ms[l] = since(), out.got[l] = got[l];
            }
            return f.g;
        };
        const auto all = [&] { return std::all_of(on.begin(), on.end(), [&](int l) { return out.ms[(size_t) l] >= 0; }); };
        for (size_t g = 0; g < group.size(); ++g) launch(g);
        while (!fly.empty()) {
            const size_t g = settle();
            if (!all()) launch(g);
        }
        out.extra = dec.extra;
        for (const int l : on)
            if (!std::equal(bl[(size_t) l].ctx.begin(), bl[(size_t) l].ctx.end(), p_.text[(size_t) l].begin())) throw std::runtime_error("arms: lane " + std::to_string(l) + " did not write its text");
        return out;
    }

private:
    struct Settings {   // an arm's, for as long as its pass runs
        std::vector<std::pair<std::string, std::optional<std::string>>> all;
        explicit Settings(const std::vector<std::pair<std::string, std::string>>& set) {
            for (const auto& [name, value] : set) {
                const char* old = std::getenv(name.c_str());
                all.push_back({name, old ? std::optional<std::string>(old) : std::nullopt});
                setenv(name.c_str(), value.c_str(), 1);
            }
        }
        ~Settings() { for (auto it = all.rbegin(); it != all.rend(); ++it) it->second ? setenv(it->first.c_str(), it->second->c_str(), 1) : unsetenv(it->first.c_str()); }
        Settings(const Settings&) = delete;
        Settings& operator=(const Settings&) = delete;
    };
    void to(size_t l, size_t end) {   // the current lane, l, read on until it holds so many
        const auto& t = p_.text[l];
        if (end > (size_t) e_.pos()) e_.prefill(std::vector<int>(t.begin() + e_.pos(), t.begin() + (long) end), t[end]);
        if ((size_t) e_.pos() != end) throw std::runtime_error("arms: lane " + std::to_string(l) + " read to " + std::to_string(e_.pos()) + ", not " + std::to_string(end));
    }
    Engine& e_;
    const ArmsPlan& p_;
    int K_, LK_;
    Sampling s_;
    int seed_, groups_;
    std::vector<std::shared_ptr<Engine::SeqState>> held_;
};

inline std::string arms_line(size_t round, const ArmsPlan::Round& r, size_t pass, const std::string& arm, const ArmsPass& x) {
    std::string ms, got;
    int lanes = 0;
    char t[96];
    for (size_t l = 0; l < r.at.size(); ++l) {
        if (r.at[l] < 0) continue;
        std::snprintf(t, sizeof t, "%s%.2f", lanes ? "," : "", x.ms[l]), ms += t;
        got += (lanes ? "," : "") + std::to_string(x.got[l]), ++lanes;
    }
    std::string s = "arms pass " + std::to_string(round) + " " + r.kind + " " + std::to_string(lanes) + " " + std::to_string(r.words) + " " + std::to_string(pass) + " " + arm + " ms=" + ms + " got=" + got +
                    " windows=" + std::to_string(x.windows) + " rows=" + std::to_string(x.rows) + " look=";
    for (int i = 0; i < 4; ++i) s += (i ? "," : "") + std::to_string(x.look[i]);
    s += " block=";
    for (int i = 0; i < 3; ++i) s += (i ? "," : "") + std::to_string(x.block[i]);
    s += " extra=" + std::to_string(ExtraStats::all(x.extra.rows)) + "," + std::to_string(ExtraStats::all(x.extra.stood)) + " by=";
    for (size_t k = 0; k < ExtraStats::KINDS; ++k)
        for (size_t late = 0; late < 2; ++late) s += (k + late ? "," : "") + std::to_string(x.extra.rows[k][late]) + "/" + std::to_string(x.extra.stood[k][late]);
    std::snprintf(t, sizeof t, " watched=%ld/%.1f,%ld/%.1f", x.extra.watched[0], x.extra.came[0], x.extra.watched[1], x.extra.came[1]);
    s += t;
    std::snprintf(t, sizeof t, " wait=%.1f draft=%.1f gap=%.1f", x.wait_ms, x.draft_ms, x.gap_ms);
    return s + t;
}

inline void arms_run(Engine& e, const ArmsPlan& p, int K, int LK, const Sampling& s, int seed, int groups, std::FILE* to = stdout, size_t least = 4096) {
    ArmsRun run(e, p, K, LK, s, seed, groups);
    const auto t0 = std::chrono::steady_clock::now();
    const size_t saved = run.open(least);
    std::fprintf(to, "arms: %zu lanes opened in %.1f s, %zu tokens taken over from another lane\n", p.text.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), saved);
    std::fflush(to);
    std::vector<long> seen;
    for (size_t i = 0; i < p.rounds.size(); ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        run.read(p.rounds[i]);
        std::fprintf(to, "arms round %zu: read on in %.1f s\n", i, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        const auto lanes = std::count_if(p.rounds[i].at.begin(), p.rounds[i].at.end(), [](int x) { return x >= 0; });
        if (std::find(seen.begin(), seen.end(), lanes) == seen.end()) {
            seen.push_back(lanes);
            for (const auto& arm : p.arms) (void) run.pass(p.rounds[i], arm);
        }
        const auto order = arms_order(p.arms.size(), i, p.times);
        for (size_t k = 0; k < order.size(); ++k) std::fprintf(to, "%s\n", arms_line(i, p.rounds[i], k, p.arms[order[k]].name, run.pass(p.rounds[i], p.arms[order[k]])).c_str()), std::fflush(to);
    }
    std::fprintf(to, "arms: %zu rounds of %zu passes, all of their text\n", p.rounds.size(), 2 * p.arms.size() * (size_t) p.times);
    std::fflush(to);
}

}  // namespace fnx
