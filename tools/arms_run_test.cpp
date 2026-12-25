// The lab's run under several settings in turn (tools/arms_run.hpp), on the CPU: the real decoder over the engine of batch_together_test, two groups' windows in flight. Every pass writes the plan's text and
// begins where the first one began, so an arm that comes twice in a round has the same windows twice, each conversation is read once, and an arm's settings are gone behind its pass.
#define main batch_together_main
#include "batch_together_test.cpp"
#undef main   // (it renamed the toy's table of the model as well)
#include "arms_run.hpp"

#include <map>
#include <tuple>

namespace {
long checks = 0;
void want(bool ok, const std::string& what) { ++checks; check(ok, what); }
template <class F> std::string fails(F f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}
std::string file(const std::string& text) {
    static int n = 0;
    const std::string name = "/tmp/arms_run_test." + std::to_string(getpid()) + "." + std::to_string(n++);
    std::FILE* f = std::fopen(name.c_str(), "w");
    check(f && std::fputs(text.c_str(), f) >= 0 && !std::fclose(f), "a file");
    return name;
}

void the_plan() {
    const std::vector<int> t(100, 1);
    const auto tokens = [&](const std::string& f) { want(f == "/tmp/a.bin" || f == "/tmp/b.bin", "the files beside the plan, not " + f); return t; };
    const auto plan = [&](const std::string& text, const std::string& arms) { return arms_plan(file(text) + "," + arms, tokens); };
    const std::string two = "lane a.bin\nlane b.bin\n";
    const ArmsPlan p = plan("# a word\n\n" + two + "round any 8 20 30\nround think 10 - 90\n", "-,FNX_A=1+FNX_B=2:3,FNX_B=0");
    want(p.text.size() == 2 && p.rounds.size() == 2 && p.arms.size() == 3 && p.longest() == 100, "a plan");
    want(p.rounds[1].kind == "think" && p.rounds[1].words == 10 && p.rounds[1].at == std::vector<int>({-1, 90}), "a round where a lane has no part");
    want(p.arms[0].set.empty() && p.arms[1].set.size() == 2 && p.arms[1].set[1] == std::make_pair(std::string("FNX_B"), std::string("2,3")), "the arms' settings");
    const std::tuple<std::string, std::string, std::string> bad[] = {
        {two, "-", "has no round"}, {two + "round any 7 20 30\n", "-", "8 words or more"}, {two + "round any 8 20\n", "-", "1 places for 2 lanes"}, {two + "round any 8 20 30 40\n", "-", "more places than lanes"},
        {two + "round any 8 1 30\n", "-", "past 1 already"}, {two + "round any 8 20 30\nround any 8 19 30\n", "-", "past 19 already"}, {two + "round any 8 20 93\n", "-", "has 100 tokens"},
        {two + "round any 8 - -\n", "-", "nobody has a part"}, {two + "rounds\n", "-", "not 'rounds'"}, {two + "round any 8 20 30\nlane c.bin\n", "-", "before the first round"}, {two + "round any 8 20 30\n", "A=1", "not 'A=1'"},
        {two + "round any 8 20 x\n", "-", "past x already"}, {"times 0\n" + two + "round any 8 20 30\n", "-", "times 1 to 8"}};
    for (const auto& [text, arms, why] : bad) { const std::string said = fails([&, &text = text, &arms = arms] { plan(text, arms); }); want(said.find(why) != std::string::npos, "refused: " + why + ", not: " + said); }
    want(fails([&] { arms_plan("/tmp/x", tokens); }) == "arms=PLAN,ARM[,ARM...]" && fails([&] { arms_plan("/tmp/there/is/none,-", tokens); }).find("cannot read") != std::string::npos, "no arm, no plan");
    want(arms_order(3, 0) == std::vector<size_t>({0, 1, 2, 2, 1, 0}) && arms_order(3, 4) == std::vector<size_t>({1, 2, 0, 0, 2, 1}) && arms_order(2, 1, 2) == std::vector<size_t>({1, 0, 0, 1, 1, 0, 0, 1}), "there and back again");
    want(plan("times 3\n" + two + "round any 8 20 30\n", "-").times == 3 && p.times == 1, "so many times");
}

// texts of few words; the block source knows the next ones, each with the chance it says
void the_run() {
    std::mt19937_64 r(7);
    long taken = 0;
    for (int k = 0; k < 12; ++k) {
        const int lanes = 2 + k % 5, groups = 1 + k % 2;
        toy.make(9, (uint64_t) k + 1, 1.0f), toy.hist.assign((size_t) lanes, {}), toy.read.assign((size_t) lanes, {}), toy.fly.clear(), toy.flights = true, toy.read_tokens = 0;
        const int times = 1 + k % 3 / 2;
        std::string text = times > 1 ? "times 2\n" : "";
        std::vector<std::vector<int>> ids((size_t) lanes);
        for (int l = 0; l < lanes; ++l) {
            if (l && k % 3) {   // begins like an earlier one, to there
                const int o = (int) (r() % (uint64_t) l), c = 30 + (int) (r() % 90);
                ids[(size_t) l].assign(ids[(size_t) o].begin(), ids[(size_t) o].begin() + c), ids[(size_t) l].push_back(1 + ids[(size_t) o][(size_t) c] % 8);
            }
            for (int i = (int) ids[(size_t) l].size(); i < 700 + 10 * l; ++i) ids[(size_t) l].push_back(i > 60 && r() % 4 ? ids[(size_t) l][ids[(size_t) l].size() - 41] : 1 + (int) (r() % 8));
            text += "lane " + std::to_string(l) + "\n";
        }
        const int part = lanes > 2 ? lanes - 1 : 0;   // a lane that is not in the second round
        std::vector<long> reach((size_t) lanes, 0);
        for (int i = 0; i < 5; ++i) {
            text += "round any " + std::to_string(20 + 10 * i);
            for (int l = 0; l < lanes; ++l) {
                const int at = i == 4 ? 700 + 10 * l - 60 : 100 + 110 * i + l;   // (the last round ends with the conversations)
                if (i == 1 && l == part) text += " -";
                else text += " " + std::to_string(at), reach[(size_t) l] = at - 1;
            }
            text += "\n";
        }
        Engine e(no_model(), 4000, lanes);
        toy.blocks = [&](const std::vector<int>& on, const std::vector<int>& anchors) {
            std::vector<BlockDraft> out;
            for (size_t g = 0; g < on.size(); ++g) {
                const auto& t = ids[(size_t) on[g]];
                const size_t at = toy.hist[(size_t) on[g]].size();
                want(t[at] == anchors[g], "the drafter goes on from the lane's last word");
                BlockDraft b;
                for (size_t j = 1; j <= 5 && at + j < t.size(); ++j) {
                    const float c = .6f + .39f * (float) ((at * 7 + j * 3) % 10) / 10.f;
                    b.push_back({(at * 31 + j * 17) % 100 < (size_t) (100 * c) ? t[at + j] : 1 + (t[at + j] % 8), c, {}});
                }
                out.push_back(b);
            }
            return out;
        };
        const ArmsPlan p = arms_plan(file(text) + ",-,FNX_LOOKUP_AGREE=1,FNX_LOOKUP_SUPPORT=1,FNX_DRAFT_EXTRA=1", [&](const std::string& f) { return ids[(size_t) std::atoi(f.substr(f.rfind('/') + 1).c_str())]; });
        const std::string to = file("");
        std::FILE* f = std::fopen(to.c_str(), "w");
        Sampling s;
        s.temperature = k % 3 ? 0.6f : 0.f, s.top_p = 0.95f;
        setenv("FNX_LOOKUP_SUPPORT", "0", 1);
        arms_run(e, p, 5, 15, s, 1000, groups, f, 50);
        std::fclose(f);
        want(!std::getenv("FNX_LOOKUP_AGREE") && std::string(std::getenv("FNX_LOOKUP_SUPPORT")) == "0", "an arm's settings are gone behind it, and what was there before is back");
        long all = 0;
        for (int l = 0; l < lanes; ++l) {   // what an earlier one begins with as well, 50 tokens or more, and at most as much as either had to read before its first words
            size_t like = 0;
            for (int o = 0; o < l; ++o) {
                const auto &a = ids[(size_t) l], &b = ids[(size_t) o];
                const size_t c = (size_t) std::min({std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin(), (long) (99 + l), (long) (99 + o)});
                if (c >= 50) like = std::max(like, c);
            }
            all += reach[(size_t) l] - (long) like, taken += (long) like;
        }
        want(toy.read_tokens == all, "each conversation is read once: " + std::to_string(toy.read_tokens) + " tokens, not " + std::to_string(all));
        std::ifstream in(to);
        std::map<std::pair<int, std::string>, std::vector<std::string>> passes;   // round, arm: what each pass did, without its times
        int looks = 0, blocks = 0, lines = 0, extras = 0;
        bool end = false;
        for (std::string line; std::getline(in, line);) {
            end = line == "arms: 5 rounds of " + std::to_string(8 * times) + " passes, all of their text";
            if (line.rfind("arms pass ", 0)) continue;
            ++lines;
            std::istringstream w(line.substr(10));
            std::string kind, arm, ms, got, windows, rows, look, block, extra;
            int round, on, words, pass;
            w >> round >> kind >> on >> words >> pass >> arm >> ms >> got >> windows >> rows >> look >> block >> extra;
            const int more = std::atoi(extra.c_str() + 6);
            want(arm == "FNX_DRAFT_EXTRA=1" ? groups == 1 || lanes < 3 ? !more : true : !more, "rows more than planned only where they are asked for: " + line);
            extras += more;
            want(on == lanes - (round == 1 && lanes > part), "the round's lanes");
            std::istringstream g(got.substr(4));
            int n = 0;
            for (std::string x; std::getline(g, x, ',');) ++n, want(std::atoi(x.c_str()) >= words && std::atoi(x.c_str()) < words + 16, "a lane's time is that of the window with its last word: " + line);
            want(n == on, "each lane's words");
            looks += std::atoi(look.c_str() + 5), blocks += std::atoi(block.c_str() + 6);
            passes[{round, arm}].push_back(got + " " + windows + " " + rows + " " + look + " " + block);
        }
        want(end && lines == 40 * times && passes.size() == 20, "every pass has its line");
        int other = 0;
        for (const auto& [at, x] : passes) {
            want((int) x.size() == 2 * times && std::all_of(x.begin(), x.end(), [&, &x = x](const std::string& s) { return s == x[0]; }), "an arm that comes twice does the same twice: " + x[0] + " | " + x.back());
            other += x[0] != passes[{at.first, "-"}][0];
        }
        want((extras > 0) == (groups == 2 && lanes >= 3), "rows more than planned: " + std::to_string(extras));
        want(looks > 50 && blocks > 50 && other > 4, "lookups, blocks, and arms that differ: " + std::to_string(looks) + " " + std::to_string(blocks) + " " + std::to_string(other));
    }
    want(taken > 1000, "conversations that begin alike");
    toy.flights = false, toy.blocks = nullptr;
}
}  // namespace

int main() {
    try {
        the_plan();
        the_run();
        std::printf("arms_run_test: ok (%ld checks)\n", checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arms_run_test: %s\n", e.what());
        return 1;
    }
}
