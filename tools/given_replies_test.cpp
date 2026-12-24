// Replies given beforehand (src/given_replies.hpp) in the real batch decoder, over the engine of two small tables that batch_together_test has: sampled and greedy lanes, with penalties and without, n-gram
// drafts and the draft layer's. What one load said another one says word for word, with other random numbers, other drafts and other company in its windows, and a draft stands exactly where it is the
// recorded word. Then the file: what is written down is read again, and what is no such file is refused.
#define main batch_together_main
#include "batch_together_test.cpp"
#undef main
#include "../src/given_replies.hpp"

#include <fstream>
#include <functional>

namespace {
struct Replay {
    long words = 0, stood = 0, refused = 0;   // drafts that stood, and such that a pick of the engine's own would have kept
};
// the lanes of c with `given` replies: each starts after `late` windows of the others, whose company changes that way
void replay(const Case& c, const std::vector<std::vector<int>>& given, uint64_t seed, bool together, Replay& sum) {
    const int n = (int) c.prompts.size();
    std::mt19937_64 r(seed);
    toy.together = together;
    toy.hist.assign((size_t) n, {});
    toy.read.assign((size_t) n, {});
    Engine e(no_model(), c.room, n);
    BatchDecoder dec(e, c.K, c.lookup, {EOS}, BatchDrafts::mtp);
    std::vector<BatchLane> lanes((size_t) n);
    std::vector<std::vector<int>> said((size_t) n);
    std::vector<int> late, going;
    for (int i = 0; i < n; ++i) late.push_back((int) (r() % 6));
    for (int t = 0; !going.empty() || std::any_of(late.begin(), late.end(), [&](int x) { return x >= t; }); ++t) {
        for (int i = 0; i < n; ++i) {
            if (late[(size_t) i] != t) continue;
            const std::vector<int>& q = c.prompts[(size_t) i];
            toy.hist[(size_t) i].assign(q.begin(), q.end() - 1);
            toy.read[(size_t) i].assign(q.size() - 1, true);
            toy.lanes = {i}, toy.counts = {1}, toy.win = {toy.hist[(size_t) i]};
            e.commit_rows({1});
            BatchLane& L = lanes[(size_t) i];
            L.given = &given[(size_t) i], L.given_from = q.size();
            L.start(i, c.s[(size_t) i], std::mt19937_64(r()), q);
            check(L.given == &given[(size_t) i], "a lane's start keeps its reply");
            going.push_back(i);
        }
        if (going.empty()) continue;
        std::shuffle(going.begin(), going.end(), r);
        std::vector<BatchLane*> on;
        std::vector<int> room, expect;
        for (int i : going) on.push_back(&lanes[(size_t) i]), room.push_back(c.limit[(size_t) i] - (int) said[(size_t) i].size());
        BatchDecoder::fit(on);
        for (size_t k = 0; k < going.size(); ++k) {
            const std::vector<int>&g = given[(size_t) going[k]], &d = on[k]->drafts;
            const size_t at = said[(size_t) going[k]].size();
            int a = 0;
            while (a < (int) d.size() && at + (size_t) a + 1 < g.size() && d[(size_t) a] == g[at + (size_t) a]) ++a;
            expect.push_back(std::min(a + 1, room[k]));
            sum.refused += (long) d.size() - a;
        }
        const auto got = dec.window(on, room, [&](int k, int t) { said[(size_t) on[(size_t) k]->lane].push_back(t); });
        std::vector<int> still;
        for (size_t k = 0; k < going.size(); ++k) {
            const size_t i = (size_t) going[k];
            check(got[k].n == expect[k], "a draft stands where it is the recorded word, and nowhere else: " + std::to_string(got[k].n) + " words and not " + std::to_string(expect[k]));
            sum.stood += got[k].n - 1;
            const bool all = said[i].size() == given[i].size();
            check(got[k].eos == (all && given[i].back() == EOS), "a reply ends where the recorded one did");
            if (!all) still.push_back(going[k]);
            else check(got[k].eos || (int) said[i].size() == c.limit[i], "it had all its words and nobody ended it");
        }
        going = still;
    }
    check(said == given, "other words than the recorded ones");
    for (const auto& s : said) sum.words += (long) s.size();
}

void decoder() {
    std::mt19937_64 r(29);
    Replay sum;
    long sampled = 0, others = 0;
    for (int k = 0; k < 600; ++k) {
        toy = Toy{};
        toy.make(8 + (int) (r() % 40), r(), 0.1f * (float) (r() % 8));
        Case c;
        const int n = 1 + (int) (r() % 6);
        for (int i = 0; i < n; ++i) {
            std::vector<int> q;
            for (int j = 0, m = 3 + (int) (r() % 40); j < m; ++j) q.push_back(1 + (int) (r() % (uint64_t) (toy.vocab - 1)));
            c.prompts.push_back(q);
            Sampling s;
            if (r() % 3) {
                s.temperature = 0.6f, s.top_p = 0.95f, ++sampled;
                if (r() % 2) s.pen_present = 0.8f, s.pen_last_n = 24;
            }
            c.s.push_back(s);
            c.limit.push_back(1 + (int) (r() % 60));
        }
        c.K = 1 + (int) (r() % 6), c.lookup = k % 3 ? 15 : 0, c.room = 4096;
        setenv("FNX_BATCH_FIXED", "-1", 1);
        const Played own = play(c, k % 2);
        for (const char* drafts : {"-1", "0", "3"}) {
            setenv("FNX_BATCH_FIXED", drafts, 1);
            replay(c, own.said, r(), r() % 2, sum);
        }
        // words that the model would hardly ever say: they stand all the same, and hardly a draft does
        std::vector<std::vector<int>> odd;
        for (int i = 0; i < n; ++i) {
            odd.emplace_back();
            for (int j = 0; j < c.limit[(size_t) i]; ++j) odd.back().push_back(1 + (int) (r() % (uint64_t) (toy.vocab - 1)));
        }
        Replay o;
        replay(c, odd, r(), false, o);
        others += o.words;
    }
    check(sampled > 1000 && sum.stood > 5000 && sum.refused > 5000 && others > 10000, "sampled lanes, drafts that stand and drafts that do not, all covered");
    std::printf("given_replies_test: %ld words of recorded replies and %ld of made-up ones, each as it was given; %ld drafts stood, %ld did not\n", sum.words, others, sum.stood, sum.refused);
}

std::string fails(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}
void settings(const char* in, const char* out, const char* sure) {
    for (const auto& [k, v] : {std::pair{"FNX_REPLIES_IN", in}, {"FNX_REPLIES_OUT", out}, {"FNX_REPLIES_CONFIRM", sure}}) v ? setenv(k, v, 1) : unsetenv(k);
}

void file() {
    const std::string path = "/tmp/given_replies_test." + std::to_string(getpid()), again = path + ".again";
    const auto ends = [](int t) { return t == EOS; };
    const auto write = [&](const std::string& text) { std::ofstream(path) << text; };
    const auto read = [&](const std::string& p) { std::ifstream f(p); return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); };
    const std::vector<int> a{1, 2, 3}, b{1, 2, 4}, longer{1, 2, 3, 3};
    const uint64_t ka = fnv(a.begin(), a.end()), kb = fnv(b.begin(), b.end()), kl = fnv(longer.begin(), longer.end());
    check(ka != kb && ka != kl && kb != kl, "a key for each prompt");
    const std::vector<int> big{248046, 7};
    check(LabReplies::hex(ka) == "fd1f0f4381eb0395" && LabReplies::hex(fnv(big.begin(), big.end())) == "b633c44600a7930f", "the key as a script would make it");
    for (const auto& [text, sum] : {std::pair<std::string, const char*>{"", "e3b0c44298fc1c14"}, {"abc", "ba7816bf8f01cfea"}, {std::string(1000, 'a'), "41edece42d63e8d9"}, {std::string(55, 'b'), "eb2c86e932179f4b"}, {std::string(56, 'b'), "a5fc6e203a4c2b65"}, {std::string(64, '\xff'), "8667e718294e9e0d"}})
        check(sha256_16(text) == sum, "the file's checksum, as sha256sum has it");
    const auto lines = [](const std::vector<std::string>& v) { std::string s; for (const auto& x : v) s += (s.empty() ? "" : "\n") + x; return s; };
    settings(nullptr, nullptr, nullptr);
    check(!LabReplies::from_env(100, ends), "nothing is set");
    // written down: each prompt's reply once, one that comes again has what it had, and a cancelled one may be the beginning of a longer one
    settings(nullptr, path.c_str(), "1");
    {
        const auto r = LabReplies::from_env(100, ends);
        check(!r->gives() && !r->reply_to(ka, 9), "a prompt's first reply is its own");
        const std::string end = " tokens, prompt 7 tokens, key ";
        check(lines(r->ended(ka, 7, {5, 6, EOS}, Finish::stop, nullptr)) == "reply written: 3" + end + LabReplies::hex(ka), "which one it was");
        const GivenReply* it = r->reply_to(ka, 9);
        check(it && it->words == std::vector<int>{5, 6, EOS}, "the second time it has the same");
        check(lines(r->ended(ka, 7, {5, 6, EOS}, Finish::stop, it)) == "fixed replies: this prompt came before and has the reply it had then, 3 tokens\nreply written: 3" + end + LabReplies::hex(ka) && !r->reply_to(ka, 2), "but not where that would not fit its limit");
        r->ended(kb, 7, {}, Finish::cancel, nullptr), r->ended(kb, 7, {7}, Finish::cancel, nullptr), r->ended(kb, 7, {7, 8}, Finish::length, nullptr), r->ended(kb, 7, {7}, Finish::cancel, nullptr);
        check(lines(r->summary()) == "fixed replies written: 2 replies, 5 tokens; cancelled: 0", lines(r->summary()));
        r->ended(kl, 7, {9}, Finish::length, nullptr);
        check(lines(r->ended(kl, 7, {8}, Finish::length, nullptr)).find("THIS FILE IS OF NO USE") != std::string::npos, "two at once that differ");
        r->ended(1, 7, {3}, Finish::cancel, nullptr);
        check(lines(r->summary()) == "fixed replies written: 4 replies, 7 tokens; cancelled: 1\nfixed replies: 1 came twice and differ: THIS FILE IS OF NO USE", lines(r->summary()));
    }
    const std::string all = read(path), ha = LabReplies::hex(ka), hb = LabReplies::hex(kb), hl = LabReplies::hex(kl);
    check(all == ha + " 3 stop 5,6,0\n" + hb + " 0 cancel -\n" + hb + " 1 cancel 7\n" + hb + " 2 length 7,8\n" + hl + " 1 length 9\n" + hl + " 1 length 8\n0000000000000001 1 cancel 3\n", all);
    check(fails([&] { LabReplies::from_env(100, ends); }).find("it must not be there yet") != std::string::npos, "a file is not written over");
    settings(path.c_str(), nullptr, "1");
    check(fails([&] { LabReplies::from_env(100, ends); }).find("has another reply already") != std::string::npos, "two replies to one prompt");
    // given: what is asked for, what is not in it, what cannot end as it did
    write(all.substr(0, all.find(hl)));
    settings(path.c_str(), again.c_str(), "1");
    {
        const auto r = LabReplies::from_env(100, ends);
        check(r->gives() && r->loaded() == "fixed replies: 2 replies, 5 tokens, checksum " + sha256_16(read(path)), r->loaded());
        const GivenReply* it = r->reply_to(ka, 3);
        check(it && lines(r->ended(ka, 7, it->words, it->end, it)) == "reply from the file: 3 tokens, prompt 7 tokens, key " + ha + "\nreply written: 3 tokens, prompt 7 tokens, key " + ha, "a reply that was given");
        check(fails([&] { r->reply_to(kl, 9); }).find("is not in FNX_REPLIES_IN: this load is void") != std::string::npos, "a prompt that is not there");
        check(fails([&] { r->reply_to(ka, 2); }).find("the request's limit is 2") != std::string::npos && fails([&] { r->reply_to(kb, 9); }).find("the request's limit is 9") != std::string::npos,
              "a limit with which it would end elsewhere");
        check(lines(r->summary()) == "replies from the file: 1 of 4 requests, 3 tokens; not in it: 3\nfixed replies never asked for: 1; tokens of the engine's own behind cancelled ones: 0\n"
                                     "fixed replies written: 1 replies, 3 tokens; cancelled: 0", lines(r->summary()));
    }
    write(ha + " 2 cancel 5,6\n" + hb + " 0 cancel -\n");
    settings(path.c_str(), nullptr, "1");
    {
        const auto r = LabReplies::from_env(100, ends);
        const GivenReply* it = r->reply_to(ka, 9);
        check(lines(r->ended(ka, 7, {5, 6, 8}, Finish::cancel, it)) == "reply from the file: 3 tokens, prompt 7 tokens, key " + ha + "\nfixed reply was a cancelled one, and its client left later this time: the last 1 tokens are the engine's own", "a client that leaves later");
        check(lines(r->ended(ka, 7, {5}, Finish::cancel, it)) == "reply from the file: 1 tokens, prompt 7 tokens, key " + ha + "\nfixed reply cut short, its client left: it has 2 tokens", "and sooner");
        std::vector<int> oi{70, 71, 72};
        const int rows[] = {5, 6, 71};
        check(give_words(it->words, 0, rows, 3, oi) == 1 && oi[0] == 5, "its first word; the draft behind it is another one");
        const int good[] = {4, 5, 6};
        check(give_words(it->words, 0, good, 3, oi) == 2 && oi[1] == 6, "no further than its end, though every draft stands");
        check(give_words(it->words, 2, rows, 3, oi) == 0 && oi[2] == 72, "behind its end the picks stay");
    }
    // what is no such file, and what would leak
    for (const auto& [text, why] : {std::pair<std::string, const char*>{"", "has no replies"}, {ha + " 1 stop\n", "not a key"}, {"8e4b 1 stop 0\n", "not a key"}, {ha + " 2 stop 5,0 6\n", "not a key"},
                                    {ha + " 3 stop 5,0\n", "2 words and not 3"}, {ha + " 1 over 5\n", "ends by"}, {ha + " 2 stop 5,100\n", "is not a token"}, {ha + " 2 stop 5,x\n", "is not a token"},
                                    {ha + " 3 stop 5,0,0\n", "goes on behind"}, {ha + " 2 stop 5,6\n", "do not go together"}, {ha + " 2 length 5,0\n", "do not go together"}, {ha + " 0 stop -\n", "0 words"}}) {
        write(text);
        check(fails([&] { LabReplies::from_env(100, ends); }).find(why) != std::string::npos, "refused: " + text + ": " + why);
    }
    for (const char* sure : {(const char*) nullptr, "0", "yes"}) {
        settings(path.c_str(), nullptr, sure);
        check(fails([&] { LabReplies::from_env(100, ends); }).find("set FNX_REPLIES_CONFIRM=1 beside them") != std::string::npos, "without the second setting");
    }
    settings((path + ".none").c_str(), nullptr, "1");
    check(fails([&] { LabReplies::from_env(100, ends); }).find("cannot open") != std::string::npos, "a file that is not there");
    settings(nullptr, nullptr, nullptr);
    std::remove(path.c_str()), std::remove(again.c_str());
}
}  // namespace

int main() {
    try {
        file();
        decoder();
    } catch (const std::exception& x) {
        std::fprintf(stderr, "given_replies_test: %s\n", x.what());
        return 1;
    }
    return 0;
}
