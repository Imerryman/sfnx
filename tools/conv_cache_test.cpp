// The conversation cache (Session::read) on the CPU: the real session over an engine that keeps nothing but the tokens. Every
// prompt read must leave exactly that prompt in the engine, and the test looks at where the read began and at what is parked
// then: a first message (system prompt and tools) stays for all conversations that begin with it, a parked conversation of
// which only the beginning is used stays whole, a state that two of them share counts once, the right one goes when the budget
// is short, and all of that holds when the cache changes while a conversation is loaded.
//
//   conv_cache_test   (make bin/conv_cache_test; no card, no model; not for Nano, whose prompts begin otherwise)
#include <algorithm>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/engine.hpp"
#include "../src/session.hpp"

using Tokens = std::vector<int>;

namespace {
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
[[noreturn]] void unused() { throw std::logic_error("a call that reading a prompt does not make"); }
fnx::Model& no_model() {   // the engine here never looks at its model
    alignas(fnx::Model) static char raw[sizeof(fnx::Model)];
    return *reinterpret_cast<fnx::Model*>(raw);
}
bool full = false;   // no pages for a conversation that is loaded
}  // namespace

// the engine's calls that a session makes. A state is one byte, so bytes count states
namespace fnx {
struct CardBuf {};
struct CardPool {};
Engine::Engine(Model& m, int max_ctx, int lanes) : m_(m), max_ctx_(max_ctx) { lanes_.resize((size_t) lanes); }
Engine::~Engine() = default;
Engine::SeqState::~SeqState() = default;
size_t Engine::SeqState::total() const { return 1; }
void Engine::use_lane(int i) { check(i == 0, "there is one lane"); }
void Engine::set_images(const std::vector<Image>&) {}
void Engine::reset() { pos_ = 0, history_.clear(); }
void Engine::prefill(const std::vector<int>& t, int) {
    history_.insert(history_.end(), t.begin(), t.end());
    pos_ = (int) history_.size();
}
std::shared_ptr<Engine::SeqState> Engine::save_state(bool kv) {
    auto s = std::make_shared<SeqState>();
    s->tokens = history_, s->kv = kv;
    return s;
}
void Engine::load_state(const SeqState& s) {
    check(s.kv || (s.tokens.size() <= history_.size() && std::equal(s.tokens.begin(), s.tokens.end(), history_.begin())),
          "a checkpoint loaded over another sequence");
    if (s.kv && on_pool_short) on_pool_short(0, 1);
    if (s.kv && full) throw Refused("no pages");
    history_ = s.tokens, pos_ = (int) history_.size();
}
bool Engine::ngram_reads_ahead() const { return false; }
void Engine::ngram_prefetch(const std::vector<int>&) const {}
std::vector<int> Engine::verify(const std::vector<int>&) { unused(); }
void Engine::commit(int) { unused(); }
std::vector<std::vector<std::pair<float, int>>> Engine::top_tokens(int, const Penalties&) { unused(); }
int Engine::draft(int, bool, int, const std::vector<int>&, int, const Penalties::Row*, bool) { unused(); }
}  // namespace fnx

namespace {
constexpr int TURN = 1, SYSTEM = 8678, USER = 2, MESSAGE = 1500;   // (SYSTEM: the role that src/session.cpp looks for)

struct Bench {
    fnx::Engine e{no_model(), 32768, 1};
    std::shared_ptr<fnx::ConvCache> cache = std::make_shared<fnx::ConvCache>();
    fnx::Session s{e, 4, 0, {0}, TURN, cache, 0};
    std::vector<fnx::CachedConv>& parked = cache->parked;
    Bench() { cache->budget = 1000; }

    int read(const Tokens& p) {   // -> where it began
        fnx::GenStats st;
        s.read(p, st);
        check(e.history() == Tokens(p.begin(), p.end() - 1), "the engine does not hold the prompt that was read");
        return st.reused;
    }
    fnx::CachedConv* find(const Tokens& p) {
        for (auto& c : parked)
            if (c.kv->tokens == Tokens(p.begin(), p.end() - 1)) return &c;
        return nullptr;
    }
    fnx::CachedConv* message() {
        for (auto& c : parked)
            if (c.first) return &c;
        return nullptr;
    }
    void drop(const fnx::CachedConv* c) { parked.erase(parked.begin() + (c - parked.data())); }
    size_t held() const { return s.cache_stats().bytes; }
};

Tokens more(Tokens p, int n, int who) {
    for (; n > 0; --n) p.push_back(3 + (who * 7 + (int) p.size()) % 90);
    return p;
}
Tokens turn(Tokens p, int n, int who) {
    p.push_back(TURN), p.push_back(USER);
    return more(p, n, who);
}
Tokens system(int message = MESSAGE) { return more({TURN, SYSTEM}, message - 2, 0); }
Tokens chat(int who, int n = 1600) { return turn(system(), n, who); }
Tokens other(int who) { return more({TURN, USER}, 1600, who); }   // no first message, nothing in common with the others

void first_message() {
    Bench b;
    check(b.read(chat(1)) == 0 && b.parked.size() == 1 && b.message(), "the first conversation parks its first message");
    const auto kv = b.message()->kv;
    for (int who = 2; who < 6; ++who) {
        b.s.park();
        while (b.parked.size() > 1) b.drop(&b.parked.back());   // nothing else to begin with
        check(b.read(chat(who)) == MESSAGE, "conversation " + std::to_string(who) + " begins behind the first message");
        check(b.message() && b.message()->kv == kv, "the first message is still there");
    }
    // what lives on the lane is an ordinary conversation, and is parked and brought back as one
    b.s.park();
    check(b.find(chat(5)) && !b.find(chat(5))->first, "a conversation that began with a first message is not one");
    check(b.read(turn(chat(5), 50, 5)) == (int) chat(5).size() - 1 && !b.find(chat(5)), "it goes on from its end and leaves the cache");
}

void only_the_beginning() {
    Bench b;
    // two long conversations with the same first 3,000 tokens and more, no first message of their own parked
    const Tokens one = turn(turn(other(1), 1500, 1), 4000, 1), two = turn(turn(other(1), 1500, 1), 4000, 2);
    const int shared = (int) turn(other(1), 1500, 1).size();
    b.read(one), b.read(other(3)), b.s.park();
    check(b.read(two) == shared, "it begins at the other one's checkpoint");
    check(b.find(one) && b.find(one)->used == 0, "the other one stays whole, the first to go");
    b.s.park();
    check(b.read(turn(one, 30, 1)) == (int) one.size() - 1, "and goes on from its end");
    // a short rest is not worth it: the same rule as for a conversation on the lane
    Bench c;
    const Tokens little = turn(other(1), 300, 1);
    c.read(little), c.read(other(3)), c.s.park();
    check(c.read(turn(other(1), 300, 2)) == (int) other(1).size() && !c.find(little), "a parked conversation that loses 300 tokens is let go");
}

void budget() {
    // who goes when one state is too many, after a read that began with the first message
    Bench b;
    b.read(chat(1)), b.s.park();
    b.drop(b.find(chat(1)));
    b.read(other(6)), b.s.park();
    check(b.read(chat(2)) == MESSAGE && b.parked.size() == 2, "the first message and another conversation");
    b.cache->budget = b.held() - 1;
    b.read(more(chat(2), 1, 2));
    check(b.message() && !b.find(other(6)), "the conversation goes, not the first message, which was used after it");
    // the one that only lent its beginning goes before an older one
    Bench c;
    const Tokens one = turn(turn(other(1), 1500, 1), 4000, 1);
    c.read(other(6)), c.read(one), c.s.park();
    c.read(turn(turn(other(1), 1500, 1), 4000, 2));
    check(c.find(one) && c.find(other(6)), "both are parked");
    c.cache->budget = c.held() - 1;
    c.read(more(turn(turn(other(1), 1500, 1), 4000, 2), 1, 2));
    check(!c.find(one) && c.find(other(6)), "the one that lent its beginning goes first");
    // a long first message has checkpoints inside, and the conversation on the lane has the same ones
    Bench d;
    d.read(turn(system(9000), 100, 1));
    check(d.message() && d.message()->ckpts.size() == 2, "a first message with two checkpoints inside");
    check(d.held() == 4, "four states: two that both have, the message, the checkpoint at its end; not " + std::to_string(d.held()));
}

void changes_while_loading() {
    // Loading may park another lane's conversation for its pages: the cache grows and the budget may drop any entry of it
    for (const bool gone : {false, true})
        for (const int kind : {0, 1, 2}) {   // 0 goes on from its end, 1 the first message, 2 only a checkpoint is used
            Bench b;
            b.read(chat(1)), b.s.park();
            if (kind != 1) b.drop(b.message());
            else b.drop(b.find(chat(1)));
            std::weak_ptr<fnx::Engine::SeqState> kv = b.parked[0].kv;
            fnx::CachedConv lane;
            lane.kv = std::make_shared<fnx::Engine::SeqState>();
            lane.kv->tokens = other(9), lane.len = lane.kv->tokens.size(), lane.used = 77;
            b.e.on_pool_short = [&](int, int) {
                b.parked.insert(b.parked.begin(), lane);
                if (gone) b.parked.erase(b.parked.begin() + 1);
                check(!kv.expired(), "nobody holds the state that is being loaded");
            };
            const std::string what = ", kind " + std::to_string(kind) + (gone ? ", gone" : "");
            const int from = b.read(kind ? chat(2, 3000) : turn(chat(1), 40, 1));
            check(from == (kind ? MESSAGE : (int) chat(1).size() - 1), "where it began" + what);
            check(b.parked[0].kv == lane.kv && b.parked[0].used == 77, "the other lane's conversation is untouched" + what);
            check(b.parked.size() == (size_t) (gone || !kind ? 1 : 2), "what is parked then" + what);
        }
    Bench b;
    b.read(chat(1)), b.s.park();
    const size_t had = b.parked.size();
    full = true;
    try {
        b.read(turn(chat(1), 40, 1));
        check(false, "a conversation loaded without pages");
    } catch (const fnx::Refused&) {
    }
    full = false;
    check(b.parked.size() == had && b.find(chat(1)), "a conversation without pages stays parked");
    check(b.read(turn(chat(1), 40, 1)) == (int) chat(1).size() - 1, "and is brought back later");
}
}  // namespace

int main() {
    try {
        first_message(), only_the_beginning(), budget(), changes_while_loading();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "conv_cache_test: FAILED: %s\n", e.what());
        return 1;
    }
    std::puts("conv_cache_test: ok");
}
