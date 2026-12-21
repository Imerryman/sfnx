// Run the real DS41 Session against deterministic windows, with no model load or GPU.
#include "../src/session.hpp"

#include <cstdio>
#include <cstdlib>

#if !FNX_DS41
#error "build this test with FNX_MODEL=ds41"
#endif

namespace {
using namespace fnx;

struct Window {
    std::vector<int> rows;
    std::vector<int> predictions;
    int committed = 1;
};

struct Options {
    int context = 64;
    int max_new = 2;
    bool speculate = true;
    bool cancel_after_first = false;
    std::optional<BlockDraft> block;
};

struct Expected {
    std::vector<int> output;
    Finish finish;
    int lookup_rounds;
    long drafts_accepted = 0;
};

struct Script {
    const char* name = "";
    std::vector<Window> windows;
    std::optional<BlockDraft> block;
    size_t verified = 0;
    int block_calls = 0;
} script;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(std::string(script.name) + ": " + message);
}
}  // namespace

namespace fnx {
// Link stand-ins for Engine and its unused model handles. Session itself is compiled
// from src/session.cpp and uses its normal read(), lookup, verification and commit path.
Gguf::Gguf(const std::string&) {}
Gguf::~Gguf() = default;
PleRows::~PleRows() = default;
Model::Model(const std::string& path, Load, Store*, const std::string*) : g(path) {}
Engine::Engine(Model& model, int context, int) : m_(model), max_ctx_(context) {}
Engine::~Engine() = default;

void Engine::use_lane(int lane) { require(lane == 0, "unexpected lane"); }
void Engine::set_images(const std::vector<Image>& images) { require(images.empty(), "unexpected images"); }
void Engine::reset() {
    require(pending_.empty(), "reset with an uncommitted window");
    history_.clear();
    pos_ = 0;
}

void Engine::prefill(const std::vector<int>& tokens, int) {
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    pos_ += (int) tokens.size();
}

std::vector<int> Engine::verify(const std::vector<int>& rows) {
    require(pending_.empty(), "verify with an uncommitted window");
    require(!rows.empty() && pos_ + (int) rows.size() <= max_ctx_, "verify exceeds context");
    require(script.verified < script.windows.size(), "unexpected verify call");
    const Window& w = script.windows[script.verified++];
    require(rows == w.rows, "unexpected verify rows");
    require(w.predictions.size() == rows.size(), "fixture needs one prediction per verify row");
    pending_ = rows;
    return w.predictions;
}

void Engine::commit(int n) {
    require(n > 0 && n <= (int) pending_.size(), "invalid commit length");
    require(n == script.windows[script.verified - 1].committed, "unexpected committed rows for this window");
    history_.insert(history_.end(), pending_.begin(), pending_.begin() + n);
    pos_ += n;
    pending_.clear();
}

BatchDrafts batch_drafts() { return script.block ? BatchDrafts::block : BatchDrafts::lookup; }
std::vector<BlockDraft> Engine::draft_block(const std::vector<int>& lanes, const std::vector<int>& anchors) {
    require(script.block && lanes == std::vector<int>{0} && anchors == std::vector<int>{12}, "unexpected block request");
    ++script.block_calls;
    return {*script.block};
}

bool Engine::ngram_reads_ahead() const { return false; }
void Engine::ngram_prefetch(const std::vector<int>&) const { throw std::logic_error("unexpected n-gram prefetch"); }
std::shared_ptr<Engine::SeqState> Engine::save_state(bool) { throw std::logic_error("unexpected save_state"); }
void Engine::load_state(const SeqState&) { throw std::logic_error("unexpected load_state"); }
size_t Engine::SeqState::total() const { throw std::logic_error("unexpected state size"); }
int Engine::draft(int, bool, int, const std::vector<int>&, int, const Penalties::Row*, bool) {
    throw std::logic_error("unexpected MTP draft");
}
std::vector<std::vector<std::pair<float, int>>> Engine::top_tokens(int, const Penalties&) {
    throw std::logic_error("unexpected sampled window");
}
}  // namespace fnx

namespace {
// Emitting 12 from the initial verify completes the repeated 10, 11, 12 suffix.
// lookup then offers the three earlier successors 20, 21, 22 on the next window.
// Accepting 20, 21 and predicting 30 then matches the opening 20, 21, 30.
const std::vector<int> prompt{20, 21, 30, 31, 32, 33, 10, 11, 12, 20, 21, 22, 10, 11};
const Window initial{{11}, {12}};
const Window rejected_lookup{{12, 20, 21, 22}, {30, 41, 42, 43}};
constexpr int eos = 99;

bool run(const char* name, GenStats& stats, std::vector<Window> windows, const Expected& expected,
         const Options& opts = {}) {
    script = {name, std::move(windows), opts.block};
    Model model("");
    Engine engine(model, opts.context);
    Session session(engine, 3, 3, {eos});
    session.speculate = opts.speculate;
    session.read(prompt, stats);
    const GenStats before = stats;
    std::vector<int> output;
    long offered = 0;
    for (const auto& w : script.windows) {
        offered += (long) w.rows.size() - 1;
    }
    Sampling sampling;
    sampling.seed = 0;
    std::atomic<bool> stop{false};
    const auto emit = [&](int token) {
        output.push_back(token);
        if (opts.cancel_after_first) stop.store(true);
    };
    const Finish result = session.generate(opts.max_new, sampling, emit, &stop, stats);
    require(result == expected.finish, "unexpected finish");
    require(output == expected.output, "unexpected emitted tokens");
    require(script.verified == script.windows.size(), "missing verify");
    require(engine.pos() == (int) (prompt.size() - 1 + expected.output.size()), "unexpected final commit position");
    require(script.block_calls == (opts.block ? 1 : 0), "unexpected block call count");
    require(stats.rounds - before.rounds == (int) script.windows.size(), "unexpected round count");
    require(stats.drafts_offered - before.drafts_offered == offered, "unexpected draft offer count");
    require(stats.drafts_accepted - before.drafts_accepted == expected.drafts_accepted, "unexpected accepted draft count");
    const int actual = stats.lookup_rounds - before.lookup_rounds;
    if (actual != expected.lookup_rounds) {
        std::fprintf(stderr, "%s: lookup_rounds delta %d, expected %d\n", name, actual, expected.lookup_rounds);
        return false;
    }
    std::printf("%s: PASS\n", name);
    return true;
}
}  // namespace

int main() {
    try {
        if (setenv("FNX_BLOCK_CONF", "0.7", 1) != 0) throw std::runtime_error("cannot set test block threshold");
        int failures = 0;
        GenStats stats;
        failures += !run("first lookup round, all drafts rejected at length", stats,
                         {initial, rejected_lookup}, {{12, 30}, Finish::length, 1});

        Options eos_opts;
        eos_opts.max_new = 8;
        eos_opts.block = BlockDraft{{31, .9f, {}}};  // one block draft loses to the three lookup drafts
        failures += !run("reused stats, lookup beats block and round emits EOS", stats,
                         {initial, {{12, 20, 21, 22}, {eos, 41, 42, 43}}}, {{12, eos}, Finish::stop, 1}, eos_opts);

        Options trailing_plain;
        trailing_plain.max_new = 3;
        failures += !run("lookup followed by a plain round", stats,
                         {initial, rejected_lookup, {{30}, {40}}}, {{12, 30, 40}, Finish::length, 1}, trailing_plain);

        Options two_lookups;
        two_lookups.max_new = 5;
        failures += !run("two lookup rounds with two accepted drafts in the first", stats,
                         {initial, {{12, 20, 21, 22}, {20, 21, 30, 43}, 3}, {{30, 31, 32, 33}, {40, 41, 42, 43}}},
                         {{12, 20, 21, 30, 40}, Finish::length, 2, 2}, two_lookups);

        Options plain;
        plain.speculate = false;
        failures += !run("speculation off even with a matching suffix", stats,
                         {initial, {{12}, {30}}}, {{12, 30}, Finish::length, 0}, plain);
        failures += !run("no matching suffix", stats,
                         {{{11}, {13}}, {{13}, {30}}}, {{13, 30}, Finish::length, 0});

        Options partial_ctx;
        partial_ctx.context = (int) prompt.size() + 2;
        failures += !run("one lookup draft survives context clipping", stats,
                         {initial, {{12, 20}, {30, 41}}}, {{12, 30}, Finish::length, 1}, partial_ctx);

        Options short_ctx;
        short_ctx.context = (int) prompt.size() + 1;
        short_ctx.max_new = 3;
        failures += !run("lookup clipped to zero at context boundary", stats,
                         {initial, {{12}, {20}}}, {{12, 20}, Finish::length, 0}, short_ctx);

        Options block_opts;
        block_opts.block = BlockDraft{{31, 1.f, {}}, {32, 1.f, {}}, {33, 1.f, {}}};
        failures += !run("block wins despite matching lookup", stats,
                         {initial, {{12, 31, 32, 33}, {30, 41, 42, 43}}}, {{12, 30}, Finish::length, 0}, block_opts);

        Options cancel;
        cancel.cancel_after_first = true;
        failures += !run("cancel after first emit, before lookup verify", stats,
                         {initial}, {{12}, Finish::cancel, 0}, cancel);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_session_test fixture: %s\n", e.what());
        return 2;
    }
}
