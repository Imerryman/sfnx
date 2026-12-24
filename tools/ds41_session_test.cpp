// Run the real DS41 Session and BatchDecoder against deterministic windows, with no model load or GPU.
#include "../src/batch.hpp"
#include "../src/ds41_admit_overlap.hpp"
#include "../src/ds41_bulk_flow.hpp"
#include "../src/ds41_bulk_lane.hpp"
#include "../src/ds41_prompt_pipeline.hpp"
#include "../src/ds41_verify_timing.hpp"
#include "lanes_decode_report.hpp"
#include "serve_sched.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <map>
#include <new>
#include <numeric>
#include <random>
#include <thread>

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
    bool empty_block = false;
} script;

// Only this exercise scripts chunk boundaries and checkpoint contents.
// All other tests retain their simple prefill and reject checkpoint saves.
struct PromptExercise {
    bool active = false, capable = true, leave_ticket = false, in_bulk = false;   // in_bulk: what the engine says of itself
    int bulk = 0;            // reads of so many rows and more go in bulk, chunks of 50
    bool stops_short = false;   // a bulk read that ends early though nobody asked it to
    bool no_memory = false;     // nor is there any, once it is through, for the history to grow
    bool loses_lane = false;    // a read in windows: its lane is lost behind the first of them, before its callback hears of it
    size_t room = 0;            // the positions there are pages for when a parked conversation comes back (0: enough)
    int outstanding = 0;
    std::vector<int> pair_starts, checkpoints, bulk_reads, bulk_limits;
    std::vector<int> prompt, parked, loaded;   // prompt: any tokens, not the count from one; positions whole states were saved at, and put back
} prompt_test;

struct BatchWindow {
    std::vector<int> lanes, counts, rows;
    bool finished = false;
};
std::map<Engine::Ticket, BatchWindow> pending;
Engine::Ticket next_ticket = 0;
std::vector<std::vector<int>> block_lanes;
std::function<float(int, int)> block_chance;   // what the block source states for a token at a place (none: certain)
std::function<double()> block_took;            // how long a pass of it took, ms, by the engine's clock (none: no time)
std::function<int(int, int)> block_says;       // its word for a place of a lane's text (none: counting on from the lane's next token)
std::function<int(int, int, int)> model_says;  // what the model's best token behind a row is: the row's lane, its place in the text, its token (none: the token and one)
std::function<std::vector<std::pair<float, int>>(int, int, const int*, int)> model_law;   // and its best with their scores: the lane, the lane's place, its rows, which of them
Engine::Ticket last_finished = 0;
constexpr int eos = 99;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(std::string(script.name) + ": " + message);
}

struct Interrupt {};   // a caller's progress that ends the read

// Prompts in line for the stages (FNX_DS41_READ_LINE). What becomes of their lanes is the engine's own (ds41_bulk_lane.hpp); the cards are the test's, which says when one has begun and when
// its rows are in its lane's ring, whichever lane is the current one by then.
struct OnWay {
    int lane = 0, from = 0;
    std::vector<int> tokens;
    bool begun = false, through = false;
};
std::map<long, OnWay> on_way;
long posted = 0;
std::atomic<size_t> no_memory_from{0};   // the next allocation of so many bytes or more fails (0: none does)

// What the cards hold of a lane's last rows: their tokens, each over the one RING rows before it. A saved state takes them along as they are.
constexpr int RING = 64;
std::map<int, std::vector<int>> rings;   // [lane]
std::map<const Engine::SeqState*, std::vector<int>> saved_rings;
void ring_rows(int lane, int from, const std::vector<int>& tokens, int first, int n) {
    auto& ring = rings[lane];
    ring.resize(RING, -1);
    for (int t = first; t < first + n; ++t) ring[size_t(from + t) % RING] = tokens[size_t(t)];
}
bool ring_holds(int lane, const std::vector<int>& history) {
    auto& ring = rings[lane];
    ring.resize(RING, -1);
    for (size_t t = history.size() > RING ? history.size() - RING : 0; t < history.size(); ++t)
        if (ring[t % RING] != history[t]) return false;
    return true;
}
}  // namespace

// (every allocation of this program: one of them may be made to fail)
void* operator new(std::size_t n) {
    if (const size_t from = no_memory_from; from && n >= from) {
        no_memory_from = 0;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace fnx {
// Link stand-ins for Engine and its unused model handles. Session itself is compiled
// from src/session.cpp and uses its normal read(), lookup, verification and commit path.
Gguf::Gguf(const std::string&) {}
Gguf::~Gguf() = default;
PleRows::~PleRows() = default;
Model::Model(const std::string& path, Load, Store*, const std::string*) : g(path) {}
Engine::Engine(Model& model, int context, int lanes) : m_(model), max_ctx_(context) {
    lanes_.resize((size_t) lanes);
    for (auto& lane : lanes_) lane.pages.push_back(0);
    rings.clear();
}
Engine::~Engine() = default;

void Engine::use_lane(int lane) {
    require(lane >= 0 && (size_t) lane < lanes_.size(), "unexpected lane");
    if (lane != cur_ && !pending_.empty()) throw std::runtime_error("use_lane: a window is not committed");   // (as the engine does)
    lanes_[cur_].pos = pos_, lanes_[cur_].history = std::move(history_);
    pos_ = lanes_[lane].pos, history_ = std::move(lanes_[lane].history);
    cur_ = lane;
}
void Engine::set_images(const std::vector<Image>& images) { require(images.empty(), "unexpected images"); }
void Engine::reset() {
    require(pending_.empty(), "reset with an uncommitted window");
    refuse_in_line("reset");
    history_.clear();
    pos_ = 0;
    lanes_[size_t(cur_)].read_to = 0;
}

bool Engine::can_pair_prompt() const {
    return prompt_test.active && prompt_test.capable && !on_prefill_chunk && !on_prefill_submitted && !dump;
}
bool Engine::reads_in_bulk() const { return prompt_test.in_bulk; }
int Engine::prompt_segment(size_t left) const {
    return can_pair_prompt() ? ds41::segment_rows(left, prompt_test.bulk, read_to() != 0) : 0;
}
int Engine::in_flight() const { return prompt_test.outstanding; }
void Engine::start_next() {}

void Engine::prefill(const std::vector<int>& tokens, int after) {
    const PromptPhase phase(*this);
    if (prompt_test.active) {
        const auto& p = prompt_test.prompt;
        if (p.empty()) require(tokens.front() == pos_ + 1 && after == pos_ + int(tokens.size()) + 1, "wrong segment or seed");
        else require(std::equal(tokens.begin(), tokens.end(), p.begin() + pos_) && after == p[size_t(pos_) + tokens.size()], "wrong segment or seed");
        require(!read_to() || pos_ + int(tokens.size()) >= read_to(), "a lane whose read was stopped is asked to stop before that read's end");   // (the engine's rule)
        require(ring_holds(cur_, history_), "a read goes on behind rows that are not the lane's own");
        if (!on_prefill_chunk && prompt_test.bulk && int(tokens.size()) >= prompt_test.bulk) {
            // The real read's order of things (ds41_bulk_flow.hpp) and what it does with the lane (ds41_bulk_lane.hpp), with nothing for the cards to do but to put its
            // rows into the ring. A chunk ends once the one before it has been told of, if anybody is.
            std::vector<int> chunks, at{0};
            for (int left = int(tokens.size()); left > 0; left -= chunks.back()) chunks.push_back(std::min(50, left)), at.push_back(at.back() + chunks.back());
            std::exception_ptr theirs;
            const int rows = bulk_on_lane(tokens, false, bulk_beside, [&](const std::function<bool()>& beside) {
                const int lane = cur_, from = pos_;
                std::atomic<int> told{0}, others{0};
                const auto wait = [](auto ready, const char* why) {
                    for (int ms = 0; !ready(); ++ms) {
                        if (ms == 5000) throw std::runtime_error(why);
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                };
                ds41::BulkWork work;
                work.free = work.embed = [](int) {};
                work.engram = [](int, int) {};
                work.first = [&](int, int c) { ring_rows(lane, from, tokens, at[size_t(c)], chunks[size_t(c)]); };
                work.second = [&](int c) {
                    wait([&] { return !bulk_through || told >= at[size_t(c)]; }, "a chunk is through and nobody says so");
                    if (beside && c + 1 == int(chunks.size())) wait([&] { return others > 0; }, "nobody else gets the cards");
                };
                work.go_on = [&] { return !prompt_test.stops_short && (!bulk_go_on || bulk_go_on()); };
                if (bulk_through) work.through = [&](int n) { told = n, bulk_through(n); };
                if (beside) work.beside = [&] { return ++others, beside(); };
                ds41::BulkFlow flow(chunks, 1, 2, 2, false);
                const int read = flow.run(work);
                if (flow.failed()) std::rethrow_exception(flow.failed());
                theirs = flow.beside_failed;
                if (prompt_test.no_memory) history_.shrink_to_fit(), no_memory_from = 10000;
                return at[size_t(read)];
            });
            prompt_test.bulk_reads.push_back(rows), prompt_test.bulk_limits.push_back(bulk_most);
            if (theirs) std::rethrow_exception(theirs);
            return;
        }
        if (!on_prefill_chunk) {
            require((tokens.size() == 64 || read_to()) && can_pair_prompt() && !in_flight(), "bad pair submission");
            { const PromptRows own(*this); refuse_window(cur_, "verify"); }   // (its windows)
            prompt_test.pair_starts.push_back(pos_);
            ring_rows(cur_, pos_, tokens, 0, int(tokens.size()));
            history_.insert(history_.end(), tokens.begin(), tokens.end());
            pos_ += int(tokens.size());
            prompt_test.outstanding = int(prompt_test.leave_ticket);
            return;
        }
        for (size_t i = 0; i < tokens.size();) {
            const int n = ds41::prompt_chunk(tokens.size() - i, 32);
            {
                const PromptRows own(*this);
                refuse_window(cur_, "verify");
                if (dump) dump_rows("R0", -1, n, 1, std::vector<float>(size_t(n)));
            }
            ring_rows(cur_, pos_ - int(i), tokens, int(i), n);
            history_.insert(history_.end(), tokens.begin() + i, tokens.begin() + i + n);
            pos_ += n;
            i += n;
            if (prompt_test.loses_lane) lanes_[size_t(cur_)].read_to = LANE_LOST;
            on_prefill_chunk(int(i));
        }
        return;
    }
    if (on_prefill_submitted) {
        // The real Session supplies the callback. Script a submission hook
        // that drains no decoder ticket, including the final short chunk.
        require(bool(on_prefill_chunk), "submission without a chunk boundary");
        const bool pipeline = ds41::prompt_pipeline_option(true);
        require(!ds41::chained_windows(pipeline, bool(on_prefill_chunk), true, false, tokens.size(), MAXT),
                "submission must bypass prompt chaining");
        for (size_t i = 0; i < tokens.size();) {
            const int n = ds41::prompt_chunk(tokens.size() - i, MAXT);
            on_prefill_submitted(n);
            history_.insert(history_.end(), tokens.begin() + i, tokens.begin() + i + n);
            pos_ += n;
            i += n;
            on_prefill_chunk(int(i));
        }
        return;
    }
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    pos_ += (int) tokens.size();
}

std::vector<int> Engine::verify(const std::vector<int>& rows) {
    refuse_window(cur_, "verify");   // (the engine's own question, stage_launch)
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

int Engine::line_least() const { return 33; }
int Engine::line_most() const { return 4096; }
long Engine::line_post(const std::vector<int>& tokens) {
    const auto& p = prompt_test.prompt;
    require(std::equal(tokens.begin(), tokens.end(), p.begin() + pos_) && pos_ + tokens.size() + 1 == p.size(), "a piece in line is all that is left of its prompt");
    require(ring_holds(cur_, history_), "a read goes on behind rows that are not the lane's own");
    refuse_half_read(cur_, "line_post");
    if (prompt_test.room && size_t(pos_) + tokens.size() > prompt_test.room) throw Refused("no pages for " + std::to_string(size_t(pos_) + tokens.size()));
    return line_lend(tokens, false, [&] {
        if (prompt_test.no_memory) throw std::bad_alloc();
        on_way[++posted] = {cur_, pos_, tokens};
        return posted;
    });
}
bool Engine::line_drop(long id) {
    if (on_way.at(id).begun) return false;
    on_way.erase(id), line_return(id);
    return true;
}
void Engine::line_book(long id) {
    require(pending_.empty() && pending.empty() && on_way.at(id).through, "booked beside a window, or on its way");
    on_way.erase(id), line_settle(id);
}

// Windows ahead of a lone reply's, and one draft call for several lanes: this engine says it has neither, and nobody may ask for one.
bool Engine::can_ahead() const { return false; }
bool Engine::drafts_lanes() { return false; }
bool Engine::ahead_fits(int) const { throw std::logic_error("unexpected window ahead"); }
bool Engine::ahead(const std::vector<int>&) { throw std::logic_error("unexpected window ahead"); }
void Engine::verify_launch(const std::vector<int>&) { throw std::logic_error("unexpected window in two parts"); }
std::vector<int> Engine::verify_finish() { throw std::logic_error("unexpected window in two parts"); }
void Engine::commit(int, bool) { throw std::logic_error("unexpected window in two parts"); }
std::vector<Engine::Drafted> Engine::draft_lanes(const std::vector<DraftAsk>&, bool, bool) { throw std::logic_error("unexpected shared draft"); }

BatchDrafts batch_drafts() { return script.block ? BatchDrafts::block : BatchDrafts::lookup; }
std::vector<BlockDraft> Engine::draft_block(const std::vector<int>& lanes, const std::vector<int>& anchors) {
    (void) block_requests(lanes, anchors);   // (the engine's own checks)
    if (script.block) {
        require(lanes == std::vector<int>{0} && anchors == std::vector<int>{12}, "unexpected block request");
        ++script.block_calls;
        return {*script.block};
    }
    block_lanes.push_back(lanes);
    std::vector<BlockDraft> out(lanes.size());
    if (script.empty_block) return out;
    for (size_t i = 0; i < lanes.size(); ++i)
        for (int j = 1; j <= 5; ++j) {
            const int word = block_says ? block_says(lanes[i], lane_pos(lanes[i]) + j) : anchors[i] + j;
            out[i].push_back({word, block_chance ? block_chance(word, j) : 1.f, {}});
        }
    last_draft_ms = block_took ? block_took() : 0.0;
    return out;
}

Engine::Ticket Engine::launch_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& rows) {
    require(!lanes.empty() && lanes.size() == counts.size() && rows.size() <= MAXT, "invalid verify shape");
    size_t total = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        refuse_window(lanes[i], "launch_rows");
        require(counts[i] > 0 && lane_pos(lanes[i]) + counts[i] <= max_ctx_, "invalid verify count");
        total += counts[i];
        for (const auto& window : pending)
            require(std::find(window.second.lanes.begin(), window.second.lanes.end(), lanes[i]) == window.second.lanes.end(),
                    "lane already in flight");
    }
    require(total == rows.size(), "row counts disagree with packed rows");
    pending.emplace(++next_ticket, BatchWindow{lanes, counts, rows});
    return next_ticket;
}

std::vector<int> Engine::finish(Ticket t) {
    BatchWindow& w = pending.at(t);
    require(!w.finished, "ticket finished twice");
    w.finished = true;
    last_finished = t;
    std::vector<int> out;
    for (size_t i = 0; i < w.lanes.size(); ++i)
        for (int j = 0; j < w.counts[i]; ++j) {
            const int token = w.rows[out.size()];
            out.push_back(model_says ? model_says(w.lanes[i], lane_pos(w.lanes[i]) + j, token) : token == 200 ? eos : token + 1);
        }
    return out;
}

void Engine::commit_rows(Ticket t, const std::vector<int>& keep) {
    const BatchWindow& w = pending.at(t);
    require(w.finished && keep.size() == w.lanes.size(), "commit without matching finish");
    for (size_t i = 0; i < keep.size(); ++i) {
        require(keep[i] > 0 && keep[i] <= w.counts[i], "commit exceeds verified rows");
        int& pos = w.lanes[i] == cur_ ? pos_ : lanes_[w.lanes[i]].pos;
        pos += keep[i];
    }
    pending.erase(t);
}

std::vector<int> Engine::verify_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& rows) {
    require(pending.empty(), "unexpected synchronous verify during flight");
    return finish(launch_rows(lanes, counts, rows));
}

void Engine::commit_rows(const std::vector<int>& keep) { commit_rows(next_ticket, keep); }
std::vector<std::vector<int>> Engine::held_layouts(const std::vector<int>&) const { return {}; }

bool Engine::ngram_reads_ahead() const { return false; }
void Engine::ngram_prefetch(const std::vector<int>&) const { throw std::logic_error("unexpected n-gram prefetch"); }
Engine::SeqState::~SeqState() = default;
std::shared_ptr<Engine::SeqState> Engine::save_state(bool kv) {
    if (!prompt_test.active || (kv && prompt_test.prompt.empty()) || in_flight()) throw std::logic_error("unexpected save_state");
    auto saved = std::make_shared<SeqState>();
    saved->tokens = history_, saved->read_to = lanes_[size_t(cur_)].read_to, saved->kv = kv;
    saved_rings[saved.get()] = rings[cur_];
    if (!kv) refuse_half_read(cur_, "save_state");   // (as the engine does)
    refuse_in_line("save_state");
    (kv ? prompt_test.parked : prompt_test.checkpoints).push_back(pos_);
    return saved;
}
void Engine::load_state(const SeqState& s) {
    if (prompt_test.prompt.empty()) throw std::logic_error("unexpected load_state");
    refuse_in_line("load_state");
    if (s.kv && on_pool_short) on_pool_short(cur_, 1);   // (room for its pages, as Qwen's and Nano's engines ask for it)
    if (s.kv && prompt_test.room && s.tokens.size() > prompt_test.room) throw Refused("no pages for " + std::to_string(s.tokens.size()));
    history_ = s.tokens;
    rings[cur_] = saved_rings.at(&s);
    pos_ = int(s.tokens.size());
    lanes_[size_t(cur_)].read_to = s.read_to;
    prompt_test.loaded.push_back(pos_);
}
size_t Engine::SeqState::total() const {
    if (!prompt_test.active) throw std::logic_error("unexpected state size");
    return tokens.size() * sizeof(int);
}
int Engine::draft(int, bool, int, const std::vector<int>&, int, const Penalties::Row*, bool) {
    throw std::logic_error("unexpected MTP draft");
}
std::vector<std::vector<std::pair<float, int>>> Engine::top_tokens(int, const Penalties&) {
    if (!model_law) throw std::logic_error("unexpected sampled window");
    const BatchWindow& w = pending.at(last_finished);
    std::vector<std::vector<std::pair<float, int>>> out;
    for (size_t i = 0; i < w.lanes.size(); ++i)
        for (int j = 0, r0 = (int) out.size(); j < w.counts[i]; ++j) out.push_back(model_law(w.lanes[i], lane_pos(w.lanes[i]), w.rows.data() + r0, j));
    return out;
}
}  // namespace fnx

namespace {
void test_idle_prompt_pairs() {
    script.name = "idle text pairs";
    const char* flag = "FNX_DS41_SERVER_PROMPT_PAIRS";
    unsetenv(flag);
    require(!ds41::server_prompt_pairs_option(false, true, 2), "new server mode must default off");
    setenv(flag, "0", 1);
    require(!ds41::server_prompt_pairs_option(false, true, 2), "off requires no capabilities");
    auto rejected = [&](const char* value, bool capable, bool overlap, int stride) {
        setenv(flag, value, 1);
        try { ds41::server_prompt_pairs_option(capable, overlap, stride); }
        catch (const std::runtime_error&) { return true; }
        return false;
    };
    for (const char* value : {"", "-1", "2", "1x"})
        require(rejected(value, true, false, 1), "accepted invalid prompt pair setting");
    require(rejected("1", false, false, 1) && rejected("1", true, true, 1) &&
            rejected("1", true, false, 2), "accepted unsupported server mode");
    require(ds41::server_prompt_pairs_option(true, false, 1), "server pair opt-in");
    unsetenv(flag);
    struct Slot { bool decoding = false, paused = false; };
    std::vector<Slot> slots(6);
    require(ds41::idle_text_prompt(true, false, slots) && !ds41::idle_text_prompt(false, false, slots)
            && !ds41::idle_text_prompt(true, true, slots), "wrong text or image eligibility");
    for (auto& slot : slots) {
        slot.decoding = true;
        require(!ds41::idle_text_prompt(true, false, slots), "decoder must keep ordinary cadence");
        slot = {false, true};
        require(!ds41::idle_text_prompt(true, false, slots), "paused slot must keep ordinary cadence");
        slot = {};
    }
    std::vector<int> input;
    for (int i = 1; i <= 166; ++i) input.push_back(i);
    for (int scenario = 0; scenario < 7; ++scenario) {
        prompt_test = {};
        prompt_test.active = true;
        prompt_test.capable = scenario != 1;
        prompt_test.leave_ticket = scenario == 6;
        Model model("");
        Engine engine(model, 256);
        if (scenario == 2) engine.dump = [](auto&&...) {};
        Session session(engine, 3, 3, {eos}, 248045, scenario == 3 ? 8192 : 0);
        GenStats stats;
        ReadHints hints;
        hints.pair_prompt = scenario != 0;
        if (scenario == 3) hints.keep = 70;
        std::vector<int> seen;
        auto progress = [&](int done, int total) {
            require(engine.pos() == done && !engine.in_flight() && total == 166 &&
                    std::vector<int>(input.begin(), input.begin()+done) == engine.history(),
                    "progress before drain or wrong prefix");
            seen.push_back(done);
            if (scenario == 4 && done == 64 && seen.size() == 1) throw Interrupt{};
        };
        if (scenario == 6) {
            bool fatal = false;
            try { session.read(input, stats, progress, hints); }
            catch (const std::runtime_error& e) { fatal = std::string(e.what()).find("did not settle") != std::string::npos; }
            require(fatal && seen.empty(), "reported progress with a live ticket");
            continue;
        }
        if (scenario == 4) {
            bool interrupted = false;
            try { session.read(input, stats, progress, hints); }
            catch (const Interrupt&) { interrupted = true; }
            require(interrupted && engine.pos() == 64 && !engine.on_prefill_chunk, "interrupted pair not drained");
        }
        session.read(input, stats, progress, hints);
        require(!engine.on_prefill_chunk && stats.reused == (scenario == 4 ? 64 : 0) && engine.pos() == 165,
                "prefix reuse or callback cleanup");
        if (scenario <= 2) {
            require(prompt_test.pair_starts.empty() && seen == std::vector<int>({32,64,96,128,160,165}),
                    "ordinary prefill cadence changed");
        } else if (scenario == 3) {
            require(prompt_test.pair_starts == std::vector<int>({0,70}) &&
                    seen == std::vector<int>({64,70,134,150,165}) &&
                    prompt_test.checkpoints == std::vector<int>({70}), "crossed checkpoint or misplaced tail");
        } else {
            require(prompt_test.pair_starts == std::vector<int>({0,64}) &&
                    seen == std::vector<int>({64,128,160,165}), "pair or tail progress");
        }
    }
    // Reads in bulk: 0 whole, 1 stopped between chunks and gone on with, 2 stopped and ended there, then read again, 3 short unasked
    for (int scenario = 0; scenario < 4; ++scenario) {
        prompt_test = {};
        prompt_test.active = true, prompt_test.bulk = 100, prompt_test.stops_short = scenario == 3;
        Model model("");
        Engine engine(model, 256);
        Session session(engine, 3, 3, {eos}, 248045, 0);
        GenStats stats;
        ReadHints hints;
        hints.pair_prompt = true;
        int asked = 0;
        // (asked once for every chunk behind the first, and once before that whether to look its rows up ahead)
        if (scenario == 1) hints.go_on = [&] { return ++asked != 4; }, hints.chunk_rows = [] { return 777; };
        if (scenario == 2) hints.go_on = [&] { return ++asked != 2; };
        std::vector<int> seen, told;
        hints.under_way = [&](int done, int all) { require(all == int(input.size()) && engine.pos() <= done, "how far a read under way is"), told.push_back(done); };
        const auto progress = [&](int done, int) {
            require(engine.pos() == done && std::vector<int>(input.begin(), input.begin() + done) == engine.history(), "progress is not what was read");
            seen.push_back(done);
            if (scenario == 2 && seen.size() == 1) throw Interrupt{};
        };
        bool ended = false, fatal = false;
        try { session.read(input, stats, progress, hints); }
        catch (const Interrupt&) { ended = true; }
        catch (const std::runtime_error& e) { fatal = std::string(e.what()).find("did not settle") != std::string::npos; }
        require(!engine.bulk_through && (scenario || told == std::vector<int>({0, 50, 100, 150})), "a long read says where it begins, and after every chunk how far it is");
        // (stopped behind a chunk, it may have told of that one's launch, and says the same again once its rows are held: twice, but never backwards)
        if (scenario == 1 || scenario == 2) require(std::is_sorted(told.begin(), told.end()) && (told.empty() || told.back() <= seen.at(0)), "a chunk's end, told and then held");
        require(!engine.bulk_go_on && !engine.bulk_most && ended == (scenario == 2) && fatal == (scenario == 3), "how a bulk read ended");
        require(prompt_test.bulk_limits.front() == (scenario == 1 ? 777 : 0), "a chunk's rows as the caller wants them");
        if (scenario == 3) continue;
        if (scenario == 2) {
            require(engine.pos() == 50 && seen == std::vector<int>({50}), "a stopped bulk read keeps its first chunk");
            told.clear();   // (the first may have said that its chunk was through before it was to stop, or not)
            session.read(input, stats, progress, hints);
            require(stats.reused == 50 && told == std::vector<int>({50, 100, 150}), "what a stopped bulk read left is used again, and the read says so");
        }
        const std::vector<int> want = scenario == 0 ? std::vector<int>{165} : scenario == 1 ? std::vector<int>{100, 165} : std::vector<int>{50, 165};
        require(engine.pos() == 165 && seen == want, "a bulk read's progress");
        require(prompt_test.bulk_reads == (scenario == 0 ? std::vector<int>{165} : scenario == 1 ? std::vector<int>{100} : std::vector<int>{50, 115}), "rows read in bulk");
    }
    {   // What a conversation cache keeps of bulk reads. A system message of 18,500 tokens, two conversations behind it, a turn of the second.
        constexpr int USER = 128803;
        const auto prompt = [&](int salt, int more) {
            std::vector<int> p{0, 128799};
            while (p.size() < 18500) p.push_back(1000 + int(p.size()) % 7000);
            p.push_back(USER);
            while (p.size() < 18900) p.push_back(9000 + salt + int(p.size()) % 5000);
            if (more) {
                p.push_back(USER);
                for (int i = 0; i < more; ++i) p.push_back(20000 + i);
            }
            return p;
        };
        prompt_test = {};
        prompt_test.active = prompt_test.in_bulk = true, prompt_test.bulk = 100;
        Model model("");
        Engine engine(model, 32768);
        Session session(engine, 3, 3, {eos}, USER, size_t(1) << 30);
        ReadHints hints;
        hints.pair_prompt = true;
        const auto progress = [](int, int) {};
        const auto read = [&](const std::vector<int>& p) {
            prompt_test.prompt = p, prompt_test.checkpoints = prompt_test.parked = prompt_test.loaded = prompt_test.bulk_reads = {};
            GenStats stats;
            session.read(p, stats, progress, hints);
            require(engine.history() == std::vector<int>(p.begin(), p.end() - 1), "the lane holds the prompt");
            return stats.reused;
        };
        // the lane holds the text's first token, as after a warm-up: the message is kept all the same, with one stop inside
        read({0, 5});
        require(read(prompt(1, 0)) == 1 && prompt_test.parked == std::vector<int>({18500}) && prompt_test.checkpoints == std::vector<int>({8192, 18500}), "a system message kept on its own");
        // another conversation: starts behind the message
        require(read(prompt(2, 0)) == 18500 && prompt_test.loaded == std::vector<int>({18500}), "a second conversation behind the same system message");
        // its next turn: no window of its own for the few tokens before the message, and what is read is read at once
        require(read(prompt(2, 150)) == 18899 && prompt_test.checkpoints == std::vector<int>({18899}) && prompt_test.bulk_reads == std::vector<int>({151}), "a turn read at once");
        // the turn asked anew: from where the lane was before it
        auto anew = prompt(2, 150);
        anew[18950] = 7;
        require(read(anew) == 18899 && prompt_test.loaded == std::vector<int>({18899}), "a turn asked again");
    }
    {   // Four lanes on one cache, as a server's slots are. The system message is there for every conversation that starts with it, not for the first alone;
        // its states count once, and go when the budget wants their bytes.
        constexpr int USER = 128803;
        const auto prompt = [&](int salt, int more) {
            std::vector<int> p{0, 128799};
            while (p.size() < 18500) p.push_back(1000 + int(p.size()) % 7000);
            p.push_back(USER);
            while (p.size() < 18900) p.push_back(9000 + salt + int(p.size()) % 5000);
            for (int i = 0; i < more; ++i) p.push_back(i ? 20000 + i : USER);
            return p;
        };
        prompt_test = {};
        prompt_test.active = prompt_test.in_bulk = true, prompt_test.bulk = 100;
        Model model("");
        Engine engine(model, 32768, 4);
        const auto cache = std::make_shared<ConvCache>();
        cache->budget = size_t(1) << 30;
        std::vector<std::unique_ptr<Session>> lane;
        for (int l = 0; l < 4; ++l) lane.push_back(std::make_unique<Session>(engine, 3, 3, std::vector<int>{eos}, USER, cache, l));
        ReadHints hints;
        hints.pair_prompt = true;
        const auto read = [&](int l, const std::vector<int>& p) {
            prompt_test.prompt = p, prompt_test.checkpoints = prompt_test.parked = prompt_test.loaded = prompt_test.bulk_reads = {};
            GenStats stats;
            lane[size_t(l)]->read(p, stats, [](int, int) {}, hints);
            require(engine.lane() == l && engine.history() == std::vector<int>(p.begin(), p.end() - 1), "the lane holds the prompt");
            return stats.reused;
        };
        using Tokens = std::vector<int>;
        require(read(0, prompt(1, 0)) == 0 && prompt_test.parked == Tokens({18500}) && cache->parked.size() == 1, "the first conversation leaves the system message in the cache");
        const std::weak_ptr<Engine::SeqState> message = cache->parked[0].kv, inside = cache->parked[0].ckpts.at(0);
        for (int l = 1; l < 4; ++l) {
            require(read(l, prompt(l + 1, 0)) == 18500 && prompt_test.loaded == Tokens({18500}) && prompt_test.bulk_reads == Tokens({399}), "every other starts behind it");
            require(cache->parked.size() == 1 && cache->parked[0].kv == message.lock() && prompt_test.parked.empty(), "and leaves it there");
            require(lane[size_t(l)]->cache_stats().bytes == (18500 + 8192 + 18500) * sizeof(int), "a state shared by all is counted once, the first lane's own at the message's end with it");
        }
        // a conversation that comes back leaves the cache as ever, for the lane it goes on in: one copy of it
        lane[1]->park();
        require(cache->parked.size() == 2 && read(1, prompt(2, 150)) == 18899 && cache->parked.size() == 1 && cache->parked[0].kv == message.lock(), "a conversation brought back");
        // another one parked that has the same message's end for a checkpoint, and stands before it in the list: the message is taken, not that one
        lane[0]->park();
        std::swap(cache->parked[0], cache->parked[1]);
        lane[3]->park();
        cache->parked.pop_back();
        require(read(3, prompt(5, 0)) == 18500 && prompt_test.loaded == Tokens({18500}) && cache->parked.size() == 2 && cache->parked[1].kv == message.lock(), "the message on its own first");
        require(read(0, prompt(1, 150)) == 18899 && cache->parked.size() == 1, "the other conversation is all there");
        // eviction: the message goes, with what is inside it once no lane has that either
        cache->budget = 1;
        read(2, prompt(3, 150));
        require(cache->parked.empty() && message.expired() && inside.expired(), "the budget takes the message, and what every lane has of it");
        for (auto& s : lane) s->park();
        require(cache->parked.empty() && inside.expired() && lane[0]->cache_stats().bytes == 0, "and nothing of it is left");
        // Without the message there: a checkpoint at its end in another conversation does as well, and that one, 3,400 tokens longer, stays parked whole
        cache->budget = size_t(1) << 30;
        read(0, prompt(1, 3000));
        lane[0]->park();
        cache->parked.erase(cache->parked.begin());
        require(cache->parked.size() == 1 && read(1, prompt(2, 0)) == 18500 && prompt_test.loaded == Tokens({21899, 18500}) && cache->parked.size() == 1, "a beginning shared with a parked conversation");
        const auto other = [](int n) { std::vector<int> p; for (int i = 0; i < n; ++i) p.push_back(40000 + i); return p; };
        read(2, other(5000));
        lane[2]->park();
        require(read(0, prompt(1, 3100)) == 21899 && cache->parked.size() == 1, "which goes on where it was");
        // the same with the budget short: it goes before one that nobody has asked for since
        lane[0]->park();
        cache->budget = size_t(60000) * sizeof(int);
        require(read(3, prompt(4, 0)) == 18500 && cache->parked.size() == 1 && cache->parked[0].kv->tokens.size() == 4999, "a conversation only begun from goes first");
    }
    {   // One budget for all lanes, a state that ends short of the end, and one where nothing was left to read
        constexpr int USER = 128803;
        const auto prompt = [&](int salt, int turn, int n) {   // no system message: nothing of these is parked on its own
            std::vector<int> p;
            for (int i = 0; i < n; ++i) p.push_back(40000 + salt * 10000 + i);
            if (turn) p[size_t(turn)] = USER;
            return p;
        };
        prompt_test = {};
        prompt_test.active = prompt_test.in_bulk = true, prompt_test.bulk = 100;
        Model model("");
        Engine engine(model, 32768, 4);
        const auto cache = std::make_shared<ConvCache>();
        cache->budget = size_t(1) << 30;
        std::vector<std::unique_ptr<Session>> lane;
        for (int l = 0; l < 4; ++l) lane.push_back(std::make_unique<Session>(engine, 3, 3, std::vector<int>{eos}, USER, cache, l));
        ReadHints hints;
        hints.pair_prompt = true;
        const auto read = [&](int l, const std::vector<int>& p) {
            prompt_test.prompt = p, prompt_test.checkpoints = prompt_test.parked = prompt_test.loaded = prompt_test.bulk_reads = {};
            GenStats stats;
            lane[size_t(l)]->read(p, stats, [](int, int) {}, hints);
            require(engine.lane() == l && engine.history() == std::vector<int>(p.begin(), p.end() - 1), "the lane holds the prompt");
            return stats.reused;
        };
        // 10,000 tokens with a checkpoint at 9,000, parked. Another prompt leaves it after 9,500: it begins at the checkpoint, and the conversation is all there when it
        // comes back, though only 999 tokens lie behind that
        const auto first = prompt(1, 9000, 10000);
        require(read(0, first) == 0 && lane[0]->checkpoint_within(9999) == 9000, "a checkpoint at the last message");
        lane[0]->park();
        auto other = first;
        for (size_t i = 9500; i < other.size(); ++i) other[i] = 7;
        require(cache->parked.size() == 1 && read(1, other) == 9000 && cache->parked.size() == 1 && cache->parked[0].len == 9999, "a conversation another one begins from, a little before its end");
        auto on = first;
        for (int i = 0; i < 200; ++i) on.push_back(i ? 30000 + i : USER);
        require(read(2, on) == 9999 && cache->parked.empty(), "goes on where it was");
        // the checkpoints of all lanes are in the budget: two that would fit one by one
        for (auto& s : lane) s = nullptr;
        require(cache->live.empty(), "sessions that are gone have nothing there");
        cache->parked.clear();
        for (int l = 0; l < 4; ++l) lane[size_t(l)] = std::make_unique<Session>(engine, 3, 3, std::vector<int>{eos}, USER, cache, l), lane[size_t(l)]->prompt_checkpoint = true, engine.use_lane(l), engine.reset();
        cache->budget = size_t(7500) * sizeof(int);
        read(0, prompt(2, 0, 5000));
        require(lane[0]->checkpoint_within(4999) == 4999, "one of 4,999 tokens fits");
        read(1, prompt(3, 0, 5000));
        require(lane[1]->checkpoint_within(4999) == 4999 && !lane[0]->checkpoint_within(4999), "of two the one read last stays");
        require(lane[0]->cache_stats().bytes <= cache->budget && lane[1]->cache_stats().bytes == lane[0]->cache_stats().bytes, "whoever is asked, the same bytes, within the budget");
        // the end of a prompt that the lane held already is kept, too
        cache->budget = size_t(1) << 30;
        const auto held = prompt(4, 0, 6000);
        lane[2]->prompt_checkpoint = false;
        read(2, held);
        require(!lane[2]->checkpoint_within(5999), "not asked for");
        lane[2]->prompt_checkpoint = true;
        require(read(2, held) == 5999 && lane[2]->checkpoint_within(5999) == 5999 && prompt_test.checkpoints == std::vector<int>({5999}), "nothing to read, and its end is kept");
        require(read(2, held) == 5999 && prompt_test.checkpoints.empty(), "once");
    }
    // FNX_SHARED_CHECKPOINT: conversations that go on alike far into the first user's text. The second stops where they part, and the third begins there
    for (const bool on : {false, true}) {
        constexpr int USER = 128803, ANSWER = 128804;
        const auto prompt = [&](int salt, int same) {   // the system message to 18,500, the user's text: `same` tokens like everybody's and 400 of its own
            std::vector<int> p{0, 128799};
            while (p.size() < 18500) p.push_back(1000 + int(p.size()) % 7000);
            p.push_back(USER);
            while (int(p.size()) < 18500 + same) p.push_back(9000 + int(p.size()) % 5000);
            for (int i = 0; i < 400; ++i) p.push_back(20000 + 1000 * salt + i);
            return p;
        };
        prompt_test = {};
        prompt_test.active = prompt_test.in_bulk = true, prompt_test.bulk = 100;
        Model model("");
        Engine engine(model, 32768, 4);
        const auto cache = std::make_shared<ConvCache>();
        cache->budget = size_t(1) << 30;
        std::vector<std::unique_ptr<Session>> lane;
        for (int l = 0; l < 4; ++l) lane.push_back(std::make_unique<Session>(engine, 3, 3, std::vector<int>{eos}, USER, cache, l)), lane.back()->shared_checkpoint = on;
        ReadHints hints;
        hints.pair_prompt = true;
        const auto read = [&](int l, const std::vector<int>& p) {
            prompt_test.prompt = p, prompt_test.checkpoints = prompt_test.parked = prompt_test.loaded = prompt_test.bulk_reads = {};
            GenStats stats;
            lane[size_t(l)]->read(p, stats, [](int, int) {}, hints);
            require(engine.lane() == l && engine.history() == std::vector<int>(p.begin(), p.end() - 1), "the lane holds the prompt");
            return stats.reused;
        };
        using Tokens = std::vector<int>;
        constexpr int ALIKE = 18500 + 3000 - 16;
        require(read(0, prompt(1, 3000)) == 0 && prompt_test.parked == Tokens({18500}) && cache->parked.size() == 1, "the first of them");
        require(read(1, prompt(2, 3000)) == 18500 && prompt_test.bulk_reads == (on ? Tokens({2984, 415}) : Tokens({3399})), "the second, its like in another lane");
        require(prompt_test.parked == (on ? Tokens({ALIKE}) : Tokens({})) && cache->parked.size() == (on ? 2u : 1u), "leaves what both begin with in the cache");
        require(read(2, prompt(3, 3000)) == (on ? ALIKE : 18500) && prompt_test.bulk_reads == (on ? Tokens({415}) : Tokens({3399})), "the third starts there");
        require(prompt_test.parked.empty() && cache->parked.size() == (on ? 2u : 1u), "and leaves it there");
        // one that parts from them earlier, by more than it takes to pay
        require(read(3, prompt(4, 2000)) == 18500 && prompt_test.parked == (on ? Tokens({20484}) : Tokens({})), "one that parts earlier");
        if (!on) continue;
        // a reply that came back changed after 1,500 tokens: whoever it is, nobody else begins like that
        auto turn = prompt(2, 3000);
        turn.push_back(ANSWER);
        for (int i = 0; i < 1600; ++i) turn.push_back(30000 + i);
        require(read(1, turn) == 21899, "its next turn");
        turn[turn.size() - 100] = 7;
        const size_t parked = cache->parked.size();
        read(1, turn);
        require(prompt_test.parked.empty() && prompt_test.loaded == Tokens({ALIKE}) && cache->parked.size() == parked, "a reply that came back changed");
        {   // the longest match goes on into the reply, and must not hide the one that parts within the user's text
            const auto fresh = std::make_shared<ConvCache>();
            fresh->budget = size_t(1) << 30;
            for (int l = 0; l < 4; ++l) lane[size_t(l)] = std::make_unique<Session>(engine, 3, 3, std::vector<int>{eos}, USER, fresh, l), engine.use_lane(l), engine.reset();
            const auto answered = [&](int own) {
                auto p = prompt(9, 3000);
                p.push_back(ANSWER);
                for (int i = 0; i < 300; ++i) p.push_back(i < 50 ? 31000 + i : own + i);
                return p;
            };
            read(0, prompt(8, 3000)), read(1, answered(32000));
            require(fresh->parked.size() == 1, "the system message, nobody asked for more");
            lane[2]->shared_checkpoint = true;
            require(read(2, answered(33000)) == 18500 && prompt_test.parked == Tokens({ALIKE}) && fresh->parked.size() == 2, "the longest match that a third one can begin from");
        }
    }
    // A read stopped half way through a system message of 7,500 tokens. Then: 0 the same prompt again, 1 a shorter one, 2 another conversation in its lane first
    for (int then = 0; then < 3; ++then) {
        constexpr int USER = 128803;
        const auto prompt = [&](size_t system, size_t turn, size_t n, int salt) {
            std::vector<int> p{0, 128799};
            while (p.size() < n) p.push_back((p.size() < 4000 ? 1000 : 9000 + salt) + int(p.size()) % 5000);
            p[system] = USER;
            if (turn) p[turn] = USER;
            return p;
        };
        prompt_test = {};
        prompt_test.active = prompt_test.in_bulk = true, prompt_test.bulk = 100;
        Model model("");
        Engine engine(model, 32768);
        Session session(engine, 3, 3, {eos}, USER, size_t(1) << 30);
        ReadHints hints;
        hints.pair_prompt = true;
        int chunks = 0, stop_after = 0;
        hints.go_on = [&] { return ++chunks != 2 * stop_after; };   // (two questions a chunk)
        const auto read = [&](const std::vector<int>& p, int stop) {   // stop: after so many chunks of 50, for good
            prompt_test.prompt = p, prompt_test.parked = prompt_test.loaded = {};
            chunks = 0, stop_after = stop;
            GenStats stats;
            try { session.read(p, stats, [&](int, int) { if (stop) throw Interrupt{}; }, hints); }
            catch (const Interrupt&) { return -1; }
            require(engine.history() == std::vector<int>(p.begin(), p.end() - 1) && !engine.read_to(), "the lane holds the prompt whole");
            return stats.reused;
        };
        const auto first = prompt(7500, 0, 8000, 1), other = prompt(1500, 0, 6000, 2);
        require(read(first, 75) == -1 && engine.pos() == 3750 && engine.read_to() == 7500, "a read stopped half way");
        // good for nothing but reading on
        const auto refused = [&](auto f) { try { f(); } catch (const std::logic_error& e) { return std::string(e.what()).find("3750 of 7500") != std::string::npos; } return false; };
        require(refused([&] { engine.verify({7}); }) && refused([&] { engine.launch_rows({0}, {1}, {7}); }), "a window of a half-read lane");
        require(refused([&] { engine.draft_block({0}, {7}); }), "a draft for a half-read lane");
        require(refused([&] { engine.save_state(false); }) && refused([&] { session.unload(); }), "a half-read lane saved as a whole one");
        if (then == 0) {
            require(read(first, 0) == 3750 && prompt_test.checkpoints.back() == 7500, "a stopped read taken up again");
            continue;
        }
        if (then == 2) {
            auto away = other;
            away[1] = 5;   // (shares nothing)
            require(read(away, 0) <= 1 && prompt_test.parked == std::vector<int>({3750}), "what a stopped read left is parked");
        }
        // shorter than what the stopped read was to reach: nothing of it may be used
        require(read(prompt(5000, 0, 6000, 3), 0) <= 1, "a half-read lane taken for a whole one");
        if (then == 1) continue;
        // it shares the 3,750 tokens; its own system message ends at 6,500, and its next stop comes at 10,000
        const int reused = read(prompt(6500, 10000, 12000, 4), 0);
        require(reused == 3750 && prompt_test.parked.back() != 6500, "a stopped read goes on past the stops of another prompt");
    }
    // FNX_PROMPT_CHECKPOINT: a turn whose reply comes back otherwise than it was written. With the state kept at the last prompt's end it reads on from there,
    // at once; without, from before the last message, in two pieces.
    for (bool kept : {false, true}) {
        constexpr int USER = 128803;
        kept ? setenv("FNX_PROMPT_CHECKPOINT", "1", 1) : unsetenv("FNX_PROMPT_CHECKPOINT");
        prompt_test = {};
        prompt_test.active = prompt_test.in_bulk = true, prompt_test.bulk = 100;
        Model model("");
        Engine engine(model, 32768);
        Session session(engine, 3, 3, {eos}, USER, size_t(1) << 30);
        ReadHints hints;
        hints.pair_prompt = true;
        const auto text = [](std::vector<int> p, int n, int from) {
            for (int i = 0; i < n; ++i) p.push_back(from + i % 3000);
            return p;
        };
        int stop = 0;
        const auto read = [&](const std::vector<int>& p) {
            prompt_test.prompt = p, prompt_test.checkpoints = prompt_test.parked = prompt_test.loaded = prompt_test.bulk_reads = {};
            GenStats stats;
            hints.go_on = [&] { return !stop; };
            session.read(p, stats, [&](int, int) { if (stop) throw Interrupt{}; }, hints);
            require(stats.saved == int(prompt_test.checkpoints.size()), "the checkpoints a read says it made");
            return std::pair<int, int>{stats.reused, stats.matched};
        };
        const auto said = [&](const std::vector<int>& after) {   // the lane goes on by the prompt's last token and a reply of 119
            prompt_test.prompt = after;
            const auto at = after.begin() + engine.pos();
            engine.prefill(std::vector<int>(at, at + 120), at[120]);
        };
        using Tokens = std::vector<int>;
        const auto first = text(text({5}, 3000, 1000), 500, USER);           // a last message of 500 tokens, from 3,001 on
        auto one = first;
        for (size_t i = 3002; i < one.size(); ++i) one[i] = 7000 + int(i);
        require(read(one).first == 0 && prompt_test.bulk_reads == (kept ? Tokens{3500} : Tokens{3001, 499}) && prompt_test.checkpoints == Tokens{kept ? 3500 : 3001}, "a first prompt");
        said(text(one, 200, 20000));
        const int len = int(one.size());
        // ten tokens of the reply, then something else, a tool's answer of 600
        auto two = text(text(one, 10, 20000), 30, 40000);
        two.push_back(USER), two = text(two, 600, 50000);
        const int end = int(two.size()) - 1;
        const auto [reused, matched] = read(two);
        require(matched == len + 10 && reused == (kept ? len - 1 : 3001) && prompt_test.loaded == Tokens{reused}, "where a changed reply goes on from");
        require(prompt_test.bulk_reads == (kept ? Tokens{end - reused} : Tokens{len + 40 - 3001, 600}) && prompt_test.checkpoints == Tokens{kept ? end : len + 40}, "in how many pieces");
        // the tool's answer itself comes changed
        auto three = two;
        three[size_t(end) - 300] = 6;
        require(read(three).first == (kept ? len - 1 : len + 40), "a changed last message");
        // the reply as it was written: all of the lane, and one piece either way
        auto four = text(three, 150, 21000);
        said(four), four.resize(size_t(engine.pos()) + 1), four.push_back(USER), four = text(four, 300, 60000);   // (a reply's last token is not in the lane yet)
        require(read(four).first == end + 120 && prompt_test.bulk_reads == Tokens{301} && prompt_test.checkpoints == Tokens{kept ? int(four.size()) - 1 : end + 120}, "a reply as it was written");
        // a read stopped on its way keeps nothing, and the prompt is read on
        auto five = text(four, 900, 30000);
        stop = 1;
        bool stopped = false;
        try { read(five); } catch (const Interrupt&) { stopped = true; }
        require(stopped && prompt_test.checkpoints.empty() && engine.read_to() == int(five.size()) - 1, "a stopped read");
        stop = 0;
        require(read(five).first == int(four.size()) - 1 + 50 && prompt_test.checkpoints == (kept ? Tokens{int(five.size()) - 1} : Tokens{}), "and read on");
    }
    unsetenv("FNX_PROMPT_CHECKPOINT");
    prompt_test = {};
    std::puts("DS41 idle prompt pairs, reads in bulk, 6-slot refusals, checkpoint, interrupt, reuse, tail and drain: PASS");
}

// Reads that fail, or are stopped, and what is left of the lane and of the cache then.
void test_reads_cut_short() {
    constexpr int USER = 128803;
    using Tokens = std::vector<int>;
    script = {"reads cut short", {}, {}};
    // n tokens, a message beginning at every one of `users`; two with the same salt are alike as far as both go. system: up to the first of these it is the system's
    const auto prompt = [](int salt, std::vector<size_t> users, size_t n, bool system = false) {
        Tokens p{0, system ? 128799 : 5};
        while (p.size() < n) p.push_back(1000 * salt + 7 * int(p.size()) % 5000);
        for (size_t at : users) p[at] = USER;
        return p;
    };
    Model model("");
    Engine engine(model, 32768, 3);
    auto cache = std::make_shared<ConvCache>();
    std::vector<std::unique_ptr<Session>> lane(3);
    const auto begin = [&] {   // everything empty, and room for all
        for (auto& l : lane) l = nullptr;
        prompt_test = {};
        prompt_test.active = prompt_test.in_bulk = true, prompt_test.bulk = 100;
        cache = std::make_shared<ConvCache>();
        cache->budget = size_t(1) << 30;
        for (int l = 0; l < 3; ++l) lane[size_t(l)] = std::make_unique<Session>(engine, 3, 3, Tokens{eos}, USER, cache, l), engine.use_lane(l), engine.reset();
    };
    ReadHints hints;
    hints.pair_prompt = true;
    std::string failed;
    const auto read = [&](int l, const Tokens& p, std::function<void(int, int)> progress = [](int, int) {}) {   // how many tokens it had; -1: it failed (`failed`: with what)
        prompt_test.prompt = p, prompt_test.loaded = {};
        GenStats stats;
        try { lane[size_t(l)]->read(p, stats, progress, hints); }
        catch (const Interrupt&) { failed = "stopped"; return -1; }
        catch (const std::exception& e) { failed = e.what(); return -1; }
        require(engine.lane() == l && engine.history() == Tokens(p.begin(), p.end() - 1) && !engine.read_to(), "the lane holds the prompt whole");
        return stats.reused;
    };
    const auto lost = [&](auto f) { try { f(); } catch (const std::logic_error& e) { return std::string(e.what()).find("lost its state") != std::string::npos; } return false; };

    // A read that fails behind its first chunk has rows of its own over the lane's old ones, and the history knows nothing of it. The prompt asked again begins at the checkpoint
    // before, on this lane or, brought back, on another; without a checkpoint it is read anew.
    for (const int then : {0, 1, 2}) {
        begin();
        const auto first = prompt(1, then == 2 ? std::vector<size_t>{} : std::vector<size_t>{2000}, 3000), more = prompt(1, then == 2 ? std::vector<size_t>{} : std::vector<size_t>{2000}, 3600);
        require(read(0, first) == 0 && lane[0]->checkpoint_within(2999) == (then == 2 ? 0u : 2000u), "a first prompt");
        hints.under_way = [&](int done, int) { if (done > engine.pos()) throw std::runtime_error("a chunk that fails"); };   // (not where the read begins)
        require(read(0, more) == -1 && failed == "a chunk that fails", "a read that fails says so");
        hints.under_way = nullptr;
        require(engine.history() == Tokens(first.begin(), first.end() - 1) && !ring_holds(0, engine.history()), "its history as it was, its rows not");
        require(engine.half_read(0) && lost([&] { engine.verify({7}); }) && lost([&] { engine.draft_block({0}, {7}); }) && lost([&] { engine.save_state(false); }), "a lane nobody goes on from");
        if (then == 1) {
            require(read(0, prompt(2, {}, 2500)) <= 1 && cache->parked.size() == 1, "another conversation takes the lane");
            require(read(1, more) == 2000 && prompt_test.loaded == Tokens({2999, 2000}), "brought back it begins at its checkpoint");
        } else require(read(0, more) == (then == 2 ? 0 : 2000) && cache->parked.empty(), "asked again it begins at the checkpoint, or anew, and what is lost is not kept");
    }
    // The same with a checkpoint at the very end of what the lane holds, and with nothing in it at all: it is no lane to go on from either way
    for (const bool empty : {false, true}) {
        begin();
        lane[0]->prompt_checkpoint = true;
        const auto first = prompt(1, {2000}, 3000), more = prompt(1, {2000}, 3600);
        if (!empty) read(0, first);
        require(lane[0]->checkpoint_within(2999) == (empty ? 0u : 2999u), "a checkpoint at the prompt's end");
        hints.under_way = [&](int done, int) { if (done > engine.pos()) throw std::runtime_error("a chunk that fails"); };   // (not where the read begins)
        require(read(0, more) == -1 && engine.half_read(0) && engine.lane_pos(0) == (empty ? 0 : 2999), "a read that fails there");
        hints.under_way = nullptr;
        require(read(0, more) == (empty ? 0 : 2999) && prompt_test.loaded == (empty ? Tokens{} : Tokens{2999}), "and the lane can be read into again");
    }
    // Nor is one whose read went well and whose history could not grow with it: the rows are on the cards, and nothing here knows of them
    begin();
    const auto body = prompt(1, {2000}, 3000), longer = prompt(1, {2000}, 3600);
    read(0, body), prompt_test.no_memory = true;
    require(read(0, longer) == -1 && failed == std::bad_alloc().what() && !no_memory_from && engine.lane_lost(0) && engine.lane_pos(0) == 2999, "no memory behind a read");
    prompt_test.no_memory = false;
    require(lane[0]->reusable(2999, 3599) == 2000 && lane[0]->reusable(1999, 3599) == 0 && lane[0]->reusable(2000, 1999) == 0 && read(0, longer) == 2000 && lane[0]->reusable(2999, 3599) == 2999, "it goes back, and is taken for no more than that before");
    // While a prompt is read in windows its callbacks may have windows over other lanes: not over a lost one, nor over one that was read half. That one is read on by its own prompt
    begin();
    read(0, body);
    hints.under_way = [&](int done, int) { if (done > engine.pos()) throw std::runtime_error("a chunk that fails"); };
    read(0, longer), hints.under_way = nullptr;
    hints.go_on = [n = 0]() mutable { return ++n != 6; };
    const auto half = prompt(5, {}, 230);
    require(read(2, half, [](int, int) { throw Interrupt{}; }) == -1 && engine.lane_pos(2) == 150 && engine.half_read(2) && engine.lane_lost(0), "a lane that is lost, and one read half");
    hints.go_on = nullptr;
    const auto launch = [&](int l) -> std::string { try { engine.launch_rows({l}, {1}, {7}); } catch (const std::logic_error& e) { return e.what(); } return "launched"; };
    std::string over[2];
    require(read(1, prompt(6, {}, 40), [&](int, int) { if (over[0].empty()) over[0] = launch(0), over[1] = launch(2); }) == 0, "a prompt read in windows");
    require(over[0].find("lane 0 lost its state") != std::string::npos && over[1].find("lane 2's prompt read was stopped at 150 of 229") != std::string::npos, "its callback's windows over them");
    // nor over its own: the rest of the half-read one in windows, and behind the first of them, 47 tokens short of its end, the callback wants one in between
    std::string own, hook;
    engine.dump = [&](const std::string&, int, int, int, const std::vector<float>&) { if (hook.empty()) hook = launch(2) + launch(1); };   // (nor may dump's hook, over any lane)
    prompt_test.prompt = half;
    engine.use_lane(2), engine.on_prefill_chunk = [&](int done) { if (done == 32) own = launch(2); };
    engine.prefill(Tokens(half.begin() + 150, half.end() - 1), half.back()), engine.on_prefill_chunk = nullptr, engine.dump = nullptr;
    const std::string no = "launch_rows: from Engine::dump's hook, in the middle of another window's launch";
    require(hook == no + no, "a window out of dump's hook");
    require(own.find("lane 2's prompt read was stopped at 182 of 229") != std::string::npos && engine.history() == Tokens(half.begin(), half.end() - 1) && !engine.read_to(), "a callback's window over its own lane");
    // and one that is lost on its way: neither the callback's window nor the prompt's next one
    own.clear(), prompt_test.loses_lane = true;
    require(read(1, prompt(7, {}, 60), [&](int, int) { if (own.empty()) own = launch(1); }) == -1 && own.find("lane 1 lost its state") != std::string::npos && failed.find("verify: lane 1 lost its state") != std::string::npos, "a lane lost on its way");
    prompt_test.loses_lane = false;
    require(read(2, half) == 229 && read(1, prompt(7, {}, 60)) == 0 && read(0, longer) == 2000, "each goes on by its own prompt");
    // Others' windows beside a read, and they fail on a lane of theirs: the read is finished, for its own lane
    begin();
    const auto theirs = prompt(3, {}, 1500), mine = prompt(4, {}, 1200);
    read(1, theirs);
    hints.beside = [&]() -> bool { engine.use_lane(1); throw std::runtime_error("theirs"); };
    require(read(0, mine) == -1 && failed == "theirs", "what failed beside a read is said behind it");
    require(engine.lane() == 0 && engine.history() == Tokens(mine.begin(), mine.end() - 1) && ring_holds(0, engine.history()) && !engine.read_to(), "the read is its own lane's");
    require(engine.lane_history(1) == Tokens(theirs.begin(), theirs.end() - 1), "and theirs is as it was");
    hints.beside = nullptr;
    require(read(0, mine) == 1199, "nothing is left to read");
    // Only beside a read with enough to go, whatever its lane holds already: a shorter one has the cards to itself
    for (const int from : {1200, 1199, 401, 400}) {
        begin();
        int turns = 0;
        if (from <= 401) read(0, prompt(4, {}, 800));   // (then 400 of the 1,199 are to go)
        hints.beside = [&] { return ++turns, false; }, hints.beside_from = from;
        require(read(0, mine) == (from <= 401 ? 799 : 0) && (turns > 0) == (from == 1199 || from == 400), "who runs beside a read with that much to go");
        hints.beside = nullptr, hints.beside_from = 0;
    }
    begin(), read(1, theirs), read(0, mine);
    // and in the middle of a window, so that their lane cannot be left: what was read is not put down to it, and the lane it was for has to begin again
    script = {"a window beside a read that hangs", {{{7}, {8}}}, {}};
    hints.beside = [&]() -> bool { engine.use_lane(1), engine.verify({7}); throw std::runtime_error("theirs"); };
    require(read(0, prompt(4, {}, 1900)) == -1 && failed == "theirs" && engine.lane() == 1 && engine.history() == Tokens(theirs.begin(), theirs.end() - 1), "a window that hangs");
    hints.beside = nullptr;
    engine.commit(1);
    require(engine.half_read(0) && engine.lane_pos(0) == 1199 && read(0, prompt(4, {}, 1900)) == 0, "the lane that was read for");
    script = {"reads cut short", {}, {}};

    // A lane copied from another's checkpoint, while making room for what it held puts that checkpoint out of the cache
    begin();
    read(0, prompt(1, {4000}, 5000)), read(0, prompt(1, {4000, 8000}, 9000));
    require(lane[0]->checkpoint_within(5000) == 4000 && lane[0]->checkpoint_within(8999) == 8000, "a donor with two checkpoints");
    read(1, prompt(2, {}, 3000));
    cache->budget = size_t(9000) * sizeof(int);   // for the donor's second
    lane[1]->clone_from(*lane[0], 5000);
    require(engine.lane_pos(1) == 4000 && engine.lane_history(1) == Tokens(engine.lane_history(0).begin(), engine.lane_history(0).begin() + 4000), "the copy stands where it was asked to");
    require(!lane[0]->checkpoint_within(5000) && lane[0]->checkpoint_within(8999) == 8000 && lane[0]->cache_stats().bytes <= cache->budget, "the budget had the older one out");
    require(read(1, prompt(1, {4000}, 5000)) == 4000, "and is read on from there");

    // Loading a parked conversation may ask for room: another lane's is parked for it, the budget puts the oldest out, and the entry it was loaded from has another place in the
    // list than when it was chosen, or none. 0 it goes on and leaves the cache, 1 a system message, 2 one of which only a checkpoint is used, 3 it is the oldest itself
    for (const int kind : {0, 1, 2, 3}) {
        begin();
        const auto body = [](const Tokens& p) { return Tokens(p.begin(), p.end() - 1); };
        const auto old = prompt(1, {}, 3000), other = prompt(2, {}, 2000), mine = kind == 1 ? prompt(3, {1500}, 3000, true) : prompt(3, kind == 2 ? std::vector<size_t>{2000} : std::vector<size_t>{}, 3000);
        if (kind != 3) read(0, old), lane[0]->park();
        read(0, mine);
        if (kind != 1) lane[0]->park();   // (its system message is there as it is)
        if (kind == 3) read(0, old), lane[0]->park();
        read(1, other);
        require(cache->parked.size() == 2 && cache->parked[1].first == (kind == 1), "two of them parked");
        cache->budget = lane[0]->cache_stats().bytes - (2999 - 1999 - 100) * sizeof(int);   // for all there is and the other lane's, without the oldest
        int asked = 0;
        engine.on_pool_short = [&](int l, int) { if (!asked++) lane[1]->park(), engine.use_lane(l), cache->budget = size_t(1) << 30; };
        auto next = kind == 1 ? prompt(3, {1500}, 3600, true) : prompt(3, kind == 2 ? std::vector<size_t>{2000} : std::vector<size_t>{}, 3600);
        if (kind == 1 || kind == 2) for (size_t i = 2500; i < next.size(); ++i) next[i] = 7;
        const size_t before = lane[0]->cache_stats().evictions;
        require(read(2, next) == (kind == 1 ? 1500 : kind == 2 ? 2000 : 2999) && asked == 1, "it is restored, whatever became of the entry");
        engine.on_pool_short = nullptr;
        const auto& p = cache->parked;
        require(size_t(lane[0]->cache_stats().evictions) == before + 1, "one had to go");
        if (kind == 0) require(p.size() == 1 && p[0].kv->tokens == body(other), "it has left the cache, and the other lane's has not");
        if (kind == 1) require(p.size() == 2 && p[0].first && p[0].used > p[1].used && p[1].kv->tokens == body(other), "the system message was the one used just now");
        if (kind == 2) require(p.size() == 2 && p[0].kv->tokens == body(mine) && !p[0].used && p[1].used && p[1].kv->tokens == body(other), "it is the first to go, not the other lane's");
        if (kind == 3) require(p.size() == 2 && p[0].kv->tokens == body(old) && p[1].kv->tokens == body(other), "it was put out, and no other for it");
    }

    // A parked conversation comes back whole, be it for a checkpoint near its beginning. With no pages for all of it a prompt that fits goes on from the next best start: 0 none,
    // 1 another parked one, 2 what the lane holds. The one passed over stays in the cache as it was, and the read does not hold on to it
    for (const int start : {0, 1, 2}) {
        begin();
        auto small = prompt(1, {1000}, 2600), mine = prompt(1, {1000, 2000}, 3200);
        for (size_t i = 1001; i < small.size(); ++i) small[i] = 9;
        for (size_t i = 2001; i < mine.size(); ++i) mine[i] = 7;
        if (start) read(1, small);
        if (start == 1) lane[1]->park();
        read(0, prompt(1, {1000, 2000}, 6000)), lane[0]->park();
        const auto big = [&] { return std::find_if(cache->parked.begin(), cache->parked.end(), [](const auto& c) { return c.kv->tokens.size() == 5999; }); };
        require(big() != cache->parked.end(), "a long one is parked");
        big()->used = 7;
        const std::weak_ptr<Engine::SeqState> passed = big()->kv;
        prompt_test.room = 4000;
        std::string there;
        const int had = read(start == 2 ? 1 : 2, mine, [&](int, int) {   // the cache lets it go while the prompt is read
            if (!there.empty()) return;
            const auto still = big();
            there = still == cache->parked.end() ? "gone" : still->used == 7 ? "as it was" : "used";
            if (still != cache->parked.end()) cache->parked.erase(still);
            if (!passed.expired()) there += ", held on to";
        });
        require(had == (start ? 1000 : 0), "a prompt that fits is read from the next best start");
        require(there == "as it was", "the one without room is left alone");
    }

    // Prompts stopped once their system message is in the cache, one after another: the cache stays within its budget
    begin();
    cache->budget = size_t(50000) * sizeof(int);
    size_t kept = 0;
    for (int k = 1; k <= 5; ++k) {
        require(read(k % 3, prompt(k, {18500}, 19500, true), [](int done, int) { if (done > 18500) throw Interrupt{}; }) == -1 && failed == "stopped", "a prompt stopped behind its system message");
        const auto stats = lane[0]->cache_stats();
        require(stats.bytes <= cache->budget && !engine.lane_history(k % 3).empty(), "a stopped read has made room for what it left in the cache");
        kept = std::max(kept, size_t(stats.parked));
        for (const auto& l : lane) require(l->cache_stats().checkpoints == stats.checkpoints && l->cache_stats().bytes == stats.bytes, "whoever is asked, the same totals");
    }
    require(kept > 0, "a system message of a stopped prompt stays, as far as there is room");
    for (auto& l : lane) l = nullptr;
    prompt_test = {};
    std::puts("DS41 reads that fail or are stopped: the lane begins again, others' lanes stay theirs, the cache within its budget: PASS");
}

// FNX_DS41_READ_LINE: a prompt that goes in line (Session::line_begin, line_end) leaves what read() would have, whatever others did in between.
void test_reads_in_line() {
    constexpr int USER = 128803;
    using Tokens = std::vector<int>;
    script = {"reads in line", {}, {}};
    const auto prompt = [](int salt, std::vector<size_t> users, size_t n) {
        Tokens p{0, 5};
        while (p.size() < n) p.push_back(1000 * salt + 7 * int(p.size()) % 5000);
        for (size_t at : users) p[at] = USER;
        return p;
    };
    Model model("");
    Engine engine(model, 32768, 3);
    auto cache = std::make_shared<ConvCache>();
    std::vector<std::unique_ptr<Session>> lane(3);
    const auto begin = [&] {
        for (auto& l : lane) l = nullptr;
        prompt_test = {}, on_way.clear();
        prompt_test.active = prompt_test.in_bulk = true, prompt_test.bulk = 100;
        cache = std::make_shared<ConvCache>();
        cache->budget = size_t(1) << 30;
        for (int l = 0; l < 3; ++l) lane[size_t(l)] = std::make_unique<Session>(engine, 3, 3, Tokens{eos}, USER, cache, l), engine.use_lane(l), engine.reset();
    };
    ReadHints hints;
    hints.pair_prompt = true;
    const auto read = [&](int l, const Tokens& p) {
        prompt_test.prompt = p;
        GenStats stats;
        lane[size_t(l)]->read(p, stats, [](int, int) {}, hints);
        return stats;
    };
    const auto cards = [&](long id) {   // the cards are through with it
        auto& w = on_way.at(id);
        ring_rows(w.lane, w.from, w.tokens, 0, int(w.tokens.size())), w.begun = w.through = true;
    };
    const auto others = [&](int l) {   // a window over another lane, as whoever writes has them
        const auto t = engine.launch_rows({l}, {1}, {7});
        engine.finish(t), engine.commit_rows(t, {1});
    };
    const auto refused = [&](auto f, const char* why) { try { f(); } catch (const std::logic_error& e) { return std::string(e.what()).find(why) != std::string::npos; } return false; };
    const auto left = [&](int l, const GenStats& st) {   // all there is to see of a read behind it
        require(engine.lane() == l && !engine.half_read(l) && ring_holds(l, engine.history()), "the lane of what was read is the current one, and whole");
        const auto c = lane[size_t(l)]->cache_stats();
        std::vector<Tokens> all{engine.history(), lane[size_t(l)]->unread(), {engine.pos(), st.prompt_tokens, st.reused, st.matched, st.saved, c.checkpoints, c.parked, int(c.bytes), int(c.evictions)}};
        for (const int n : {1000, 2000, 2999, 3000, 3599, 4000}) all.back().push_back(int(lane[size_t(l)]->checkpoint_within(size_t(n))));
        all.push_back(prompt_test.checkpoints), all.push_back(prompt_test.parked), all.push_back(prompt_test.loaded);
        return all;
    };

    // 0 a first prompt, 1 the next turn of a conversation, with a message that begins where the lane stands, 2 a turn that came back otherwise, from a checkpoint, 3 one from the cache, on another lane,
    // 4 with the state kept behind the prompt. Each read at once, then in line: with nothing in between, and with windows of the others and another prompt in line that is through first, or later
    for (const int kind : {0, 1, 2, 3, 4}) {
        auto last = kind ? prompt(1, {2000, 3000}, 3600) : prompt(1, {}, 1500);
        if (kind == 2) for (size_t i = 2500; i < last.size(); ++i) last[i] = 9;
        const int l = kind == 3 ? 1 : 0;
        const auto before = [&] {
            begin();
            lane[0]->prompt_checkpoint = kind == 4;
            if (kind) read(0, prompt(1, {2000}, 3000));
            if (kind == 3) lane[0]->park();
        };
        before();
        const auto want = left(l, read(l, last));
        for (const int between : {0, 1, 2}) {
            before();
            const auto other = prompt(5, {}, 900);
            prompt_test.prompt = last;
            GenStats st, theirs;
            const long id = lane[size_t(l)]->line_begin(last, st, hints, 2048);
            require(id && on_way.at(id).tokens.size() == last.size() - 1 - size_t(st.reused), "a prompt of one piece goes in line");
            const auto was = prompt_test;   // (what is kept, parked and brought back is counted for this one alone)
            GenStats none;
            require(engine.lane_lost(l) && refused([&] { others(l); }, "lost its state") && refused([&] { engine.use_lane(l), engine.reset(); }, "on its way") && refused([&] { lane[size_t(l)]->line_begin(last, none, hints, 2048); }, "on its way"),
                    "nobody goes on from a lane whose prompt is on its way, or empties it");
            long second = 0;
            if (between) {
                others(2);
                engine.use_lane(2), engine.reset();
                prompt_test.prompt = other;
                second = lane[2]->line_begin(other, theirs, hints, 2048);
                require(second && engine.lane() == 2, "another one behind it");
                if (between == 2) cards(second);
                others(3 - l - 2);
            }
            cards(id);
            if (between) engine.use_lane(2);
            prompt_test = was;
            lane[size_t(l)]->line_end(st);
            const auto got = left(l, st);
            require(got.at(0) == want.at(0) && got.at(1) == want.at(1), "in line a prompt leaves the tokens that a read at once does, whatever happened in between");
            require(between || got == want, "and the same checkpoints, counts and room in the cache");
            if (!between) continue;
            require(engine.lane_lost(2) && refused([&] { others(2); }, "lost its state"), "the other one still on its way");
            if (between == 1) cards(second);
            prompt_test.prompt = other;
            lane[2]->line_end(theirs);
            require(engine.lane() == 2 && engine.history() == Tokens(other.begin(), other.end() - 1) && !engine.half_read(2) && ring_holds(2, engine.history()) && theirs.reused == 0, "and the second lane has its own");
            require(engine.lane_history(l) == want.at(0) && read(l, last).reused == int(last.size()) - 1, "the first is as it was");
        }
    }

    // before_copy: called before each copy of a conversation, and never where there is none: 0 a first prompt, 1 the next turn, 2 a turn that came back otherwise, 3 one that comes out of the cache, 4 another
    // conversation in the place of a long one, 5 one out of the cache in the place of another. `then`, what whoever was let in there has left: 0 another lane the current one, 1 this lane's own conversation in
    // the cache, 2 another order in the cache, 3 a cache that holds nothing any more
    for (const int kind : {0, 1, 2, 3, 4, 5})
        for (const int then : {0, 1, 2, 3}) {
            auto last = kind == 4 ? prompt(6, {}, 1500) : kind ? prompt(1, {2000, 3000}, 3600) : prompt(1, {}, 1500);
            if (kind == 2) for (size_t i = 2500; i < last.size(); ++i) last[i] = 9;
            const int l = kind == 3 || kind == 5 ? 1 : 0;
            begin();
            read(2, prompt(8, {}, 1300)), lane[2]->park();   // (somebody else's is there too, before it)
            if (kind) read(0, prompt(1, {2000}, 3000));
            if (l) lane[0]->park();
            if (kind == 5) read(1, prompt(7, {}, 1200));
            int asked = 0;
            size_t parked = 0;
            hints.before_copy = [&] {
                require(prompt_test.loaded.empty() && prompt_test.parked.size() == size_t(asked), "more than one copy behind a call, or one out of the cache before the lane's own has gone");
                ++asked, others(2);
                if (then == 1 && asked == 1) lane[size_t(l)]->park(), prompt_test.parked = {};
                if (then == 2) std::reverse(cache->parked.begin(), cache->parked.end());
                if (then == 3) cache->parked.clear();
                parked = prompt_test.parked.size() + prompt_test.loaded.size();
            };
            prompt_test.prompt = last, prompt_test.parked = prompt_test.loaded = {};
            GenStats st;
            const long id = lane[size_t(l)]->line_begin(last, st, hints, 2048);
            hints.before_copy = nullptr;
            const bool gone = then == 1 || then == 3;   // (what was to go out, or to come in, was gone by the second time)
            require(asked == (kind == 5 && !gone ? 2 : kind >= 3 ? 1 : 0), "asked before each copy of a conversation, and only then");
            require(asked || prompt_test.parked.empty(), "a conversation went to the cache unannounced");
            require(!asked || then || prompt_test.parked.size() + prompt_test.loaded.size() > parked, "the copy comes behind it");
            if (id) cards(id), lane[size_t(l)]->line_end(st);
            else require(l && then == 3, "what is left to read is one piece, but for a conversation that is gone"), st = read(l, last);
            require(engine.lane() == l && engine.history() == Tokens(last.begin(), last.end() - 1) && !engine.half_read(l) && ring_holds(l, engine.history()), "the lane holds the prompt, whatever was done before the copy");
        }

    // What line_begin() has got ready read() goes on from: nothing is done twice, and its time counts from there. But only for the same prompt, on a lane that nothing has become of. lone: too long for the line, else too
    // short. then: 0 at once, 1 the lane's conversation goes to the cache in between, 2 another prompt is read, 3 the same one with no checkpoints wanted
    for (const bool lone : {false, true})
        for (const int then : {0, 1, 2, 3}) {
            begin();
            read(0, prompt(1, {2000}, 3000)), lane[0]->park();
            const auto last = prompt(1, {2000}, lone ? 8000 : 3015), now = then == 2 ? prompt(3, {}, 500) : last;
            prompt_test.prompt = last, prompt_test.parked = prompt_test.loaded = {};
            Tokens told;
            hints.under_way = [&](int at, int) { told.push_back(at); };
            GenStats st, got;
            require(lane[1]->line_begin(last, st, hints, 2048) == (lone ? Session::ALONE : Session::IN_WINDOWS) && st.reused == 2999 && prompt_test.loaded.size() == 1, "a conversation out of the cache, too long for the line or too short");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (then == 1) lane[1]->park();
            prompt_test.prompt = now, hints.cache = then != 3;
            lane[1]->read(now, got, [](int, int) {}, hints);
            hints.cache = true, hints.under_way = nullptr;
            require(engine.lane() == 1 && engine.history() == Tokens(now.begin(), now.end() - 1) && ring_holds(1, engine.history()), "the lane holds what was read, whatever became of it before");
            require(got.prompt_tokens == int(now.size()) && got.reused == (then == 2 ? 0 : 2999), "from where it was read");
            if (then == 0) require(prompt_test.loaded.size() == 1 && std::count(told.begin(), told.end(), 2999) == 1 && got.prompt_ms >= 5, "it was got ready once, and that is part of its time");
        }
    // Nobody wants it any more as it is about to go in line: it does not, and the lane is good for the next one
    {
        begin();
        const auto last = prompt(1, {}, 900);
        prompt_test.prompt = last;
        GenStats st;
        bool asked = false;
        hints.unless_stopped = [&](const std::function<void()>&) { return asked = true, false; };
        require(lane[0]->line_begin(last, st, hints, 2048) == Session::STOPPED && asked && on_way.empty() && !engine.lane_lost(0), "in line, though nobody wants it any more");
        hints.unless_stopped = [&](const std::function<void()>& post) { return post(), true; };
        const long id = lane[0]->line_begin(last, st, hints, 2048);
        hints.unless_stopped = nullptr;
        require(id > 0 && on_way.count(id), "one that is wanted goes in line");
        cards(id), lane[0]->line_end(st);
        require(engine.history() == Tokens(last.begin(), last.end() - 1), "and is read");
    }

    // What is not one piece is read() to read, which finds the lane as it needs it: too short, too long, a stop on its way, a lane whose read was stopped
    for (const int kind : {0, 1, 2, 3}) {
        const auto first = prompt(1, {}, 1000), last = kind == 0 ? prompt(1, {}, 1030) : kind == 1 ? prompt(1, {}, 3100) : kind == 2 ? prompt(1, {1700}, 2400) : prompt(1, {}, 1600);
        const auto before = [&] {
            begin();
            if (kind != 3) return void(read(0, first));
            hints.go_on = [n = 0]() mutable { return ++n != 6; };
            prompt_test.prompt = last;
            GenStats st;
            try { lane[0]->read(last, st, [](int, int) { throw Interrupt{}; }, hints); } catch (const Interrupt&) {}
            hints.go_on = nullptr;
            require(engine.half_read(0), "a read that was stopped");
        };
        before();
        const auto want = left(0, read(0, last));
        before();
        prompt_test.prompt = last;
        GenStats st;
        const long way = lane[0]->line_begin(last, st, hints, 2048);
        require(way == (kind == 0 ? Session::IN_WINDOWS : Session::ALONE) && on_way.empty() && !engine.lane_lost(0), "it does not go in line, and only the short one may be read beside others");
        require(left(0, read(0, last)).at(0) == want.at(0), "and is read as ever");
    }

    // Taken out of the line, refused, or with no memory for it: the lane is what it was, and the prompt can be asked again
    for (const int kind : {0, 1, 2}) {
        begin();
        const auto first = prompt(1, {2000}, 3000), last = prompt(1, {2000, 3000}, 3600);
        read(0, first);
        const auto was = engine.history();
        prompt_test.prompt = last, prompt_test.room = kind == 1 ? 3300 : 0, prompt_test.no_memory = kind == 2;
        GenStats st;
        bool no = false;
        try {
            const long id = lane[0]->line_begin(last, st, hints, 2048);
            on_way.at(id).begun = true;
            require(!lane[0]->line_drop(), "one that has begun stays");
            on_way.at(id).begun = false;
            no = lane[0]->line_drop();
        } catch (const Refused&) { no = kind == 1; } catch (const std::bad_alloc&) { no = kind == 2; }
        require(no && on_way.empty() && engine.history() == was && !engine.half_read(0) && ring_holds(0, was), "a prompt that does not go in line after all");
        require(refused([&] { lane[0]->line_drop(); }, "nothing of this conversation is in line"), "nothing is left of it");
        prompt_test.room = 0, prompt_test.no_memory = false;
        const long id = lane[0]->line_begin(last, st, hints, 2048);
        cards(id), lane[0]->line_end(st);
        require(engine.history() == Tokens(last.begin(), last.end() - 1) && st.reused == 2999, "asked again");
    }
    for (auto& l : lane) l = nullptr;
    prompt_test = {};
    std::puts("DS41 prompts in line: each leaves what a read at once does, whatever the others did meanwhile, and can be taken back before it begins: PASS");
}

// FNX_READ_TAIL leaves a prompt's last tokens to the first window. DeepSeek's takes the last one alone, at the lane's position: the others would never be read.
// To be asked before any session is made here: the setting is read once, and a value that is refused is asked for again.
void test_no_prompt_tail() {
    Model model("");
    Engine engine(model, 64);
    std::string said;
    require(setenv("FNX_READ_TAIL", "4", 1) == 0, "could not set the prompt's tail");
    try {
        Session session(engine, 3, 3, {eos});
    } catch (const std::runtime_error& e) {
        said = e.what();
    }
    require(unsetenv("FNX_READ_TAIL") == 0, "could not unset the prompt's tail");
    require(said.find("FNX_READ_TAIL: not with DeepSeek") == 0, "a session that leaves tokens unread was made");
    std::puts("DS41 refuses to leave a prompt's tail to its first window: PASS");
}

void test_declined_prompt_submission() {
    script.name = "submission hook without user progress";
    for (const char* name : {"FNX_GRAPH_SLOTS", "FNX_DS41_PREFILL", "FNX_DS41_ADMIT_OVERLAP"})
        unsetenv(name);
    setenv("FNX_TIER_ADMIT", "0", 1);
    for (auto flag : {"0", "1"}) {
        setenv("FNX_DS41_PROMPT_PIPELINE", flag, 1);
        Model model("");
        Engine engine(model, 64);
        Session session(engine, 3, 3, {eos});
        GenStats stats;
        std::vector<int> chunks;
        const std::vector<int> input(2 * MAXT + 4, 7); // 16 + 16 + 3 and the seed
        {
            ds41::ScopedPromptHook hook(engine.on_prefill_submitted, true, false,
                                        [&](int n) { chunks.push_back(n); });
            session.read(input, stats);
            require(!engine.on_prefill_chunk, "stale Session callback after read");
        }
        require(!engine.on_prefill_submitted && chunks == std::vector<int>({MAXT, MAXT, 3}),
                "expected two whole chunks and the short tail");
        require(engine.pos() == int(input.size()) - 1 && engine.history() == std::vector<int>(input.begin(), input.end()-1)
                && stats.reused == 0 && stats.prompt_tokens == int(input.size()), "wrong body after declined submission");
    }
    unsetenv("FNX_DS41_PROMPT_PIPELINE");
    unsetenv("FNX_TIER_ADMIT");
    std::puts("DS41 Session::read with no progress, declining hook, pipeline 0 and 1: PASS");
}

// Emitting 12 from the initial verify completes the repeated 10, 11, 12 suffix.
// lookup then offers the three earlier successors 20, 21, 22 on the next window.
// Accepting 20, 21 and predicting 30 then matches the opening 20, 21, 30.
const std::vector<int> prompt{20, 21, 30, 31, 32, 33, 10, 11, 12, 20, 21, 22, 10, 11};
const Window initial{{11}, {12}};
const Window rejected_lookup{{12, 20, 21, 22}, {30, 41, 42, 43}};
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

void set_batch_clip(bool enabled) {
    require((enabled ? setenv("FNX_DS41_BATCH_CLIP_OUTPUT", "1", 1) : unsetenv("FNX_DS41_BATCH_CLIP_OUTPUT")) == 0,
            "could not configure clip mode");
}

void seed_drafts(BatchLane& lane) {
    for (int j = 1; j <= 5; ++j) lane.drafts.push_back(lane.ctx.back() + j);
    lane.qs.resize(lane.drafts.size());
}

struct BatchResult {
    std::vector<std::vector<int>> output;
    std::vector<int> proposed_rows;
    int verified = 0;
    long offered = 0, accepted = 0;
};

// FNX_DS41_DRAFT_FIRST: a lane that joins with no token made has drafts in its first window. One whose first token came out of a window of its own, or that is to make one
// token only, has none before the next.
void first_window() {
    for (const int first : {6, 1, 0}) {
        script = {"the first window's drafts", {}, {}};
        block_lanes.clear();
        set_batch_clip(false);
        Model model("");
        Engine engine(model, 64, 5);
        BatchDecoder dec(engine, 5, 0, {eos}, BatchDrafts::block);
        BatchLane lane;
        engine.use_lane(2), engine.prefill({40, 41}, 100);   // its prompt but for the last token
        engine.use_lane(1);
        dec.join(lane, 2, {}, {}, {40, 41, 100}, first);
        require(engine.lane() == 1 && lane.lane == 2 && lane.ctx == std::vector<int>({40, 41, 100}), "a lane that joins leaves the current one");
        std::vector<int> made;
        dec.window({&lane}, {6}, [&](int, int t) { made.push_back(t); });
        if (first > 1) require(dec.last_rows == 6 && lane.accepted == 5 && made == std::vector<int>({101, 102, 103, 104, 105, 106}), "the first window has drafts");
        else require(dec.last_rows == 1 && made == std::vector<int>({101}), "the first window has none");
        require(block_lanes == std::vector<std::vector<int>>{{2}}, "drafted for once, before this window or for the next");
    }
}

// The same as a server's slot has it (start_decoding): its prompt has been read, and either a window of its own has made the reply's first token or the next one does
void slot_starts() {
    struct Slot {
        int lane = 2;
        bool decoding = false;
        int max_new = 0, produced = 9, rounds = 9, x = -1;
        std::mt19937_64 rng;
        BatchLane bl;
    };
    script = {"a slot that begins to decode", {}, {}};
    set_batch_clip(false);
    Model model("");
    const auto from = [&](std::vector<int> prompt, int max_new, std::optional<int> first, std::vector<int> made) {
        block_lanes.clear();
        Engine engine(model, 64, 5);
        BatchDecoder dec(engine, 5, 0, {eos}, BatchDrafts::block);
        Slot slot;
        auto held = prompt;   // the lane holds the prompt but for its last token, and that one too once a window has gone over it
        if (!first) held.pop_back();
        engine.use_lane(2);
        if (!held.empty()) engine.prefill(held, 0);
        sfnx::start_decoding(slot, &dec, Sampling{}, max_new, prompt, first);
        require(slot.decoding && slot.max_new == max_new && slot.produced == (first ? 1 : 0) && !slot.rounds && slot.x == (first ? *first : prompt.back()), "what the slot knows of its reply");
        std::vector<int> out;
        dec.window({&slot.bl}, {max_new - slot.produced}, [&](int, int t) { out.push_back(t); });
        require(out == made, "its first batched window");
    };
    from({40, 41, 100}, 6, std::nullopt, {101, 102, 103, 104, 105, 106});   // all of it in that window: the drafts are there
    from({40, 41, 100}, 6, 101, {102});
    from({40, 41, 100}, 1, std::nullopt, {101});
    from({123}, 2, std::nullopt, {124});   // a prompt of one token: nothing was read, so there is nothing to draft from, and the window makes the first token as ever
    Slot alone;
    sfnx::start_decoding(alone, (BatchDecoder*) nullptr, Sampling{}, 3, {5, 6}, 7);   // (a server without batched drafts)
    require(alone.decoding && alone.x == 7 && alone.produced == 1 && alone.bl.lane == -1, "a slot without a decoder");
}

BatchResult run_batch(bool clip, bool grouped) {
    script = {clip ? "clipped block offers" : "legacy block offers", {}, {}};
    block_lanes.clear();
    set_batch_clip(clip);
    Model model("");
    Engine engine(model, 64, 5);
    BatchDecoder dec(engine, 5, 0, {eos}, BatchDrafts::block);
    std::vector<BatchLane> b(5);
    for (int i = 0; i < 5; ++i) b[i].start(i, {}, {}, {100 + i * 100});
    BatchResult r;
    r.output.resize(5);
    const std::vector<int> first_ids{0, 1, 2, 3};
    const std::vector<int> first_limits{2, 9, 5, 1};
    const std::vector<int> next_ids{0, 2};
    const std::vector<int> next_limits{1, 4};
    auto step = [&](const std::vector<int>& ids, const std::vector<int>& limits) {
        std::vector<BatchLane*> ls;
        for (int i : ids) ls.push_back(&b[i]);
        auto emit = [&](int i, int t) { r.output[ids[i]].push_back(t); };
        if (!grouped) return dec.window(ls, limits, emit);
        auto p = dec.launch(ls, limits);
        return dec.settle(p, limits, emit);
    };
    BatchDecoder::Pending other;
    if (grouped) {
        seed_drafts(b[4]);
        other = dec.launch({&b[4]}, {2});
        require(other.counts == std::vector<int>{clip ? 2 : 6}, "launch ignored its group's output budget");
    }
    const auto first = step(first_ids, first_limits);
    r.verified += dec.last_rows;
    require(first[1].eos && first[3].n == first_limits[3], "mixed EOS/length finish was lost");
    require(block_lanes == std::vector<std::vector<int>>{next_ids}, "finished lanes entered the next draft block");
    require(b[1].drafts.empty() && b[3].drafts.empty(), "finished lanes retained drafts");
    for (int i : next_ids) r.proposed_rows.push_back(b[i].rows());
    if (grouped) {
        dec.settle(other, {2}, [&](int, int t) { r.output[4].push_back(t); });
        require(engine.lane_pos(4) == 2 && r.output[4] == std::vector<int>{501, 502}, "wrong pending-group commit");
    }
    step(next_ids, next_limits);
    r.verified += dec.last_rows;
    for (int i : first_ids) {
        require(engine.lane_pos(i) == (int) r.output[i].size(), "commit disagrees with emitted prefix");
        r.offered += b[i].offered;
        r.accepted += b[i].accepted;
    }
    require(pending.empty(), "orphaned ticket");
    return r;
}

void batch_budgets() {
    for (bool grouped : {false, true}) {
        const BatchResult legacy = run_batch(false, grouped), clipped = run_batch(true, grouped);
        const std::vector<std::vector<int>> expected{{101, 102}, {eos}, {301, 302, 303, 304, 305}, {401},
                                                      grouped ? std::vector<int>{501, 502} : std::vector<int>{}};
        require(clipped.output == expected && clipped.output == legacy.output, "cap clipping changed greedy IDs");
        require(legacy.proposed_rows == std::vector<int>{6, 6} && clipped.proposed_rows == std::vector<int>{1, 4},
                "block offers did not reserve the anchor");
        require(legacy.verified == 16 && clipped.verified == 9 && legacy.offered == 10 && clipped.offered == 3 &&
                legacy.accepted == 3 && clipped.accepted == 3, "verify or commit accounting disagrees with the plans");
    }
    script.name = "lookup, row fit, and late budget";
    set_batch_clip(true);
    Model model("");
    Engine engine(model, 64, 3);
    BatchDecoder dec(engine, 5, 5, {eos}, BatchDrafts::lookup);
    std::vector<BatchLane> b(3);
    const std::vector<int> lookup_ctx{80, 81, 82, 83, 84, 85, 86, 87, 80, 81};
    b[0].start(0, {}, {}, lookup_ctx);
    dec.window({&b[0]}, {3}, [](int, int) {});
    require(b[0].drafts == std::vector<int>{83}, "lookup offer exceeds the next window's remaining output");
    b[0].start(0, {}, {}, {100});
    b[1].start(1, {}, {}, {300});
    b[2].start(2, {}, {}, {400});
    for (auto& lane : b) seed_drafts(lane);
    bool rejected = false;
    try {
        dec.launch({&b[0]}, {0});
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected && pending.empty() && b[0].rows() == 6, "zero-budget launch modified pending work");
    auto unknown = dec.launch({&b[0]});
    require(unknown.counts == std::vector<int>{6}, "unknown budget changed the original launch");
    dec.settle(unknown, {1}, [](int, int) {});
    seed_drafts(b[0]);
    b[2].s.temperature = 0.6f;
    require(!dec.clips_output(b[2].s), "sampled lane acquired an anchor-only waiver");
    dec.fit({&b[0], &b[1], &b[2]}, {1, 6, 1});
    require(b[0].rows() == 1 && b[1].rows() == 6 && b[2].rows() == 6, "fit clipped after sharing, or clipped sampled drafts");
    for (const auto& lane : b) require(lane.drafts.size() == lane.qs.size(), "fit lost draft/distribution alignment");
    std::puts("batch budgets: synchronous/grouped greedy IDs, EOS, block/lookup offers, zero/late cap and fit PASS");
}

void check_lane_report(const DsparkLaneReport& report, bool error, bool anchor_control) {
    auto close_file = [](std::FILE* file) { std::fclose(file); };
    std::unique_ptr<std::FILE, decltype(close_file)> text(std::tmpfile(), close_file);
    require(bool(text), "could not capture lanes_decode report");
    bool rejected = false;
    try {
        report.report(text.get());
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()) == "ds41 lanes_decode: no DSpark proposals reached target verification",
                "unexpected lanes_decode error");
        rejected = true;
    }
    require(rejected == error, "wrong zero-proposal result");
    std::rewind(text.get());
    std::string output;
    char line[256];
    while (std::fgets(line, sizeof line, text.get())) output += line;
    require((output.find("DSpark not exercised: no eligible proposal budget") != std::string::npos) == anchor_control,
            "wrong scope for block report");
    if (!error && !anchor_control)
        require(output.find("1 proposals verified; committed prefix histogram 0=0 1=1") != std::string::npos,
                "missing verified proposal and committed prefix");
}

void run_lane_report(int cap, bool grouped, bool clip, bool empty_block, bool all_eos = false) {
    script = {"lanes_decode DSpark report", {}, {}};
    script.empty_block = empty_block;
    set_batch_clip(clip);
    Model model("");
    constexpr int count = 3;
    Engine engine(model, 64, count);
    BatchDecoder dec(engine, 5, 0, {eos}, BatchDrafts::block);
    const Sampling greedy;
    DsparkLaneReport report(count, 5, dec.clips_output(greedy));
    std::vector<BatchLane> lanes(count);
    std::vector<std::vector<int>> output(count);
    for (int i = 0; i < count; ++i) lanes[i].start(i, greedy, {}, {all_eos ? 200 : 100 + 100 * i});

    struct Flight {
        int group;
        std::vector<int> idx, limits;
        std::vector<BatchLane*> lanes;
        BatchDecoder::Pending ticket;
    };
    const std::vector<std::vector<int>> groups = grouped ? std::vector<std::vector<int>>{{0, 1}, {2}} :
                                                            std::vector<std::vector<int>>{{0, 1, 2}};
    std::deque<Flight> fly;
    auto start = [&](int group) {
        Flight f{};
        f.group = group;
        for (int i : groups[group]) {
            const int left = cap - (int) output[i].size();
            if (left > 0 && (output[i].empty() || output[i].back() != eos)) {
                f.idx.push_back(i);
                f.limits.push_back(left);
                f.lanes.push_back(&lanes[i]);
            }
        }
        if (f.lanes.empty()) return;
        dec.fit(f.lanes, f.limits);
        for (size_t i = 0; i < f.idx.size(); ++i) report.record_offer(f.idx[i], *f.lanes[i], f.limits[i]);
        if (grouped) f.ticket = dec.launch(f.lanes, f.limits);
        fly.push_back(std::move(f));
    };
    for (int i = 0; i < (int) groups.size(); ++i) start(i);
    require(pending.size() == (grouped ? 2u : 0u), "fixture did not launch concurrent groups");
    int rows = 0;
    while (!fly.empty()) {
        Flight f = std::move(fly.front());
        fly.pop_front();
        const auto emit = [&](int i, int token) { output[f.idx[i]].push_back(token); };
        const auto out = grouped ? dec.settle(f.ticket, f.limits, emit) : dec.window(f.lanes, f.limits, emit);
        rows += dec.last_rows;
        for (size_t i = 0; i < out.size(); ++i) report.record_prefix(f.idx[i], out[i].n);
        start(f.group);
    }
    require(pending.empty() && output[1] == std::vector<int>{eos}, "finished lane or queued window lost");
    const bool anchor_control = clip && cap <= 2;
    for (int i : {0, 2}) {
        require(output[i].size() == (size_t) (all_eos ? 1 : cap), "wrong short-cap output length");
        for (int j = 0; j < (int) output[i].size(); ++j)
            require(output[i][j] == (all_eos ? eos : 101 + 100 * i + j), "wrong lanes_decode IDs");
    }
    if (anchor_control) require(rows == 2 * cap + 1, "short-cap run verified extra rows");
    check_lane_report(report, !anchor_control && (cap == 1 || empty_block || all_eos), anchor_control);
}

void lane_report_controls() {
    for (bool grouped : {false, true}) {
        run_lane_report(1, grouped, true, false);
        run_lane_report(2, grouped, true, false);
        run_lane_report(3, grouped, true, true);
        run_lane_report(3, grouped, true, false);
        run_lane_report(3, grouped, true, false, true);
        run_lane_report(1, grouped, false, false);
    }
    script.name = "lanes_decode report absent budget or invalid shape";
    BatchLane lane;
    DsparkLaneReport unknown(1, 5, true), pending_report(1, 5, true), oversize(1, 5, true);
    unknown.record_offer(0, lane, std::nullopt);
    unknown.record_prefix(0, 1);
    check_lane_report(unknown, true, false);
    pending_report.record_offer(0, lane, 1);
    check_lane_report(pending_report, true, false);
    lane.drafts = {1};
    oversize.record_offer(0, lane, 1);
    oversize.record_prefix(0, 1);
    check_lane_report(oversize, true, false);
    std::puts("lanes_decode DSpark report: sync/grouped short-cap controls, eligible zero offers and verified prefix PASS");
}

void verify_timing_report() {
    script.name = "DS41 verifier timing";
    using Timing = ds41::VerifyTiming;
    const auto stages = parse_stages("0-3:0-27,4-5:27-40", 6, 40);
    const double a[] = {1, 3, 2, 1, 7, 4};
    const double b[] = {5, 6, 1, 2, 4, 1};
    Timing timing;
    PipeSched sched(stages.n, 2);
    const auto first = sched.launch({0});
    const auto second = sched.launch({1, 2});
    require(sched.get(first).slot != sched.get(second).slot, "ticket timing must survive a second launch");
    require(sched.due(first) == std::vector<PipeSched::Part>{{first, 1}}, "unexpected later-stage submission");
    sched.finished(first);
    timing.add_staged(Timing::Path::grouped, 3, {2, 11, 7, 3, 4, 0}, a, stages);
    sched.committed(first);
    require(sched.due(second) == std::vector<PipeSched::Part>{{second, 1}}, "second ticket lost its later stage");
    sched.finished(second);
    timing.add_staged(Timing::Path::grouped, 16, {23, 4, 17, 2, 10, 19}, b, stages);
    sched.committed(second);
    require(sched.in_flight() == 0, "grouped timing left a ticket in flight");
    timing.add_staged(Timing::Path::sync, 6, {8, 0, 9, 1, 7, 0}, a, stages);
    timing.add_staged(Timing::Path::sync, 10, {9, 0, 11, 2, 8, 0}, b, stages);
    std::ostringstream o;
    timing.write(o, Timing::Path::grouped, stages.n);
    timing.write(o, Timing::Path::sync, stages.n);
    const auto lines = o.str();
    for (const char* expected : {
            "path=grouped graph=hit windows=1 rows=3 submit_us=2 ticket_gap_us=11 settle_us=7 later_submit_us=3 completion_us=4 capture_us=0",
            "path=grouped graph=capture windows=1 rows=16 submit_us=23 ticket_gap_us=4 settle_us=17 later_submit_us=2 completion_us=10 capture_us=19",
            "path=grouped graph=hit stage=1 windows=1 stream_span_ms=7",
            "path=grouped graph=capture stage=0 windows=1 stream_span_ms=6",
            "path=sync graph=capture windows=0 rows=0",
            "path=sync graph=hit windows=2 rows=16 submit_us=17 ticket_gap_us=0 settle_us=20 later_submit_us=3 completion_us=15 capture_us=0",
            "path=sync graph=hit stage=0 windows=2 stream_span_ms=9",
            "path=sync graph=hit stage=1 windows=2 stream_span_ms=11"})
        require(lines.find(expected) != std::string::npos, expected);
    std::puts("DS41 verifier timing: sync and two tickets, capture buckets and per-stage card maxima PASS");
}

void no_clock(bool on) { require((on ? setenv("FNX_DS41_PLAN_NO_CLOCK", "1", 1) : unsetenv("FNX_DS41_PLAN_NO_CLOCK")) == 0, "could not set FNX_DS41_PLAN_NO_CLOCK"); }

// With FNX_DS41_PLAN_NO_CLOCK how long the last draft pass took is no matter for how many drafts a window gets: the same text has the same windows in every run, in one group or two, whatever
// the clock said. Without it the plan is as it was: the clock decides, and the text is the same.
void windows_without_the_clock() {
    script = {"windows and the clock", {}, {}};
    set_batch_clip(false);
    require(unsetenv("FNX_BATCH_FIXED") == 0 && setenv("FNX_BLOCK_CONF", "0.2", 1) == 0, "could not leave the choice to the planner");
    block_chance = [](int token, int place) {   // between 0.6 and 1, so that what a further row is worth lies near its price in many windows
        unsigned x = unsigned(token) * 2654435761u + unsigned(place) * 40503u;
        x = (x ^ (x >> 15)) * 2246822519u, x ^= x >> 13;
        return 0.6f + 0.4f * float(x >> 22) / 1023.f;
    };
    Model model("");
    struct Made {
        std::vector<std::vector<int>> windows, text;   // each window's rows a lane; each lane's tokens
        bool operator==(const Made& o) const { return windows == o.windows && text == o.text; }
    };
    const auto run = [&](int lanes, int groups, int from, std::function<double()> took) {
        block_took = std::move(took);
        Engine engine(model, 4096, 6);
        BatchDecoder dec(engine, 5, 0, {eos}, BatchDrafts::block);
        std::vector<BatchLane> b((size_t) lanes);
        Made made;
        made.text.resize((size_t) lanes);
        for (int i = 0; i < lanes; ++i) b[(size_t) i].start(i, {}, {}, {from + 1000 * i});
        std::deque<std::pair<std::vector<int>, BatchDecoder::Pending>> fly;
        const auto launch = [&](const std::vector<int>& ids) {
            std::vector<BatchLane*> ls;
            for (int i : ids) ls.push_back(&b[(size_t) i]);
            fly.emplace_back(ids, dec.launch(ls));
            made.windows.push_back(fly.back().second.counts);
        };
        for (int g = 0, i = 0; g < groups; ++g) {
            std::vector<int> ids;
            for (const int end = lanes * (g + 1) / groups; i < end; ++i) ids.push_back(i);
            launch(ids);
        }
        for (int w = 0; w < 80; ++w) {   // (a lane has one page here)
            auto [ids, p] = std::move(fly.front());
            fly.pop_front();
            dec.settle(p, std::vector<int>(ids.size(), 1000), [&, &ids = ids](int i, int t) { made.text[(size_t) ids[(size_t) i]].push_back(t); });
            launch(ids);
        }
        while (!fly.empty()) {
            dec.settle(fly.front().second, std::vector<int>(fly.front().first.size(), 1000), [](int, int) {});
            fly.pop_front();
        }
        require(pending.empty(), "orphaned ticket");
        return made;
    };
    size_t full = 0, all = 0, runs = 0, by_clock = 0;
    std::mt19937 noise(7);
    for (const auto& [lanes, groups] : std::vector<std::pair<int, int>>{{1, 1}, {2, 1}, {2, 2}, {3, 2}, {3, 1}})
        for (int from = 1000; from < 60000; from += 7000) {
            no_clock(false);
            const Made quick = run(lanes, groups, from, [] { return 0.0; }), slow = run(lanes, groups, from, [] { return 1000.0; });
            ++runs, by_clock += quick.windows != slow.windows;
            const auto rows = [](const Made& m) { int n = 0; for (const auto& w : m.windows) n = std::accumulate(w.begin(), w.end(), n); return n; };
            require(rows(slow) > rows(quick), "without the setting the plan is not the clock's");   // (a slow pass is paid once a round, so its windows take more rows)
            for (int l = 0; l < lanes; ++l) {   // (more drafts a window, so more of the same text)
                const auto &a = quick.text[(size_t) l], &b = slow.text[(size_t) l];
                require(std::equal(a.begin(), a.begin() + std::min(a.size(), b.size()), b.begin()), "another text by the clock");
            }
            no_clock(true);
            const Made want = run(lanes, groups, from, [] { return 5.0; });
            for (const auto& w : want.windows)
                for (int rows : w) ++all, full += rows == 6;
            require(run(lanes, groups, from, [] { return 0.0; }) == want && run(lanes, groups, from, [] { return 1000.0; }) == want &&
                        run(lanes, groups, from, [&] { return double(noise() % 40); }) == want,
                    "a window's rows hang on how long the draft pass before it took");
        }
    require(full * 4 < all * 3 && full > 0, "the planner had nothing to decide");   // (else no clock could have shown)
    require(by_clock == runs, "without the setting the clock does not count");
    no_clock(false);
    block_chance = nullptr, block_took = nullptr;
    require(setenv("FNX_BLOCK_CONF", "0.7", 1) == 0, "could not set the cut back");
    std::printf("windows without the clock (FNX_DS41_PLAN_NO_CLOCK): %zu lane windows, %zu of them full, the same for passes of 0, 5 and 1,000 ms and of any length; without the setting others in %zu of %zu texts: PASS\n",
                all, full, by_clock, runs);
}

// ---- a lookup behind the block (FNX_BLOCK_LOOKUP)
// A text that copies itself: stretches of new tokens and stretches from an earlier place, which may run into themselves.
std::vector<int> copied_text(std::mt19937& r, int n, int kinds) {
    std::vector<int> t;
    while ((int) t.size() < n) {
        const int len = 1 + int(r() % 60);
        if (t.size() > 20 && r() % 2) for (size_t from = r() % t.size(), i = 0; (int) i < len; ++i) t.push_back(t[from + i]);
        else for (int i = 0; i < len / 3 + 1; ++i) t.push_back(1000 + int(r() % unsigned(kinds)));
    }
    t.resize((size_t) n);
    return t;
}

// The lookup itself against the plain way: every place, the longest match, the latest of several.
void longest_match() {
    script.name = "a lookup from the end of a text";
    std::mt19937 r(11);
    long found = 0, into_itself = 0, images = 0, cases = 0;
    for (; cases < 6000; ++cases) {
        std::vector<int> t = copied_text(r, 1 + int(r() % 300), 2 + int(r() % 6));
        if (r() % 3 == 0) t[r() % t.size()] = Engine::IMAGE_TOK + 3;
        const int n = (int) t.size(), least = 8 + int(r() % 9), most = int(r() % 12);
        int best = 0, at = 0;
        for (int e = 1; e < n; ++e) {
            int m = 0;
            while (m < 64 && m < e && t[size_t(e - 1 - m)] == t[size_t(n - 1 - m)]) ++m;
            if (m >= best) best = m, at = e;
        }
        std::vector<int> want;
        for (int i = at; best >= least && i < n && i < at + most && t[size_t(i)] < Engine::IMAGE_TOK; ++i) want.push_back(t[size_t(i)]);
        images += best >= least && (int) want.size() < std::min(most, n - at);
        found += !want.empty(), into_itself += !want.empty() && at + most > n - best;
        const WordsBehind got = lookup_behind(t, least, most);
        require(got.words == want && got.match == (best >= least ? best : 0), "not the latest of the longest matches, or not what stood behind it");
    }
    require(found > cases / 4 && into_itself > 100 && images > 20, "the texts did not try it");
    std::mt19937 far(5);   // what a window waits for it, at worst: a long conversation without a match
    std::vector<int> t;
    for (int i = 0; i < 200000; ++i) t.push_back(int(far() % 5000));
    const auto t0 = std::chrono::steady_clock::now();
    size_t none = 0;
    for (int i = 0; i < 20; ++i) t.back() = i, none += lookup_behind(t, 8, 10).words.size();
    std::printf("a lookup from the end of a text: %ld cases, %ld found, %ld of them into themselves, %ld up to an image: PASS; 200,000 tokens without one %.0f us (%zu)\n", cases, found, into_itself,
                images, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20, none);
}

// Lanes that write given texts, with a block source that is mostly right about them.
struct Writers {
    std::vector<std::vector<int>> text;
    int prompt = 0;   // tokens there before the first window, its row among them
    Writers(std::mt19937& r, int lanes, int prompt_, int n, unsigned wrong) : prompt(prompt_) {
        for (int i = 0; i < lanes; ++i) text.push_back(copied_text(r, n, 300));
        const unsigned salt = r();
        const auto mix = [salt](int a, int b) {
            unsigned x = (unsigned(a) * 2654435761u) ^ (unsigned(b) * 40503u + salt);
            x = (x ^ (x >> 15)) * 2246822519u;
            return x ^ (x >> 13);
        };
        block_says = [this, mix, wrong](int lane, int place) {
            const auto& t = text[(size_t) lane];
            return place < (int) t.size() && mix(lane, place) % 100 >= wrong ? t[(size_t) place] : 80000 + place;
        };
        block_chance = [mix](int token, int place) { return mix(token, place) % 6 ? 0.97f : 0.6f + 0.3f * float(mix(place, token) % 100) / 100.f; };
        model_says = [this](int lane, int place, int token) {   // (behind a wrong row nobody asks: a token no text has)
            const auto& t = text[(size_t) lane];
            return place + 1 < (int) t.size() && token == t[(size_t) place] ? t[(size_t) place + 1] : 90000 + place;
        };
    }
    ~Writers() { block_says = nullptr, block_chance = nullptr, model_says = nullptr, model_law = nullptr; }
    void begin(Engine& e, std::vector<BatchLane>& lanes) const {
        lanes.assign(text.size(), {});
        for (int i = 0; i < (int) text.size(); ++i) {
            const auto& t = text[(size_t) i];
            e.use_lane(i);
            e.prefill({t.begin(), t.begin() + prompt - 1}, t[(size_t) prompt - 1]);
            lanes[(size_t) i].start(i, {}, {}, {t.begin(), t.begin() + prompt});
        }
        e.use_lane(0);
    }
};
std::vector<BatchLane*> all_of(std::vector<BatchLane>& lanes) {
    std::vector<BatchLane*> p;
    for (auto& L : lanes) p.push_back(&L);
    return p;
}
void behind_setting(const char* value) { require((value ? setenv("FNX_BLOCK_LOOKUP", value, 1) : unsetenv("FNX_BLOCK_LOOKUP")) == 0, "could not set FNX_BLOCK_LOOKUP"); }

// The same state planned without and with it: the drafts there were stay, each lane's; behind a whole block, and only there, stand the words that followed the longest match, in the rows that
// are left, within what the lane may still write and the context holds.
void rows_behind_the_block() {
    script = {"rows behind the block", {}, {}};
    require(unsetenv("FNX_BATCH_FIXED") == 0 && setenv("FNX_BLOCK_CONF", "0.7", 1) == 0, "could not leave the choice to the planner");
    Model model("");
    std::mt19937 r(23);
    long cases = 0, more = 0, added = 0, full = 0, no_block = 0, by_output = 0, by_context = 0, two = 0, alone = 0, lookups = 0;
    for (; cases < 6000; ++cases) {
        const int lanes = 1 + int(r() % 4), prompt = 30 + int(r() % 300);
        const Writers w(r, lanes, prompt, prompt + 40, 1);
        const bool clip = r() % 2, tight = r() % 4 == 0, trusted = r() % 4 == 0;   // trusted: the lanes' lookups have always stood, so they win over a block and offer many
        const int context = tight ? prompt + 1 + int(r() % 14) : 4096;
        std::vector<int> limit;
        for (int i = 0; i < lanes; ++i) limit.push_back(clip ? 2 + int(r() % 16) : 1000);
        set_batch_clip(clip);
        std::vector<std::vector<int>> drafts[2];
        std::vector<int> ctx_size;
        std::vector<bool> from_block;   // (a lookup may offer the same words)
        for (const int on : {0, 1}) {
            behind_setting(on ? "8" : nullptr);
            Engine e(model, context, lanes);
            BatchDecoder dec(e, 5, 15, {eos}, BatchDrafts::block);
            std::vector<BatchLane> b;
            w.begin(e, b);
            for (auto& L : b)
                if (trusted) L.lk_tried.assign(MAXT, 50.), L.lk_stood = L.lk_tried;
            dec.window(all_of(b), limit, [](int, int) {});
            for (const auto& L : b) drafts[on].push_back(L.drafts), ctx_size.push_back((int) L.ctx.size()), from_block.push_back(L.block);
            for (const auto& L : b) require(L.qs.size() == L.drafts.size() && std::all_of(L.qs.begin(), L.qs.end(), [](const Dist& q) { return q.ids.empty(); }), "a word behind the block is not a fixed draft");
        }
        int rows = lanes, was = lanes, gained = 0;
        for (int i = 0; i < lanes; ++i) {
            const auto &off = drafts[0][(size_t) i], &on = drafts[1][(size_t) i];
            rows += (int) on.size(), was += (int) off.size();
            require(on.size() >= off.size() && std::equal(off.begin(), off.end(), on.begin()), "a lane has lost a draft, or has another");
            lookups += !from_block[(size_t) i] && off.size() >= 5;
            require(ctx_size[(size_t) i] == prompt + 1 && ctx_size[size_t(lanes + i)] == prompt + 1, "the drafts stayed in the lane's text");
            const int room = std::min(clip ? limit[(size_t) i] - 2 : MAXT - 1, context - prompt - 1);   // (one token is out, the window makes one more than its drafts)
            require((int) on.size() <= std::max(0, room), "more drafts than the lane may write or the context holds");
            std::vector<int> t(w.text[(size_t) i].begin(), w.text[(size_t) i].begin() + prompt + 1), block;
            double p = 1.0;
            for (int j = 1; j <= 5; ++j) block.push_back(block_says(i, prompt + j)), p *= block_chance(block.back(), j);
            t.insert(t.end(), block.begin(), block.end());
            const auto [want, match] = lookup_behind(t, 8, 10);
            if (lanes == 1 && from_block[0] && off == block) {   // (alone it gets every row whose chance is a half or more)
                size_t n = 0;
                while (n < want.size() && (int) n + 5 < room && (p *= behind_stands(match)) >= 0.5) ++n;
                require(on.size() == 5 + n, "fewer or more words than their chances say");
                ++alone;
            }
            if (on.size() == off.size()) continue;
            require(from_block[(size_t) i] && from_block[size_t(lanes + i)] && off == block, "behind something else than a whole block");
            require(on.size() - 5 <= want.size() && std::equal(on.begin() + 5, on.end(), want.begin()), "other words than the conversation's");
            ++gained, added += long(on.size()) - 5, by_output += clip && (int) on.size() == room, by_context += tight && (int) on.size() == context - prompt - 1;
        }
        require(rows <= MAXT, "more rows than a window has");
        more += gained > 0, two += gained > 1, full += gained && rows == MAXT, no_block += !gained;
    }
    require(more > cases / 10 && two > 50 && full > 50 && by_output > 20 && by_context > 20 && no_block > cases / 10 && alone > 100 && lookups > 100, "the texts did not try it");
    set_batch_clip(false);
    std::printf("rows behind the block: %ld plans, %ld with %ld more drafts, two lanes in %ld, %ld full windows, %ld lanes at their output's end and %ld at the context's, %ld with a lookup of five and more: PASS\n", cases, more, added,
                two, full, by_output, by_context, lookups);
}

// Greedy text is the model's, with it as without, in one group of streams or two; it takes fewer windows.
void same_text_behind_the_block() {
    script = {"greedy text with a lookup behind the block", {}, {}};
    Model model("");
    std::mt19937 r(31);
    long windows[2] = {0, 0}, tokens = 0;
    for (int it = 0; it < 60; ++it) {
        const int lanes = 1 + it % 4, groups = lanes > 1 ? 1 + it % 2 : 1, prompt = 150, make = 300;   // (a lane has one page of 512 here)
        const Writers w(r, lanes, prompt, prompt + make + 40, 2);
        for (const int on : {0, 1}) {
            behind_setting(on ? "8" : nullptr);
            Engine e(model, 4096, lanes);
            BatchDecoder dec(e, 5, 15, {eos}, BatchDrafts::block);
            std::vector<BatchLane> b;
            w.begin(e, b);
            std::vector<std::vector<int>> out((size_t) lanes);
            std::deque<std::pair<std::vector<int>, BatchDecoder::Pending>> fly;
            const auto launch = [&](const std::vector<int>& ids) {
                std::vector<BatchLane*> ls;
                std::vector<int> go;
                for (int i : ids)
                    if ((int) out[(size_t) i].size() < make) ls.push_back(&b[(size_t) i]), go.push_back(i);
                if (ls.empty()) return;
                BatchDecoder::fit(ls);
                fly.emplace_back(go, dec.launch(ls));
                ++windows[on];
            };
            for (int g = 0, i = 0; g < groups; ++g) {
                std::vector<int> ids;
                for (const int end = lanes * (g + 1) / groups; i < end; ++i) ids.push_back(i);
                launch(ids);
            }
            while (!fly.empty()) {
                auto [ids, p] = std::move(fly.front());
                fly.pop_front();
                std::vector<int> limit;
                for (int i : ids) limit.push_back(make - (int) out[(size_t) i].size());
                dec.settle(p, limit, [&, &ids = ids](int k, int t) { out[(size_t) ids[(size_t) k]].push_back(t); });
                launch(ids);
            }
            for (int i = 0; i < lanes; ++i)
                require(std::equal(out[(size_t) i].begin(), out[(size_t) i].end(), w.text[(size_t) i].begin() + prompt) && (int) out[(size_t) i].size() == make, "another text than the model's");
            tokens += on ? lanes * make : 0;
        }
    }
    const bool saves = windows[1] * 20 < windows[0] * 19;
    std::printf("greedy text with a lookup behind the block: %ld tokens, the model's own; %ld windows without it, %ld with it: %s\n", tokens, windows[0], windows[1], saves ? "PASS" : "FAIL");
    require(saves, "it saves no windows on texts that copy themselves");
}

// With a temperature the text's law is the model's: 40,000 first windows of a lane whose block and lookup make 15 drafts. Each token goes on with the text in 80% of cases, else with one of
// two others, and then leaves it; how far a window comes and how it ends has to lie as that says.
void law_behind_the_block() {
    script = {"the law of a sampled text with a lookup behind the block", {}, {}};
    Model model("");
    std::mt19937 r(47);
    Writers w(r, 1, 100, 200, 0);
    auto& text = w.text[0];
    std::copy(text.begin(), text.begin() + 60, text.begin() + 60);   // the lane's last 40 tokens and its next 20 stood there before
    block_chance = nullptr;
    model_law = [&](int, int place, const int* rows, int j) {
        for (int i = 0; i <= j; ++i)
            if (rows[i] != text[size_t(place + i)]) return std::vector<std::pair<float, int>>{{0.f, 70002}};
        return std::vector<std::pair<float, int>>{{std::log(.8f), text[size_t(place + j + 1)]}, {std::log(.15f), 70000}, {std::log(.05f), 70001}};
    };
    behind_setting("8");
    Sampling s;
    s.temperature = 1.f;
    constexpr int N = 40000, D = 15;
    std::vector<long> ends(size_t(2 * (D + 1) + 1), 0);   // left behind so many tokens of the text, by which way; the last: not at all
    for (int n = 0; n < N; ++n) {
        Engine e(model, 4096, 1);
        BatchDecoder dec(e, 5, 15, {eos}, BatchDrafts::block);
        e.prefill({text.begin(), text.begin() + 99}, text[99]);
        BatchLane lane;
        dec.join(lane, 0, s, std::mt19937_64(uint64_t(n) * 7919 + 13), {text.begin(), text.begin() + 100}, 1000);
        require((int) lane.drafts.size() == D && std::equal(lane.drafts.begin(), lane.drafts.end(), text.begin() + 100), "not the window this is about");
        std::vector<int> out;
        dec.window({&lane}, {1000}, [&](int, int t) { out.push_back(t); });
        size_t k = 0;
        while (k < out.size() && out[k] == text[100 + k]) ++k;
        require(k + 1 >= out.size() && out.size() <= D + 1 && (k == out.size() ? k == D + 1 : out[k] == 70000 || out[k] == 70001), "a window that ends as none can");
        ++ends[k == out.size() ? ends.size() - 1 : 2 * k + size_t(out[k] == 70001)];
    }
    double chi = 0, p = 1;
    for (int k = 0; k <= D; ++k, p *= .8)
        for (const int way : {0, 1}) {
            const double want = N * p * (way ? .05 : .15);
            chi += (double(ends[size_t(2 * k + way)]) - want) * (double(ends[size_t(2 * k + way)]) - want) / want;
        }
    chi += (double(ends.back()) - N * p) * (double(ends.back()) - N * p) / (N * p);
    std::printf("the law of a sampled text with a lookup behind the block: %d windows of 15 drafts, chi-square %.1f with 32 degrees of freedom: %s\n", N, chi, chi < 66.6 ? "PASS" : "FAIL");
    require(chi < 66.6, "the text's law is not the model's");   // (one in 3,000 by chance; the seeds are fixed)
}

void behind_the_block() {
    longest_match();
    rows_behind_the_block();
    same_text_behind_the_block();
    law_behind_the_block();
    script.name = "FNX_BLOCK_LOOKUP";
    Model model("");
    {   // no lookups at all (--lookup 0), or so many drafts and no others (FNX_BATCH_FIXED): none behind the block either
        std::mt19937 r(3);
        Writers w(r, 1, 100, 200, 0);
        std::copy(w.text[0].begin(), w.text[0].begin() + 60, w.text[0].begin() + 60);
        block_chance = nullptr;
        const auto drafts = [&](int lookup, const char* fixed) {
            require((fixed ? setenv("FNX_BATCH_FIXED", fixed, 1) : unsetenv("FNX_BATCH_FIXED")) == 0, "could not set FNX_BATCH_FIXED");
            Engine e(model, 4096, 1);
            BatchDecoder dec(e, 5, lookup, {eos}, BatchDrafts::block);
            std::vector<BatchLane> b;
            w.begin(e, b);
            dec.window(all_of(b), {1000}, [](int, int) {});
            return b[0].drafts.size();
        };
        behind_setting("8");
        require(drafts(15, nullptr) == 15 && drafts(3, nullptr) == 8 && drafts(0, nullptr) == 5 && drafts(15, "5") == 5, "words behind the block that nobody asked for, or none");
        require(unsetenv("FNX_BATCH_FIXED") == 0, "could not clear FNX_BATCH_FIXED");
    }
    Engine e(model, 64);
    const auto refused = [&](const char* v) {
        behind_setting(v);
        try { BatchDecoder dec(e, 5, 15, {eos}, BatchDrafts::block); }
        catch (const std::runtime_error&) { return true; }
        return false;
    };
    for (const char* v : {"-1", "1", "7", "65", "8x", ""}) require(refused(v), "a value it cannot have was taken");
    for (const char* v : {"0", "8", "64"}) require(!refused(v), "a value it can have was refused");
    behind_setting(nullptr);
}

void batch_verify_profile() {
    script.name = "DS41 dynamic planner environment";
    set_batch_clip(false);
    require(unsetenv("FNX_BATCH_FIXED") == 0, "could not enable dynamic planning");
    Model model("");
    Engine engine(model, 64);
    auto rows = [&] {
        BatchDecoder dec(engine, 5, 0, {eos}, BatchDrafts::block);
        BatchLane lane;
        lane.start(0, {}, {}, {100});
        dec.window({&lane}, {20}, [](int, int) {});
        return lane.rows();
    };
    require(rows() == 6, "default dynamic planner changed");
    require(setenv("FNX_DS41_BATCH_VERIFY_MS", "10,13,11,50,51,52,55,72,80,82,84,86,88,90,92,94", 1) == 0,
            "could not set verify profile");
    require(rows() == 3, "DS41 verify profile did not reach the dynamic planner");
    require(unsetenv("FNX_DS41_BATCH_VERIFY_MS") == 0, "could not clear verify profile");
    std::puts("DS41 environment selects the nonlinear dynamic planner: PASS");
}
}  // namespace

int main() {
    try {
        if (setenv("FNX_BLOCK_CONF", "0.7", 1) != 0) throw std::runtime_error("cannot set test block threshold");
        test_no_prompt_tail();
        test_declined_prompt_submission();
        test_idle_prompt_pairs();
        test_reads_cut_short();
        test_reads_in_line();
        int failures = 0;
        require(unsetenv("FNX_DS41_BATCH_VERIFY_MS") == 0 && setenv("FNX_BATCH_FIXED", "5", 1) == 0,
                "could not configure batch test");
        first_window();
        slot_starts();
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
        batch_budgets();
        lane_report_controls();
        verify_timing_report();
        batch_verify_profile();
        windows_without_the_clock();
        block_took = [] { return 10.3; };   // (what a pass over three streams takes on the cards; always the same, since plans with and without the lookup are held to each other)
        for (const bool on : {false, true}) {
            no_clock(on);
            std::printf("---- FNX_DS41_PLAN_NO_CLOCK %s\n", on ? "set" : "not set");
            behind_the_block();
        }
        no_clock(false);
        block_took = nullptr;
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_session_test fixture: %s\n", e.what());
        return 2;
    }
}
