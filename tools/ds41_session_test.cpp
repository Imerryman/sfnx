// Run the real DS41 Session and BatchDecoder against deterministic windows, with no model load or GPU.
#include "../src/batch.hpp"
#include "../src/ds41_admit_overlap.hpp"
#include "../src/ds41_bulk_flow.hpp"
#include "../src/ds41_bulk_lane.hpp"
#include "../src/ds41_prompt_pipeline.hpp"
#include "../src/ds41_vision.hpp"
#include "../src/ds41_verify_timing.hpp"
#include "../src/ds41_win_glue.hpp"
#include "../src/pipe_sched.hpp"
#include "lanes_decode_report.hpp"
#include "serve_sched.hpp"

#include <atomic>
#include <condition_variable>
#include <cmath>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <future>
#include <map>
#include <new>
#include <numeric>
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
    int block_lane = 0;
    std::optional<BlockDraft> picture_block = std::nullopt;
} script;

// Only this exercise scripts chunk boundaries and checkpoint contents.
// All other tests retain their simple prefill and reject checkpoint saves.
struct PromptExercise {
    bool active = false, capable = true, leave_ticket = false, in_bulk = false;   // in_bulk: what the engine says of itself
    int bulk = 0;            // reads of so many rows and more go in bulk, chunks of 50
    bool stops_short = false;   // a bulk read that ends early though nobody asked it to
    bool no_memory = false;     // nor is there any, once it is through, for the history to grow
    bool loses_lane = false;    // a read in windows: its lane is lost behind the first of them, before its callback hears of it
    bool draft_seeds = false;
    size_t room = 0;            // the positions there are pages for when a parked conversation comes back (0: enough)
    size_t taken = 0;           // those taken ahead of a load
    int pool = 0, counted = 0;  // a pool of so many pages as the engine has it: each is some lane's or free, and a lane that is emptied has none (0: nobody counts)
    bool no_host = false;       // the host has no memory for a conversation
    int outstanding = 0;
    std::vector<int> pair_starts, checkpoints, bulk_reads, bulk_limits, bulk_starts;
    std::vector<std::pair<int, int>> resumed_pictures;
    std::vector<int> prompt, parked, loaded;   // prompt: any tokens, not the count from one; positions whole states were saved at, and put back
} prompt_test;

struct BatchWindow {
    std::vector<int> lanes, counts, rows;
    bool finished = false;
};
std::map<Engine::Ticket, BatchWindow> pending;
Engine::Ticket next_ticket = 0;
std::vector<std::vector<int>> block_lanes;
constexpr int eos = 99;

// The stage's lock, which knows whose it is
struct Gate {
    std::mutex m;
    std::atomic<std::thread::id> owner{};
    bool mine() const { return owner == std::this_thread::get_id(); }
    void lock() { if (mine()) throw std::logic_error("a thread waits for a stage that it holds itself"); m.lock(), owner = std::this_thread::get_id(); }
    void unlock() { owner = std::thread::id{}, m.unlock(); }
};
// FNX_DS41_WIN_GLUE: what the engine puts on the streams of its two stages, and in which order, with the real scheduler of their parts
struct Streams {
    bool active = false;
    std::unique_ptr<PipeSched> sched;
    std::map<Engine::Ticket, unsigned> of;      // the scheduler's number
    std::vector<std::string> stage[2];          // each stage's stream
    Gate gate;                                  // of the last stage (Engine::bulk_gate)
    float acceptance = 1.f;                     // of the block source's words
    double draft_ms = 0;                        // what the planner hears of a draft
    bool given = true;                          // the engine's next window behind a draft is launched (false: that launch fails)
    std::map<Engine::Ticket, std::pair<int, Engine::Penalties>> told;   // top_ahead's, until they are asked for
    std::map<Engine::Ticket, bool> made;        // on the stream already
    std::map<Engine::Ticket, std::vector<int>> rows;
    Engine::Ticket out = 0;                     // finished last
    bool drafting = false, drafted = false;     // a draft is queued and not back; there has been one since the last window finished
    int drafts = 0, top_waits = 0, behind_draft = 0, behind_result = 0, no_draft = 0, at_finish = 0;
    Engine::Ticket fails = 0;                   // this window's cards flag an error
    void part(Engine::Ticket t, bool held) {   // (Engine::stage_part)
        const auto lock = held ? std::unique_lock<Gate>{} : std::unique_lock<Gate>(gate);
        if (!gate.mine()) throw std::logic_error("a window's part without the stage's lock");
        if (!given && drafting) throw std::runtime_error("graph launch: refused by card 6");
        stage[1].push_back("window " + std::to_string(t));
        if (told.count(t)) stage[1].push_back("best " + std::to_string(t)), made[t] = true;
    }
    int next(const std::vector<PipeSched::Part>& parts, bool held = false) {
        for (const auto& p : parts)
            for (const auto& [t, id] : of)
                if (id == p.first) part(t, held);
        return int(parts.size());
    }
} streams;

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
    std::function<bool()> unwanted;
};
std::map<long, OnWay> on_way;
long posted = 0;
std::atomic<size_t> no_memory_from{0};   // the next allocation of so many bytes or more fails (0: none does)

// What the cards hold of a lane's last rows: their tokens, each over the one RING rows before it. A saved state takes them along as they are.
constexpr int RING = 64;
std::map<int, std::vector<int>> rings;   // [lane]
std::map<int, std::vector<int>> draft_rings;
struct SavedRings { std::vector<int> target, draft; };
std::map<const Engine::SeqState*, SavedRings> saved_rings;
void ring_rows(int lane, int from, const std::vector<int>& tokens, int first, int n) {
    auto& ring = rings[lane];
    ring.resize(RING, -1);
    for (int t = first; t < first + n; ++t) ring[size_t(from + t) % RING] = tokens[size_t(t)];
    if (prompt_test.draft_seeds) {
        auto& draft = draft_rings[lane];
        draft.resize(RING, -1);
        for (int t = first; t < first + n; ++t)
            if (ds41::seed_draft_window(ds41::image_cell(tokens[size_t(t)])))
                draft[size_t(from + t) % RING] = tokens[size_t(t)];
    }
}
bool ring_holds(int lane, const std::vector<int>& history, bool draft = false) {
    auto& ring = (draft ? draft_rings : rings)[lane];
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
    draft_rings.clear();
}
Engine::~Engine() = default;

void Engine::take_lane(int lane) { use_lane(lane); }
void Engine::use_lane(int lane) {
    require(lane >= 0 && (size_t) lane < lanes_.size(), "unexpected lane");
    if (lane != cur_ && !pending_.empty()) throw std::runtime_error("use_lane: a window is not committed");   // (as the engine does)
    lanes_[cur_].pos = pos_, lanes_[cur_].history = std::move(history_);
    pos_ = lanes_[lane].pos, history_ = std::move(lanes_[lane].history);
    cur_ = lane;
}
void Engine::set_images(const std::vector<Image>& images) { lanes_[size_t(cur_)].images = images; }
void Engine::reset() {
    require(pending_.empty(), "reset with an uncommitted window");
    refuse_in_line("reset");
    history_.clear();
    pos_ = 0;
    lanes_[size_t(cur_)].read_to = 0;
    lanes_[size_t(cur_)].images.clear();
    draft_rings.erase(cur_);
    prompt_test.taken = 0;
    release_pages();
}
// (as in src/ds41_prefill.cu and src/engine_common.cu)
void Engine::ensure_pages_of(int lane, int n) {
    if (!prompt_test.pool) return;
    if (prompt_test.counted != prompt_test.pool) {   // (a new pool: nobody has a page of it yet)
        free_pages_.assign(size_t(prompt_test.counted = prompt_test.pool), 0);
        for (auto& l : lanes_) l.pages.clear();
    }
    auto& have = lanes_[size_t(lane)].pages;
    const int want = (n + KVP_POS - 1) / KVP_POS;
    if (want - int(have.size()) > int(free_pages_.size())) throw Refused("logical page pool full");
    for (; int(have.size()) < want; free_pages_.pop_back()) have.push_back(free_pages_.back());
}
void Engine::release_pages() {
    if (!prompt_test.pool) return;
    auto& have = lanes_[size_t(cur_)].pages;
    free_pages_.insert(free_pages_.end(), have.begin(), have.end()), have.clear();
}

bool Engine::can_pair_prompt() const {
    return prompt_test.active && prompt_test.capable && !on_prefill_chunk && !on_prefill_submitted && !dump;
}
bool Engine::reads_in_bulk() const { return prompt_test.in_bulk; }
int Engine::prompt_segment(size_t left) const {
    return can_pair_prompt() ? ds41::segment_rows(left, prompt_test.bulk, read_to() != 0) : 0;
}
int Engine::in_flight() const { return prompt_test.outstanding; }
void Engine::start_next(bool held) {
    if (streams.active) (streams.drafting ? streams.behind_draft : streams.drafted ? streams.behind_result : streams.no_draft) += streams.next(streams.sched->next(), held);
}

void Engine::prefill(const std::vector<int>& tokens, int after) {
    const PromptPhase phase(*this);
    ensure_pages_of(cur_, pos_ + int(tokens.size()));
    if (prompt_test.active) {
        const auto& p = prompt_test.prompt;
        if (p.empty()) require(tokens.front() == pos_ + 1 && after == pos_ + int(tokens.size()) + 1, "wrong segment or seed");
        else require(std::equal(tokens.begin(), tokens.end(), p.begin() + pos_) && after == p[size_t(pos_) + tokens.size()], "wrong segment or seed");
        require(!read_to() || pos_ + int(tokens.size()) >= read_to(), "a lane whose read was stopped is asked to stop before that read's end");   // (the engine's rule)
        require(ring_holds(cur_, history_), "a read goes on behind rows that are not the lane's own");
        const bool pictures = std::any_of(tokens.begin(), tokens.end(), ds41::image_cell);
        const bool resumes_picture = pictures && read_to();
        if (resumes_picture) prompt_test.resumed_pictures.emplace_back(pos_, pos_ + int(tokens.size()));
        require(on_prefill_chunk || resumes_picture || !pictures || ds41::vision_bulk(),
                "picture rows entered bulk reads or chained windows");
        if (bulk_resume) {
            ds41::read_vision_spans(tokens, [&](size_t start, size_t end, bool picture) {
                return prefill_span(std::vector<int>(tokens.begin() + start, tokens.begin() + end), picture, start) == end - start;
            });
        } else {
            prefill_span(tokens, pictures, 0);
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

size_t Engine::prefill_span(const std::vector<int>& tokens, bool picture, size_t offset) {
    if (prompt_test.bulk && int(tokens.size()) >= prompt_test.bulk) {
        const int got = ds41::read_bulk_span(picture, picture && ds41::vision_bulk(), !on_prefill_chunk,
                                            bulk_resume, int(offset), on_prefill_chunk, [&] {
            prompt_test.bulk_starts.push_back(pos_);
            // The real read's order of things (ds41_bulk_flow.hpp) and what it does with the lane (ds41_bulk_lane.hpp), with nothing for the cards to do but to put its
            // rows into the ring. A chunk ends once the one before it has been told of, if anybody is.
            std::vector<int> chunks, at{0};
            for (int left = int(tokens.size()); left > 0; left -= chunks.back()) chunks.push_back(std::min(50, left)), at.push_back(at.back() + chunks.back());
            std::exception_ptr theirs;
            const int rows = bulk_on_lane(tokens, picture, bulk_beside, [&](const std::function<bool()>& beside) {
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
                if (bulk_through) work.through = [&](int n) { told = n, bulk_through(int(offset) + n); };
                if (beside) work.beside = [&] { return ++others, beside(); };
                std::atomic<bool> broken{false};
                ds41::BulkFlow flow(broken, chunks, 1, 2, 2, false);
                const int read = flow.run(work);
                if (flow.failed()) std::rethrow_exception(flow.failed());
                theirs = flow.beside_failed;
                if (prompt_test.no_memory) history_.shrink_to_fit(), no_memory_from = 10000;
                return at[size_t(read)];
            });
            prompt_test.bulk_reads.push_back(rows), prompt_test.bulk_limits.push_back(bulk_most);
            if (theirs) std::rethrow_exception(theirs);
            return rows;
        });
        if (got) return size_t(got);
    }
    if (!on_prefill_chunk && !(picture && read_to())) {
        require((tokens.size() == 64 || read_to()) && can_pair_prompt() && !in_flight(), "bad pair submission");
        { const PromptRows own(*this); refuse_window(cur_, "verify"); }   // (its windows)
        prompt_test.pair_starts.push_back(pos_);
        ring_rows(cur_, pos_, tokens, 0, int(tokens.size()));
        history_.insert(history_.end(), tokens.begin(), tokens.end());
        pos_ += int(tokens.size());
        prompt_test.outstanding = int(prompt_test.leave_ticket);
        return tokens.size();
    }
    for (size_t i = 0; i < tokens.size();) {
        const int n = lane_has_images(cur_) ? int(ds41::image_window_end(tokens, i, 32) - i)
                                            : ds41::prompt_chunk(tokens.size() - i, 32);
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
        if (on_prefill_chunk) on_prefill_chunk(int(offset + i));
    }
    return tokens.size();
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
    if (prompt_test.draft_seeds) ring_rows(cur_, pos_, pending_, 0, n);
    history_.insert(history_.end(), pending_.begin(), pending_.begin() + n);
    pos_ += n;
    pending_.clear();
}

int Engine::line_least() const { return 33; }
int Engine::line_most() const { return 4096; }
long Engine::line_post(const std::vector<int>& tokens, std::function<bool()> unwanted) {
    const auto& p = prompt_test.prompt;
    require(std::equal(tokens.begin(), tokens.end(), p.begin() + pos_) && pos_ + tokens.size() + 1 == p.size(), "a piece in line is all that is left of its prompt");
    require(ring_holds(cur_, history_), "a read goes on behind rows that are not the lane's own");
    refuse_half_read(cur_, "line_post");
    if (prompt_test.room && size_t(pos_) + tokens.size() > prompt_test.room) throw Refused("no pages for " + std::to_string(size_t(pos_) + tokens.size()));
    ensure_pages_of(cur_, pos_ + int(tokens.size()));
    return line_lend(tokens, false, [&] {
        if (prompt_test.no_memory) throw std::bad_alloc();
        on_way[++posted] = {cur_, pos_, tokens};
        on_way[posted].unwanted = unwanted;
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
std::vector<BlockDraft> Engine::draft_block(const std::vector<int>& lanes, const std::vector<int>& anchors, bool next) {
    (void) block_requests(lanes, anchors);   // (the engine's own checks)
    if (streams.active) {
        std::unique_lock<Gate> held(streams.gate);
        last_draft_ms = streams.draft_ms;
        streams.stage[1].push_back("draft " + std::to_string(++streams.drafts));
        streams.drafting = streams.drafted = true;
        static ds41::SubmitWatch watch([](const std::string&) { std::fprintf(stderr, "ds41_session_test: a launch behind a draft stands still\n"), std::_Exit(2); });
        if (next) {
            ds41::SubmitWatch::Armed armed(watch, ds41::SubmitWatch::Clock::now() + std::chrono::seconds(20));
            ds41::submit_behind(held, armed, [this](bool mine) { start_next(mine); });
        }
        streams.drafting = false;
    }
    if (prompt_test.draft_seeds)
        for (size_t i = 0; i < lanes.size(); ++i)
            if (lane_has_images(lanes[i]))
                require(!ds41::image_draft_token(anchors[i]) && ring_holds(lanes[i], lane_history(lanes[i]), true),
                        "a picture draft used an image anchor or an incomplete seed ring");
    if (script.block) {
        require(lanes == std::vector<int>{script.block_lane} && anchors == std::vector<int>{12}, "unexpected block request");
        ++script.block_calls;
        return {*script.block};
    }
    block_lanes.push_back(lanes);
    std::vector<BlockDraft> out(lanes.size());
    if (script.empty_block) return out;
    for (size_t i = 0; i < lanes.size(); ++i) {
        if (script.picture_block && lane_has_images(lanes[i])) out[i] = *script.picture_block;
        else for (int j = 1; j <= 5; ++j) out[i].push_back({anchors[i] + j, streams.active ? streams.acceptance : 1.f, {}});
    }
    return out;
}

Engine::Ticket Engine::launch_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& rows) {
    require(!lanes.empty() && lanes.size() == counts.size() && rows.size() <= MAXT, "invalid verify shape");
    size_t total = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        refuse_window(lanes[i], "launch_rows");
        require(counts[i] > 0 && lane_pos(lanes[i]) + counts[i] <= max_ctx_, "invalid verify count");
        ensure_pages_of(lanes[i], lane_pos(lanes[i]) + counts[i]);
        total += counts[i];
        for (const auto& window : pending)
            require(std::find(window.second.lanes.begin(), window.second.lanes.end(), lanes[i]) == window.second.lanes.end(),
                    "lane already in flight");
    }
    require(total == rows.size(), "row counts disagree with packed rows");
    pending.emplace(++next_ticket, BatchWindow{lanes, counts, rows});
    if (streams.active) {
        streams.of[next_ticket] = streams.sched->launch(lanes);
        streams.rows[next_ticket] = rows;
        streams.stage[0].push_back("window " + std::to_string(next_ticket));
    }
    return next_ticket;
}
bool Engine::top_ahead(Ticket t, const Penalties& pen) {
    require(streams.active && streams.sched->get(streams.of.at(t)).parts == 1 && !streams.told.count(t), "the best words asked for behind their window's last part");
    streams.told[t] = {int(pending.at(t).rows.size()), pen};
    return true;
}

std::vector<int> Engine::finish(Ticket t) {
    BatchWindow& w = pending.at(t);
    require(!w.finished, "ticket finished twice");
    if (streams.active) {
        streams.at_finish += streams.next(streams.sched->due(streams.of.at(t)));
        if (streams.fails == t) throw std::runtime_error("a card's error");
        streams.sched->finished(streams.of.at(t));
        streams.out = t;
        streams.drafted = false;
    }
    w.finished = true;
    std::vector<int> out;
    for (int token : w.rows) out.push_back(token == 200 ? eos : token + 1);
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
    if (streams.active) {
        require(!streams.told.count(t), "a window's best words were made and nobody took them");
        streams.sched->committed(streams.of.at(t));
        streams.of.erase(t);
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
std::shared_ptr<Engine::SeqState> Engine::save_state(bool kv, bool) {
    if (!prompt_test.active || (kv && prompt_test.prompt.empty()) || in_flight()) throw std::logic_error("unexpected save_state");
    if (kv && prompt_test.no_host) throw std::runtime_error("save_state: host memory for a conversation");
    auto saved = std::make_shared<SeqState>();
    saved->tokens = history_, saved->read_to = lanes_[size_t(cur_)].read_to, saved->kv = kv;
    saved_rings[saved.get()] = {rings[cur_], draft_rings[cur_]};
    for (const Image& im : lanes_[size_t(cur_)].images) {
        const int n = std::min(im.n, pos_ - im.cell);
        if (n > 0) saved->images.push_back({im.cell, n, n, 1, nullptr});
    }
    if (!kv) refuse_half_read(cur_, "save_state");   // (as the engine does)
    refuse_in_line("save_state");
    (kv ? prompt_test.parked : prompt_test.checkpoints).push_back(pos_);
    return saved;
}
// (all the pages for n positions, or none; as Qwen's and Nano's engines ask for them)
void Engine::ensure_pages(int n) {
    if (prompt_test.pool) return ensure_pages_of(cur_, n);
    if (on_pool_short) on_pool_short(cur_, 1);
    if (prompt_test.room && size_t(n) > prompt_test.room) throw Refused("no pages for " + std::to_string(n));
    prompt_test.taken = size_t(n);
}
void Engine::trim_pages() {
    prompt_test.taken = 0;
    auto& have = lanes_[size_t(cur_)].pages;
    for (const size_t keep = size_t(pos_ / KVP_POS + 1); prompt_test.pool && have.size() > keep; have.pop_back()) free_pages_.push_back(have.back());
}
void Engine::load_state(const SeqState& s) {
    if (prompt_test.prompt.empty()) throw std::logic_error("unexpected load_state");
    refuse_in_line("load_state");
    if (s.kv && prompt_test.taken < s.tokens.size()) ensure_pages(int(s.tokens.size()));
    prompt_test.taken = 0;
    history_ = s.tokens;
    const auto& state = saved_rings.at(&s);
    rings[cur_] = state.target, draft_rings[cur_] = state.draft;
    pos_ = int(s.tokens.size());
    lanes_[size_t(cur_)].read_to = s.read_to;
    set_images(s.images);
    trim_pages();
    prompt_test.loaded.push_back(pos_);
}
size_t Engine::SeqState::total() const {
    if (!prompt_test.active) throw std::logic_error("unexpected state size");
    return tokens.size() * sizeof(int);
}
int Engine::draft(int, bool, int, const std::vector<int>&, int, const Penalties::Row*, bool) {
    throw std::logic_error("unexpected MTP draft");
}
std::vector<std::vector<std::pair<float, int>>> Engine::top_tokens(int T, const Penalties& pen) {
    if (!streams.active) throw std::logic_error("unexpected sampled window");
    const auto& rows = streams.rows.at(streams.out);
    if (const auto it = streams.told.find(streams.out); it != streams.told.end()) {
        require(streams.made[streams.out], "the best words are taken and were never made");
        ds41::same_question(streams.out, it->second.first, it->second.second, T, pen);
        streams.told.erase(it);
    } else {
        streams.stage[1].push_back("best " + std::to_string(streams.out));
        ++streams.top_waits;
    }
    // a row's scores: the word after its own is the likeliest, the seven behind it less and less, and the penalties count
    require(T == int(rows.size()) && (pen.rows.empty() || pen.rows.size() == rows.size()), "candidates for other rows than the window's");
    std::vector<std::vector<std::pair<float, int>>> out;
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<float, int>> r;
        for (int k = 0; k < 8; ++k) {
            const int token = rows[size_t(t)] == 200 && !k ? eos : rows[size_t(t)] + 1 + k;
            float score = 6.f - 1.5f * float(k);
            if (!pen.rows.empty())
                for (const auto& [penalized, count] : pen.rows[size_t(t)].counts)
                    if (penalized == token) score = (score <= 0 ? score * pen.rows[size_t(t)].repeat : score / pen.rows[size_t(t)].repeat) - float(count) * pen.rows[size_t(t)].freq - pen.rows[size_t(t)].present;
            r.emplace_back(score, token);
        }
        std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        out.push_back(std::move(r));
    }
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
            if (scenario == 2 && seen.size() == 1) std::this_thread::sleep_for(std::chrono::milliseconds(3)), throw Interrupt{};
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
            require(stats.prompt_ms >= 3, "a stopped read says how long it took");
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
void test_picture_text_spans() {
    script = {"fast text spans around picture rows", {}, {}};
    constexpr int picture_at = 150, picture_rows = 40, keep = 173, body = 350;
    const std::vector<float> rows(picture_rows * N);
    for (const bool bulk : {true, false}) {
        prompt_test = {};
        prompt_test.active = true;
        prompt_test.bulk = bulk ? 64 : 0;
        for (int i = 0; i <= body; ++i)
            prompt_test.prompt.push_back(i >= picture_at && i < picture_at + picture_rows ? Engine::IMAGE_TOK + i : i + 1);
        Model model("");
        Engine engine(model, 512);
        Session session(engine, 3, 3, {eos}, 248045, 8192);
        ReadHints hints;
        hints.pair_prompt = true;
        hints.keep = keep;
        hints.images = {{picture_at, picture_rows, picture_rows, 1, rows.data()}};
        std::vector<int> seen, under_way;
        hints.under_way = [&](int done, int total) {
            require(total == body + 1 && done >= engine.pos(), "bulk progress lost its absolute offset");
            under_way.push_back(done);
        };
        const auto progress = [&](int done, int total) {
            require(total == body + 1 && engine.pos() == done && !engine.in_flight() &&
                    engine.history() == std::vector<int>(prompt_test.prompt.begin(), prompt_test.prompt.begin() + done),
                    "mixed progress is ahead of the committed prompt");
            seen.push_back(done);
        };
        GenStats stats;
        session.read(prompt_test.prompt, stats, progress, hints);
        require(engine.pos() == body && ring_holds(0, engine.history()) && session.checkpoint_within(body) == keep,
                "mixed prefill moved the checkpoint or final prompt position");
        if (bulk) {
            require(prompt_test.bulk_reads == std::vector<int>({150, 160}) && prompt_test.pair_starts.empty() &&
                    under_way == std::vector<int>({0, 50, 100, 240, 290, 340}) &&
                    seen == std::vector<int>({150, 166, 173, 189, 190, 350}),
                    "text did not read in bulk on both sides or picture windows crossed a checkpoint");
        } else {
            require(prompt_test.bulk_reads.empty() &&
                    prompt_test.pair_starts == std::vector<int>({0, 64, 190, 254}) &&
                    seen == std::vector<int>({64, 128, 144, 150, 166, 173, 189, 190, 254, 318, 350}),
                    "text did not chain on both sides or picture windows crossed a checkpoint");
        }
        prompt_test.prompt[195] = 999;
        prompt_test.bulk_reads.clear();
        prompt_test.pair_starts.clear();
        seen.clear();
        session.read(prompt_test.prompt, stats, progress, hints);
        require(stats.reused == keep && prompt_test.loaded == std::vector<int>{keep} &&
                seen.at(0) == 189 && seen.at(1) == 190 && engine.pos() == body && ring_holds(0, engine.history()),
                "reading from a restored checkpoint inside a picture lost its suffix or row order");
        require(bulk ? prompt_test.bulk_reads == std::vector<int>{160}
                     : prompt_test.pair_starts == std::vector<int>({190, 254}),
                "text after a restored picture lost its fast path");
    }
    prompt_test = {};
}

void test_read_resumes_across_picture() {
    script = {"stopped read in a picture conversation", {}, {}};
    constexpr int prefix = 1150, cut = prefix + 50, picture_rows = 40;
    constexpr int old_end = 2300, new_end = 2700;
    const std::vector<float> rows(picture_rows * N);

    for (int arm = 0; arm < 8; ++arm) {
        const bool parked = arm % 2, bulk = arm >= 2 && arm < 6, picture_held = arm >= 4 && arm < 6;
        const int picture_at = picture_held ? 900 : 1500, picture_end = picture_at + picture_rows;
        std::vector<int> prompt(new_end + 1);
        std::iota(prompt.begin(), prompt.end(), 1);
        const auto insert_picture = [&] {
            for (int i = picture_at; i < picture_end; ++i) prompt[size_t(i)] = Engine::IMAGE_TOK + i;
        };
        if (picture_held) insert_picture();
        const std::vector<int> before(prompt.begin(), prompt.begin() + prefix + 1);
        const std::vector<int> old(prompt.begin(), prompt.begin() + old_end + 1);
        if (!picture_held) insert_picture();
        const std::vector<Engine::Image> images{{picture_at, picture_rows, picture_rows, 1, rows.data()}};
        if (bulk) setenv("FNX_DS41_VISION_RESUME_BULK", "1", 1);
        else unsetenv("FNX_DS41_VISION_RESUME_BULK");
        if (arm >= 6) setenv("FNX_DS41_VISION_BULK", "1", 1);
        else unsetenv("FNX_DS41_VISION_BULK");
        prompt_test = {};
        prompt_test.active = prompt_test.in_bulk = true;
        prompt_test.bulk = 64;
        Model model("");
        Engine engine(model, 4096, 2);
        auto cache = std::make_shared<ConvCache>();
        cache->budget = 1 << 20;
        Session first(engine, 3, 3, {eos}, 248045, cache, 0), second(engine, 3, 3, {eos}, 248045, cache, 1);
        const auto progress = [&](int done, int) {
            require(engine.pos() == done && !engine.in_flight(), "reported rows before they committed");
        };
        GenStats st;
        ReadHints hints;
        hints.pair_prompt = true;
        if (picture_held) hints.images = images;
        prompt_test.prompt = before;
        first.read(before, st, progress, hints);
        prompt_test.prompt = old;
        hints.go_on = [] { return false; };
        try {
            first.read(old, st, [](int, int) { throw Interrupt{}; }, hints);
            require(false, "the text read did not stop");
        } catch (const Interrupt&) {}
        require(engine.pos() == cut && engine.read_to() == old_end, "the text read did not leave a half-read lane");
        bool draft_refused = false;
        try { (void) engine.block_requests({engine.lane()}, {prompt[cut]}); }
        catch (const std::logic_error&) { draft_refused = true; }
        require(draft_refused, "drafted from the half-read lane");
        if (parked) first.park();
        prompt_test.prompt = prompt;
        prompt_test.bulk_starts.clear();
        prompt_test.bulk_reads.clear();
        prompt_test.checkpoints.clear();
        hints.keep = old_end - 100;   // ineligible even after a picture edge
        hints.go_on = nullptr;
        hints.images = images;
        Session& next = parked ? second : first;
        int from = cut;
        if (bulk) {
            hints.go_on = [] { return false; };
            try {
                next.read(prompt, st, [&](int done, int total) {
                    progress(done, total);
                    require(done == cut + 50 && engine.read_to() == old_end, "a second stop changed the original read boundary");
                    throw Interrupt{};
                }, hints);
                require(false, "the resumed picture request did not stop");
            } catch (const Interrupt&) {}
            require(prompt_test.bulk_reads == std::vector<int>{50} && prompt_test.checkpoints.empty() &&
                    !engine.bulk_resume && !engine.bulk_go_on && !engine.on_prefill_chunk,
                    "a stopped bulk span lost its progress, saved too early, or left callbacks installed");
            hints.go_on = nullptr;
            from += 50;
        }
        std::vector<int> through;
        hints.under_way = [&](int done, int) { through.push_back(done); };
        next.read(prompt, st, progress, hints);
        require(st.reused == from && engine.pos() == new_end && !engine.read_to() &&
                engine.history() == std::vector<int>(prompt.begin(), prompt.end() - 1),
                "the restarted request lost its prefix or left a half-read lane");
        require(prompt_test.checkpoints.empty(), "the old read boundary allowed a checkpoint too early");
        if (picture_held) {
            require(prompt_test.resumed_pictures.empty() &&
                    prompt_test.bulk_starts == std::vector<int>{cut, from, old_end} &&
                    prompt_test.bulk_reads == std::vector<int>{50, old_end - from, new_end - old_end},
                    "a picture already in the cache kept text from bulk or moved the original end");
        } else if (bulk) {
            require(prompt_test.resumed_pictures == std::vector<std::pair<int, int>>{{cut, old_end}, {from, old_end}} &&
                    prompt_test.bulk_starts == std::vector<int>{cut, from, picture_end, old_end} &&
                    prompt_test.bulk_reads == std::vector<int>{50, picture_at - from, old_end - picture_end, new_end - old_end},
                    "resume sent a picture to bulk, crossed a boundary, or missed a text span");
            require(through.size() >= 2 && std::is_sorted(through.begin(), through.end()) &&
                    through[0] == from && through[1] == from + 50 &&
                    std::find(through.begin(), through.end(), picture_end + 50) != through.end() &&
                    through.back() == new_end - 50, "bulk progress lost the offset of a text span");
        } else {
            require(prompt_test.resumed_pictures == std::vector<std::pair<int, int>>{{cut, old_end}} &&
                    prompt_test.bulk_reads == std::vector<int>{new_end - old_end}, "switch off changed the resumed read path");
        }
        require(!parked || prompt_test.loaded == std::vector<int>{cut}, "the test did not restore the parked half-read state");
        const auto drafts = engine.block_requests({engine.lane()}, {prompt.back()});
        require(drafts.at(0).pos == new_end - 1 && drafts[0].anchor == prompt.back(),
                "resumed draft did not begin at the committed prompt end");
    }
    unsetenv("FNX_DS41_VISION_RESUME_BULK");
    unsetenv("FNX_DS41_VISION_BULK");
    prompt_test = {};
}

void test_bulk_picture_checkpoints() {
    script = {"bulk picture spans preserve checkpoints", {}, {}};
    constexpr int first = 100, split = 180, last = 252, body = 360;
    const std::vector<float> pixels((last - first) * N);
    for (const bool enabled : {false, true}) {
        if (enabled) setenv("FNX_DS41_VISION_BULK", "1", 1);
        else unsetenv("FNX_DS41_VISION_BULK");
        prompt_test = {};
        prompt_test.active = prompt_test.in_bulk = true;
        prompt_test.bulk = 64;
        for (int pos = 0; pos <= body; ++pos)
            prompt_test.prompt.push_back(pos >= first && pos < last ? Engine::IMAGE_TOK + pos : pos + 1);
        Model model("");
        Engine engine(model, 512);
        Session session(engine, 3, 3, {eos}, 248045, 8192);
        ReadHints hints;
        hints.pair_prompt = true;
        hints.keep = split;
        hints.images = {{first, last - first, last - first, 1, pixels.data()}};
        GenStats stats;
        session.read(prompt_test.prompt, stats, [&](int done, int) {
            require(done == engine.pos() && !engine.read_to(), "reported an incomplete bulk picture lane");
        }, hints);
        const auto wanted = enabled ? std::vector<int>{100, 80, 72, 108} : std::vector<int>{100, 108};
        require(prompt_test.bulk_reads == wanted && engine.pos() == body &&
                session.checkpoint_within(body) == split && ring_holds(0, engine.history()),
                "picture bulk changed text routing, checkpoint, or row order");
    }
    unsetenv("FNX_DS41_VISION_BULK");
    prompt_test = {};
}

void test_parked_picture_replaced_by_note() {
    script = {"parked picture replaced by a text note", {}, {}};
    prompt_test = {};
    prompt_test.active = true;
    constexpr int cut = 1024, picture_at = 1080, picture_rows = 4;
    const std::vector<float> rows(picture_rows * N);
    std::vector<int> pictured(1110);
    std::iota(pictured.begin(), pictured.end(), 10);
    for (int i = 0; i < picture_rows; ++i) pictured[picture_at + i] = Engine::IMAGE_TOK + 50 + i;

    Model model("");
    Engine engine(model, 2048, 2);
    auto cache = std::make_shared<ConvCache>();
    cache->budget = 1 << 20;
    Session first(engine, 3, 3, {eos}, 128803, cache, 0), returned(engine, 3, 3, {eos}, 128803, cache, 1);
    ReadHints hints;
    hints.keep = cut;
    hints.images = {{picture_at, picture_rows, picture_rows, 1, rows.data()}};
    GenStats stats;
    const auto progress = [](int, int) {};
    prompt_test.prompt = pictured;
    first.read(pictured, stats, progress, hints);
    first.park();
    require(cache->parked.size() == 1, "the pictured conversation was not parked");
    const auto parked = cache->parked.front().kv;
    const SavedRings& saved = saved_rings.at(parked.get());
    require(parked->images.size() == 1 && saved.target[picture_at % RING] == pictured[picture_at],
            "the parked state did not keep the old picture rows");

    std::vector<int> with_note = pictured;
    with_note.erase(with_note.begin() + picture_at, with_note.begin() + picture_at + picture_rows);
    with_note.insert(with_note.begin() + picture_at, {20001, 20002, 20003});
    with_note.insert(with_note.end(), {128803, 21001, 21002});
    prompt_test.prompt = with_note;
    returned.read(with_note, stats, progress);
    require(stats.reused == cut && prompt_test.loaded == std::vector<int>{int(pictured.size()) - 1, cut},
            "the new prompt must restore the checkpoint before the picture");
    require(!engine.lane_has_images(1) && ring_holds(1, engine.history()) &&
            engine.history() == std::vector<int>(with_note.begin(), with_note.end() - 1),
            "the new lane must read the note and leave the parked picture behind");

    script.windows = {{{with_note.back()}, {12}}};
    std::vector<int> made;
    const auto finish = returned.generate(1, {}, [&](int token) { made.push_back(token); }, nullptr, stats);
    require(finish == Finish::length && made == std::vector<int>{12}, "the returned conversation could not answer");
    prompt_test = {};
}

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

    // And when there is no room for it all the same: it was put out for the other lane's, but it is the one that was asked for. It is back, and the oldest of the rest has gone
    {
        begin();
        const auto mine = prompt(3, {}, 3000), old = prompt(1, {}, 3000), other = prompt(2, {}, 2000);
        read(0, mine), lane[0]->park(), read(0, old), lane[0]->park(), read(1, other);
        cache->budget = lane[0]->cache_stats().bytes - (2999 - 1999 - 100) * sizeof(int);
        int asked = 0;
        engine.on_pool_short = [&](int l, int) { if (!asked++) lane[1]->park(), engine.use_lane(l); };
        prompt_test.room = 2500;
        bool within = true;
        const int from = read(2, prompt(3, {}, 3600), [&](int, int) { within = within && lane[0]->cache_stats().bytes <= cache->budget; });
        require(from == 0 && asked == 1, "it does not fit: read from the beginning");
        require(within, "and the cache is within its budget all the while");
        engine.on_pool_short = nullptr;
        const auto there = [&](const Tokens& p) { return std::any_of(cache->parked.begin(), cache->parked.end(), [&](const auto& c) { return c.kv->tokens == Tokens(p.begin(), p.end() - 1); }); };
        require(there(mine) && there(other) && !there(old), "the one that was asked for stays in the cache");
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

    // One stopped right at that message's end has not left it there yet. Whoever goes on with it does, with a state of its own at that place
    begin();
    const auto whole = prompt(6, {18500}, 19500, true);
    require(read(0, whole, [](int done, int) { if (done == 18500) throw Interrupt{}; }) == -1 && failed == "stopped" && cache->parked.empty(), "a prompt stopped right behind its system message");
    require(read(0, whole) == 18500 && cache->parked.size() == 1 && cache->parked[0].first && cache->parked[0].kv->tokens.size() == 18500, "the message is in the cache once it goes on");
    require(prompt_test.checkpoints == Tokens({8192, 18500}), "and the lane's own state, once");

    // A last message that is edited again and again, a few tokens behind a checkpoint: a read in bulk does not stop for it, the state it starts from serves. That one is there
    // already, each time, and copies of it would put the conversation's other checkpoints out
    begin();
    auto edited = prompt(7, {2000}, 3000);
    require(read(0, edited) == 0 && prompt_test.checkpoints == Tokens({2000}), "a checkpoint before the last message");
    edited = prompt(7, {2008}, 3000);
    for (int k = 0; k < 8; ++k) {
        edited[2010] = 11 + k;
        require(read(0, edited) == 2000 && prompt_test.checkpoints == Tokens({2000}), ("edit " + std::to_string(k) + " goes on from it and keeps no copy").c_str());
    }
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
    // 4 with the state kept behind the prompt, 5 a message that begins at the very token the lane stands before: the state of that place is kept first (StopRules::here). Each read at once, then in line: with nothing in between, and with windows of the others and another prompt in line that is through first, or later
    for (const int kind : {0, 1, 2, 3, 4, 5}) {
        auto last = kind == 5 ? prompt(1, {2000, 2999}, 3600) : kind ? prompt(1, {2000, 3000}, 3600) : prompt(1, {}, 1500);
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
        if (kind == 5) require(prompt_test.checkpoints == Tokens({2000, 2999}), "a checkpoint before the last message, where the read goes on from");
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

    // It gave way right behind its system message, and nobody has that message in the cache yet: whoever goes on puts it there first. That is a copy, and read()'s: the prompt does not go in line, this once.
    // The next one with the same message does, from there
    {
        begin();
        auto mine = prompt(4, {3000}, 3500), theirs = mine;
        mine[1] = theirs[1] = 128799;
        for (size_t i = 3001; i < theirs.size(); ++i) theirs[i] = 9;
        prompt_test.prompt = mine;
        GenStats st;
        bool gave_way = false;
        try {
            lane[0]->read(mine, st, [](int done, int) { if (done == 3000) throw 4; }, hints);
        } catch (int) {
            gave_way = true;
        }
        require(gave_way && engine.lane_pos(0) == 3000 && cache->parked.empty(), "a read that gave way right behind its system message");
        require(lane[0]->line_begin(mine, st, hints, 2048) == Session::ALONE && st.reused == 3000 && on_way.empty(), "a copy into the cache comes first, and that is read()'s");
        read(0, mine);
        require(cache->parked.size() == 1 && cache->parked[0].first && cache->parked[0].kv->tokens.size() == 3000, "the message is in the cache");
        prompt_test.prompt = theirs;
        const long id = lane[1]->line_begin(theirs, st, hints, 2048);
        require(id > 0 && st.reused == 3000 && on_way.count(id), "whoever begins with it goes in line");
        cards(id), lane[1]->line_end(st);
        require(engine.history() == Tokens(theirs.begin(), theirs.end() - 1) && cache->parked.size() == 1, "and the message stays there for the next");
    }

    // before_copy: called once before the copies of conversations that a read makes, and never where there are none: 0 a first prompt, 1 the next turn, 2 a turn that came back otherwise, 3 one that comes out of the cache, 4 another
    // conversation in the place of a long one, 5 one out of the cache in the place of another. `then`, what whoever was let in there has left: 0 another lane the current one, 1 this lane's own conversation in
    // the cache, 2 another order in the cache, 3 a cache that holds nothing any more. Nothing is decided by then, and nobody else runs from there on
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
                require(prompt_test.loaded.empty() && prompt_test.parked.empty(), "a copy before the call, or another call between two of them");
                ++asked, others(2);
                if (then == 1 && asked == 1) lane[size_t(l)]->park();
                if (then == 2) std::reverse(cache->parked.begin(), cache->parked.end());
                if (then == 3) cache->parked.clear();
                parked = prompt_test.parked.size() + prompt_test.loaded.size();
            };
            prompt_test.prompt = last, prompt_test.parked = prompt_test.loaded = {};
            GenStats st;
            const long id = lane[size_t(l)]->line_begin(last, st, hints, 2048);
            hints.before_copy = nullptr;
            require(asked == (kind >= 3 ? 1 : 0), "asked once before the copies of conversations, and only then");
            require(asked || prompt_test.parked.empty(), "a conversation went to the cache unannounced");
            require(!asked || then || prompt_test.parked.size() + prompt_test.loaded.size() > parked, "the copy comes behind it");
            if (id > 0) cards(id), lane[size_t(l)]->line_end(st);
            else require(l && then == 3, "what is left to read is one piece, but for a conversation that is gone"), st = read(l, last);
            require(engine.lane() == l && engine.history() == Tokens(last.begin(), last.end() - 1) && !engine.half_read(l) && ring_holds(l, engine.history()), "the lane holds the prompt, whatever was done before the copy");
        }

    // Room first: whether a conversation can come back is known before anything is copied or emptied for it, in line as in read(). in_line: the prompt is tried for the line
    const auto keep = [&](int l, const Tokens& p, int at) { hints.keep = at, read(l, p), hints.keep = -1; };
    for (const bool in_line : {false, true}) {
        int asked = 0;
        const auto go = [&](const Tokens& p) {
            prompt_test.prompt = p, prompt_test.parked = prompt_test.loaded = {}, asked = 0;
            GenStats st;
            if (!in_line) return lane[0]->read(p, st, [](int, int) {}, hints), st;
            hints.before_copy = [&] { ++asked, others(1); };
            const long id = lane[0]->line_begin(p, st, hints, 2048);
            hints.before_copy = nullptr;
            require(id > 0, "what is left to read is one piece");
            cards(id), lane[0]->line_end(st);
            return st;
        };

        // The one that goes along with the prompt for longest has no room. The lane goes back to its own checkpoint at 10,000, though a system message in the cache goes as far, and keeps the one before it. Nothing is
        // copied for that, and the cache has no room for a copy
        begin();
        auto own = prompt(4, {10000}, 11500), longer = prompt(4, {10000}, 30000);
        own[1] = longer[1] = 128799;
        for (size_t i = 10001; i < own.size(); ++i) own[i] = 5;
        keep(0, own, 9000);
        require(lane[0]->checkpoint_within(9500) == 9000 && lane[0]->checkpoint_within(11000) == 10000, "a lane with two checkpoints");
        cache->parked.clear();
        keep(2, longer, 10500), lane[2]->park();
        require(cache->parked.size() == 2 && cache->parked[0].first && cache->parked[0].ckpts.empty() && cache->parked[1].kv->tokens.size() == 29999, "a system message without them, and a long conversation");
        auto last = Tokens(longer.begin(), longer.begin() + 11000);
        for (size_t i = 10900; i < last.size(); ++i) last[i] = 9;
        size_t bytes = 0;
        for (const auto& l : lane) bytes = std::max(bytes, l->cache_stats().bytes);
        cache->budget = bytes + 4000 * sizeof(int), prompt_test.room = 14000;
        const long put_out = lane[0]->cache_stats().evictions;
        require(go(last).reused == 10000 && prompt_test.parked.empty() && asked <= 1, "from the lane's own checkpoint, and without a copy");
        require(lane[0]->checkpoint_within(9500) == 9000, "the checkpoint before it is still there");
        require(lane[0]->cache_stats().evictions == put_out && cache->parked.size() == 2, "and nobody had to go for it");

        // A prompt that goes on from all that its lane holds. One in the cache goes along with it for longer, and has no room. A copy of the lane's own would be for nothing, and the host has no memory for it
        begin();
        read(0, prompt(1, {2000}, 3000));
        keep(2, prompt(1, {2000}, 20000), 3200), lane[2]->park();
        last = prompt(1, {2000}, 3600);
        for (size_t i = 3300; i < last.size(); ++i) last[i] = 9;
        prompt_test.room = 14000, prompt_test.no_host = true;
        require(go(last).reused == 2999 && asked <= 1, "it goes on from the lane as it is");
        require(engine.history() == Tokens(last.begin(), last.end() - 1) && ring_holds(0, engine.history()), "and is read");
    }
    // A writer in that window needs a page, and gets it as in the server: a free one, else from the idle lanes. One prompt is in line on lane 2 (3 pages), lane 1 writes (9, all full), and the next prompt is let in on lane 0,
    // the only idle one. It can go on from what that lane holds (12), and further from a conversation in the cache that needs 40: just as many as there are, with the 28 free ones. The writer takes one of these, so the
    // other one has no room, and the lane is as it was. Had it held them all by then, it would have been emptied for that one page, and the cache has no room for its conversation. fails: that window throws, with
    // another lane the current one, and nobody keeps a page too many
    for (const bool fails : {false, true}) {
        begin();
        prompt_test.pool = 52;
        const auto cached = prompt(1, {5000}, 20000), first = prompt(6, {}, 1500);
        Tokens own(cached.begin(), cached.begin() + 6000), last(cached.begin(), cached.begin() + 7000);
        for (size_t i = 5200; i < own.size(); ++i) own[i] = 5;
        for (size_t i = 5700; i < last.size(); ++i) last[i] = 9;
        keep(0, own, 3000), keep(2, cached, 5500), lane[2]->park();
        read(1, prompt(5, {}, 9 * KVP_POS + 1));
        GenStats theirs, st;
        prompt_test.prompt = first;
        const long before = lane[2]->line_begin(first, theirs, hints, 2048);
        require(before > 0 && engine.lane_pages(0) == 12 && engine.lane_pages(1) == 9 && engine.lane_pages(2) == 3 && engine.free_pages() == 28, "28 pages free, 12 on the lane, 40 wanted");
        cache->budget = lane[0]->cache_stats().bytes + 2000 * sizeof(int);
        prompt_test.prompt = last, prompt_test.parked = prompt_test.loaded = {};
        hints.before_copy = [&] {
            if (fails) engine.use_lane(1), throw std::runtime_error("a decoding window beside a prompt read");
            if (!engine.free_pages()) lane[0]->park();
            others(1);
        };
        long id = 0;
        bool failed = false;
        try {
            id = lane[0]->line_begin(last, st, hints, 2048);
        } catch (const std::runtime_error&) {
            failed = true;
        }
        hints.before_copy = nullptr;
        require(failed == fails && lane[0]->checkpoint_within(4000) == 3000 && prompt_test.parked.empty(), "the lane that the prompt may have to go on from is whole, and nothing was copied");
        cards(before), lane[2]->line_end(theirs);
        if (fails) {
            require(engine.lane_pages(0) == 12 && engine.lane_pages(1) == 9 && engine.free_pages() == 28, "each lane has its own pages, and no more");
            continue;
        }
        require(id > 0 && st.reused == 5000 && engine.lane_pages(1) == 10, "the writer has its page, and the prompt goes on from its own lane");
        cards(id), lane[0]->line_end(st);
        require(engine.history() == Tokens(last.begin(), last.end() - 1) && ring_holds(0, engine.history()) && engine.lane_pages(0) == 14, "and is read");
    }

    // Another lane's conversation goes into the full cache in that window, and somebody has to leave it: not the one that the prompt is about to go on from, though it is the oldest
    {
        begin();
        read(0, prompt(1, {2000}, 3000)), lane[0]->park(), read(0, prompt(2, {}, 2500)), lane[0]->park(), read(2, prompt(3, {}, 2500));
        cache->budget = lane[0]->cache_stats().bytes;
        const auto last = prompt(1, {2000}, 3600);
        prompt_test.prompt = last;
        hints.before_copy = [&] { lane[2]->park(); };
        GenStats st;
        const long id = lane[1]->line_begin(last, st, hints, 2048);
        hints.before_copy = nullptr;
        require(id > 0 && st.reused == 2999, "the one it goes on from is still there");
        cards(id), lane[1]->line_end(st);
    }

    // What line_begin() has got ready read() goes on from: nothing is done twice, and its time counts from there. But only for the same prompt, on a lane that nothing has become of. lone: too long for the line, else too
    // short. then: 0 at once, 1 the lane's conversation goes to the cache in between, 2 another prompt is read, 3 the same one with no checkpoints wanted, 4 at once, and it gives way
    for (const bool lone : {false, true})
        for (const int then : {0, 1, 2, 3, 4}) {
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
            bool gave_way = false;
            try {
                lane[1]->read(now, got, [&](int, int) { if (then == 4) throw 4; }, hints);
            } catch (int) {
                gave_way = true;
            }
            hints.cache = true, hints.under_way = nullptr;
            require(gave_way == (then == 4) && (then != 4 || got.prompt_ms >= 5), "what it took to get it ready is part of its time when it gives way, too");
            if (gave_way) continue;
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
        bool wanted = true;
        hints.unwanted = [&] { return !wanted; };
        const long id = lane[0]->line_begin(last, st, hints, 2048);
        require(!on_way.at(id).unwanted() && !(wanted = false) && on_way.at(id).unwanted(), "whoever is about to begin it can ask whether anybody still wants it");
        hints.unless_stopped = nullptr, hints.unwanted = nullptr;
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

void picture_drafts() {
    unsetenv("FNX_DS41_VISION_DRAFTS");
    const std::vector<float> rows(4 * N);
    const Engine::Image picture{0, 4, 4, 1, rows.data()};
    const std::vector<int> picture_ids{Engine::IMAGE_TOK, Engine::IMAGE_TOK + 1,
                                       Engine::IMAGE_TOK + 2, Engine::IMAGE_TOK + 3};
    {
        script = {"mixed text and picture lanes", {}, {}};
        block_lanes.clear();
        set_batch_clip(false);
        Model model("");
        Engine engine(model, 64, 2);
        engine.set_images({picture});
        engine.prefill(picture_ids, 80);
        BatchDecoder dec(engine, 5, 5, {eos}, BatchDrafts::block);
        BatchLane image, text;
        auto ctx = picture_ids;
        ctx.insert(ctx.end(), {80, 81, 82, 83, 84, 85, 86, 87, 80, 81});
        image.start(0, {}, {}, ctx);
        text.start(1, {}, {}, {100});
        dec.window({&image, &text}, {8, 8}, [](int, int) {});
        require(block_lanes == std::vector<std::vector<int>>{{1}}, "picture lane entered the batch draft block");
        require(image.drafts.empty() && !image.block, "picture lane offered matching lookup drafts");
        require(!text.drafts.empty() && text.block, "text lane lost its drafts beside a picture");
    }
    {
        script = {"solo picture lane with matching lookup suffix", {initial, {{12}, {30}}}, {}};
        block_lanes.clear();
        Model model("");
        Engine engine(model, 64);
        Session session(engine, 3, 3, {eos});
        auto input = picture_ids;
        input.insert(input.end(), prompt.begin(), prompt.end());
        ReadHints hints;
        hints.images = {picture};
        GenStats stats;
        session.read(input, stats, {}, hints);
        require(engine.lane_has_images(0), "the fake engine lost the image on read");
        std::vector<int> made;
        const auto result = session.generate(2, {}, [&](int token) { made.push_back(token); }, nullptr, stats);
        require(result == Finish::length && made == std::vector<int>{12, 30} &&
                stats.drafts_offered == 0 && !stats.lookup_rounds && block_lanes.empty(),
                "solo picture lane used speculation");
    }
}

void restored_picture_drafts() {
    const int image = Engine::IMAGE_TOK;
    const std::vector<float> pixels(2 * N);
    // A picture, assistant text, a tool result with its own picture, then the text anchor.
    const std::vector<int> input{7, 8, image, image + 1, 128804, 31, 32, 33, 21, 22, image + 40, image + 41, 12};
    ReadHints hints;
    hints.images = {{2, 2, 2, 1, pixels.data()}, {10, 2, 2, 1, pixels.data()}};
    const auto progress = [](int, int) {};
    setenv("FNX_DS41_DRAFT_FIRST", "1", 1);
    std::vector<int> control;
    for (const int barrier : {0, ds41::IMAGE_ID, image + 80}) {
        const bool enabled = barrier != 0;
        if (enabled) setenv("FNX_DS41_VISION_DRAFTS", "1", 1);
        else unsetenv("FNX_DS41_VISION_DRAFTS");
        script = {"picture drafts after restore", {}, {}};
        script.windows = enabled ? std::vector<Window>{{{12, 13}, {13, 14}, 2}}
                                 : std::vector<Window>{{{12}, {13}}, {{13}, {14}}};
        script.block = BlockDraft{{13, 1.f, {}}, {barrier, 1.f, {}}, {14, 1.f, {}}};
        script.block_lane = 1;
        prompt_test = {};
        prompt_test.active = prompt_test.draft_seeds = true;
        prompt_test.prompt = input;
        Model model("");
        Engine engine(model, 64, 2);
        auto cache = std::make_shared<ConvCache>();
        Session before(engine, 4, 4, {eos}, 128803, cache, 0), after(engine, 4, 4, {eos}, 128803, cache, 1);
        GenStats st;
        before.read(input, st, progress, hints);
        require(ring_holds(0, engine.history(), true) == enabled, "picture seed scope did not follow the switch");
        const auto saved = before.unload();
        require(saved->images.size() == 2 && !saved->images[1].rows, "parked state did not retain picture positions");
        after.reload(*saved);
        require(engine.lane_has_images(1) && ring_holds(1, engine.history(), true) == enabled,
                "restored lane lost its pictures or draft ring");
        after.read(input, st, progress, hints);
        require(size_t(st.reused) == input.size() - 1, "restored picture prefix was re-read");
        std::vector<int> output;
        require(after.generate(2, {}, [&](int t) { output.push_back(t); }, nullptr, st) == Finish::length,
                "the picture reply stopped early");
        if (!enabled) control = output;
        require(output == control && output == std::vector<int>({13, 14}) &&
                script.block_calls == int(enabled) && st.drafts_offered == int(enabled) && st.drafts_accepted == int(enabled),
                "picture draft changed greedy output, crossed an image ID, or never reached verification");
    }
    prompt_test = {};
    unsetenv("FNX_DS41_DRAFT_FIRST");
    unsetenv("FNX_DS41_VISION_DRAFTS");
}

void batch_picture_drafts() {
    constexpr int image = Engine::IMAGE_TOK;
    const std::vector<float> pixels(2 * N);
    setenv("FNX_DS41_VISION_DRAFTS", "1", 1);
    for (int example = 0; example < 3; ++example) {
        script = {"mixed drafts after pictures", {}, {}};
        block_lanes.clear();
        const auto mode = example == 2 ? BatchDrafts::block : BatchDrafts::lookup;
        script.picture_block = BlockDraft{{83, 1.f, {}}, {image + 44, 1.f, {}}, {84, 1.f, {}}};
        Model model("");
        Engine engine(model, 64, 2);
        engine.set_images({{6, 2, 2, 1, pixels.data()}});
        std::vector<int> ctx{80, 81, 82, 93, 94, 95, image, image + 1};
        if (example == 1) ctx.insert(ctx.end(), {80, 81, 82, 93, 94, 95});
        ctx.insert(ctx.end(), {80, 81});
        engine.prefill(std::vector<int>(ctx.begin(), ctx.end() - 1));
        BatchLane pictured, text;
        pictured.start(0, {}, {}, ctx);
        text.start(1, {}, {}, {100});
        BatchDecoder dec(engine, 5, 5, {eos}, mode);
        std::vector<std::vector<int>> output(2);
        const auto emit = [&](int lane, int token) { output[lane].push_back(token); };
        dec.window({&pictured, &text}, {8, 8}, emit);
        require(output[0] == std::vector<int>{82} && output[1] == std::vector<int>{101},
                "wrong first token while forming mixed proposals");
        if (example == 0) {
            require(pictured.drafts.empty(), "lookup matched text across the picture");
        } else if (example == 1) {
            require(pictured.drafts == std::vector<int>({93, 94, 95}), "lookup missed repeated text after the picture");
            output[0].clear();
            dec.window({&pictured, &text}, {7, 7}, emit);
            require(output[0] == std::vector<int>{83} && pictured.accepted == 0,
                    "the target emitted a mismatching pictured-lane draft");
        } else {
            require(block_lanes == std::vector<std::vector<int>>{{0, 1}} &&
                    pictured.drafts == std::vector<int>{83} && pictured.block && !text.drafts.empty() && text.block,
                    "the mixed block missed a lane or proposed a picture cell");
        }
    }
    unsetenv("FNX_DS41_VISION_DRAFTS");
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

// FNX_DS41_WIN_GLUE: the same words, the same draws and the same order on both stages' streams, with two waits of the host fewer
struct Glued {
    std::vector<std::vector<int>> said;
    std::vector<uint64_t> next;          // each lane's next random number: the draws it took
    std::vector<std::string> stage[2];
    int windows = 0, drawn = 0, drafts = 0, top_waits = 0, behind_draft = 0, behind_result = 0, no_draft = 0, at_finish = 0;
};
Glued run_glued(bool on, unsigned seed, int count, Engine::Ticket fails = 0) {
    script = {"FNX_DS41_WIN_GLUE", {}, {}};
    require(setenv("FNX_DS41_WIN_GLUE", on ? "1" : "0", 1) == 0, "setenv");
    pending.clear(), next_ticket = 0;
    streams.sched = std::make_unique<PipeSched>(2, 3);
    streams.of.clear(), streams.told.clear(), streams.made.clear(), streams.rows.clear();
    for (auto& s : streams.stage) s.clear();
    streams.drafts = streams.top_waits = streams.behind_draft = streams.behind_result = streams.no_draft = streams.at_finish = 0;
    streams.fails = fails, streams.active = true;
    struct Off { ~Off() { streams.active = false; } } const off;
    Model model("");
    Engine engine(model, 4096, count);
    BatchDecoder dec(engine, 5, 0, {eos}, BatchDrafts::block);
    std::mt19937 make(seed);   // (the cases, alike with it on and off)
    std::vector<BatchLane> lanes((size_t) count);
    std::vector<int> left((size_t) count);
    Glued g;
    g.said.resize((size_t) count);
    for (int i = 0; i < count; ++i) {
        Sampling s;
        if (make() % 4) s.temperature = 0.5f + float(make() % 8) / 10.f;
        if (make() % 3 == 0) s.pen_repeat = 1.1f;
        if (make() % 3 == 0) s.pen_freq = 0.3f;
        if (make() % 3 == 0) s.pen_present = 0.2f, s.pen_last_n = 5;
        left[(size_t) i] = 1 + int(make() % 60);
        const int at = make() % 4 ? 1000 * (i + 1) : 170;   // (some come to the word that ends a reply)
        engine.use_lane(i);
        engine.prefill({at - 2, at - 1}, at);
        lanes[(size_t) i].start(i, s, std::mt19937_64(seed + unsigned(i)), {at - 2, at - 1, at});
    }
    std::vector<int> on_way;
    for (int i = 0; i < count; ++i) on_way.push_back(i);
    sfnx::ServeSched<BatchDecoder::Pending> pipe;
    const auto launch = [&](const std::vector<int>& rows) {
        std::vector<BatchLane*> ls;
        std::vector<int> room;
        bool draws = false;
        for (int i : rows) ls.push_back(&lanes[(size_t) i]), room.push_back(left[(size_t) i]), draws = draws || lanes[(size_t) i].s.temperature > 0.f;
        BatchDecoder::fit(ls);
        ++g.windows, g.drawn += draws;
        return dec.launch(ls, room);
    };
    bool ended = false;
    const auto settle = [&](BatchDecoder::Pending& p, const std::vector<int>& rows) {
        std::vector<int> room;
        for (int i : rows) room.push_back(left[(size_t) i]);
        const auto got = dec.settle(p, room, [&](int r, int token) { g.said[(size_t) rows[(size_t) r]].push_back(token); });
        for (size_t r = 0; r < rows.size(); ++r) {
            left[(size_t) rows[r]] -= got[r].n;
            if (got[r].eos || left[(size_t) rows[r]] <= 0) on_way.erase(std::find(on_way.begin(), on_way.end(), rows[r])), ended = true;
        }
    };
    while (!on_way.empty() || !pipe.empty()) {
        if (pipe.empty()) pipe.start(on_way, launch);
        if (make() % 9 == 0) pipe.drain(settle);   // (somebody joins, or a prompt wants the cards to itself)
        else pipe.step(settle, [&](const std::vector<int>&) { return !ended; }, launch);
        if (ended) pipe.drain(settle), ended = false;
    }
    require(pending.empty() && streams.told.empty() && !streams.sched->in_flight(), "a window or its best words are left over");
    for (auto& l : lanes) g.next.push_back(l.rng());
    for (int s : {0, 1}) g.stage[s] = streams.stage[s];
    g.drafts = streams.drafts, g.top_waits = streams.top_waits, g.behind_draft = streams.behind_draft, g.behind_result = streams.behind_result, g.no_draft = streams.no_draft, g.at_finish = streams.at_finish;
    return g;
}
// The planner asks the clock how many drafts a window takes, with the switch off as well: a dearer draft, more of them. So the words at one seed hang on it, and how often each comes does not: the number is chosen before the
// window's draws, and each draft stands or falls by the model's own probability
void planned_by_the_clock() {
    setenv("FNX_DS41_WIN_GLUE", "0", 1);
    unsetenv("FNX_BATCH_FIXED");
    streams.active = true, streams.acceptance = 0.72f;   // (above the cut of 0.7, and doubtful enough for a price to decide)
    constexpr int RUNS = 24000, WORDS = 9;   // (the first few lie within any plan's rows)
    std::map<std::vector<int>, std::array<int, 2>> count;
    int rows[3] = {}, others = 0;
    std::vector<std::vector<int>> first;
    for (int arm : {0, 1, 2}) {   // (the last with draws of its own, to compare how often the words come)
        Model model("");
        for (int run = 0; run < RUNS; ++run) {
            pending.clear(), next_ticket = 0;
            streams.sched = std::make_unique<PipeSched>(2, 3);
            streams.of.clear(), streams.told.clear(), streams.made.clear(), streams.rows.clear();
            for (auto& s : streams.stage) s.clear();
            Engine engine(model, 4096, 1);
            BatchDecoder dec(engine, 5, 0, {eos}, BatchDrafts::block);
            Sampling s;
            s.temperature = 3.f;
            BatchLane lane;
            engine.prefill({998, 999}, 1000);
            std::vector<int> said;
            streams.draft_ms = arm ? 400 : 0;   // (as if one run's drafts had been seen late)
            dec.join(lane, 0, s, std::mt19937_64(unsigned(run + (arm == 2 ? 5000000 : 0))), {998, 999, 1000}, 30);
            while (said.size() < WORDS) {
                auto p = dec.launch({&lane}, {30});
                rows[arm] += int(p.rows.size());
                (void) dec.settle(p, {30}, [&](int, int t) { said.push_back(t); });
            }
            said.resize(WORDS);
            if (arm != 1) ++count[{said[5] - said[4], said[6] - said[5], said[7] - said[6]}][size_t(arm / 2)];   // (each word lies one to eight behind the one before)
            if (!arm) first.push_back(said);
            if (arm == 1) others += said != first[size_t(run)];
        }
    }
    streams.active = false, streams.acceptance = 1.f, streams.draft_ms = 0;
    double chi = 0;
    int free = -1;
    for (const auto& [words, n] : count)
        if (const int all = n[0] + n[1]; all >= 20) chi += double(n[0] - n[1]) * (n[0] - n[1]) / all, ++free;
    std::printf("a draft's price in the plan: %d and %d rows, %d of %d replies differ at the same seed; three words' frequencies: chi-square %.1f at %d degrees of freedom\n", rows[0], rows[1], others, RUNS, chi, free);
    require(rows[1] > rows[0] * 5 / 4 && others > RUNS / 50, "the plan does not hang on the clock, and what the documents say of it is wrong");
    require(free > 50 && chi < free + 5 * std::sqrt(2.0 * free), "the plan moves the words' frequencies");
    require(setenv("FNX_BATCH_FIXED", "5", 1) == 0, "setenv");
    pending.clear();
    prompt_test = {};
}
void window_glue() {
    script = {"FNX_DS41_WIN_GLUE", {}, {}};
    const char* needs[] = {"FNX_DS41_DRAFT_CARDS", "FNX_DS41_NEXT_FIRST"};
    const auto refused = [&](const char* value, bool block) {
        setenv("FNX_DS41_WIN_GLUE", value, 1);
        try { return ds41::win_glue_option(block) && false; } catch (const std::runtime_error&) { return true; }
    };
    unsetenv("FNX_DS41_WIN_GLUE");
    require(!ds41::win_glue_option(true) && !ds41::win_glue_option(false), "off by default");
    require(refused("1", true) && refused("2", true) && refused("-1", true) && refused("yes", true), "taken without what it stands on, or as another number");
    for (const char* n : needs) setenv(n, "1", 1);
    require(refused("1", false) && ds41::win_glue_option(true), "refused with all it needs, or taken without a block source");
    int windows = 0, saved_top = 0, saved_next = 0;
    for (unsigned seed = 1; seed <= 400; ++seed) {
        const int count = 1 + int(seed % 6);
        const Glued a = run_glued(false, seed, count), b = run_glued(true, seed, count);
        require(a.said == b.said, "other words with the switch on");
        require(a.next == b.next, "other draws with the switch on");
        for (int s : {0, 1}) require(a.stage[s] == b.stage[s] && !a.stage[s].empty(), "another order on a stage's stream");
        require(a.windows == b.windows && a.top_waits == a.drawn && a.behind_draft == 0, "off is not what it was");
        require(b.top_waits == 0, "the host still sends for a window's best words");
        require(b.behind_draft == a.behind_result && b.behind_result == 0 && b.no_draft == a.no_draft && b.at_finish == a.at_finish, "the next window still waits for the draft's result, or another one than before is queued there");
        windows += a.windows, saved_top += a.top_waits, saved_next += b.behind_draft;
    }
    require(windows > 4000 && saved_top > 2000 && saved_next > 1000, "the cases hardly touch what they are for");
    std::printf("window glue: %d windows, the same words, draws and streams; %d waits for the best words and %d for a draft before the next window are gone\n", windows, saved_top, saved_next);
    for (const bool on : {false, true}) {   // a card's error ends it before a word is given, whatever has been queued
        bool threw = false;
        try { run_glued(on, 6, 6, 5); } catch (const std::runtime_error& e) { threw = std::string(e.what()) == "a card's error"; }
        require(threw, "a window's error is lost");
    }
    pending.clear();
    prompt_test = {};
    unsetenv("FNX_DS41_WIN_GLUE");
    for (const char* n : needs) unsetenv(n);

    // the question has to be the same
    Engine::Penalties none, some;
    some.rows.resize(2), some.rows[1].counts = {{7, 1}};
    const auto other = [](int n, const Engine::Penalties& p, int m, const Engine::Penalties& q) { try { ds41::same_question(1, n, p, m, q); } catch (const std::logic_error&) { return true; } return false; };
    Engine::Penalties freq = some, count = some;
    freq.rows[0].freq = 0.1f, count.rows[1].counts[0].second = 2;
    require(!other(2, some, 2, some) && !other(3, none, 3, none) && other(2, none, 3, none) && other(2, none, 2, some) && other(2, some, 2, freq) && other(2, some, 2, count), "another question was answered");

    // Four cards, and a bulk read that waits for the stage while a draft is on it. Every card has all of a thing before all of the next, in one order; the window comes right behind its draft, and the read's piece behind both
    using Clock = ds41::SubmitWatch::Clock;
    const auto submit = [](std::unique_lock<Gate>& held, ds41::SubmitWatch& w, Clock::time_point until, const std::function<void(bool)>& f) { ds41::SubmitWatch::Armed armed(w, until); ds41::submit_behind(held, armed, f); };
    const auto in_time = [](std::future<void> all, const char* what) {
        if (all.wait_for(std::chrono::seconds(60)) != std::future_status::ready) std::fprintf(stderr, "ds41_session_test: %s\n", what), std::_Exit(2);
        all.get();
    };
    Gate gate;
    std::vector<int> card[4];
    std::atomic<bool> over{false};
    std::atomic<int> late{0};
    ds41::SubmitWatch watch([&](const std::string&) { ++late; }, std::chrono::milliseconds(5));
    const auto put = [&](int what) { for (auto& c : card) { c.push_back(what); if (what % 7 == 0) std::this_thread::yield(); } };
    in_time(std::async(std::launch::async, [&] {
        std::thread bulk([&] { while (!over) { { std::lock_guard<Gate> held(gate); put(-1); } std::this_thread::yield(); } });
        for (int n = 1; n <= 3000; ++n) {
            std::unique_lock<Gate> held(gate);
            put(2 * n);
            submit(held, watch, Clock::now() + std::chrono::seconds(30), [&](bool mine) { require(mine && gate.mine(), "the stage is not handed over"); put(2 * n + 1); });
            require(!held.owns_lock() && !gate.mine(), "the stage is kept once both are queued");
        }
        over = true;
        bulk.join();
    }), "a draft and the window behind it wait for each other");
    for (const auto& c : card) require(c == card[0], "the cards of a stage have another order");
    std::vector<int> seen;
    for (size_t i = 0; i < card[0].size(); ++i)
        if (const int x = card[0][i]; x > 0) {
            seen.push_back(x);
            require(x % 2 || (i + 1 < card[0].size() && card[0][i + 1] == x + 1), "something came between a draft and its window");
        }
    for (size_t i = 0; i < seen.size(); ++i) require(seen[i] == int(i) + 2, "a window before its draft");
    require(seen.size() == 6000 && !late, "something is missing, or a launch in time was taken for a late one");

    // A launch that stands still for good (an expert that never comes), and a read that waits for the stage behind it: told once, within the draft's own limit, though nobody ever comes back from that launch
    {
        std::mutex m;
        std::condition_variable arrived;
        bool expert = false;
        std::atomic<bool> read{false};
        Clock::time_point told;
        std::string why;
        ds41::SubmitWatch ends([&](const std::string& w) { std::lock_guard<std::mutex> l(m); told = Clock::now(), why = w, expert = true; arrived.notify_all(); }, std::chrono::milliseconds(5));   // (the engine's ends the process here)
        const auto from = Clock::now();
        in_time(std::async(std::launch::async, [&] {
            std::unique_lock<Gate> held(gate);
            std::thread pending([&] { std::lock_guard<Gate> l(gate); read = true; });
            submit(held, ends, from + std::chrono::milliseconds(200), [&](bool) { std::unique_lock<std::mutex> l(m); arrived.wait(l, [&] { return expert; }); require(!read, "a read got in between"); });
            pending.join();
        }), "a launch that stands still is not found out");
        const double ms = std::chrono::duration<double, std::milli>(told - from).count();
        require(ms >= 200 && ms < 5000 && why.find("stands still") != std::string::npos && read, "a launch that stands still is told at another time than the draft's limit");
        // over in time: nobody is told afterwards
        std::unique_lock<Gate> held(gate);
        told = {};
        submit(held, ends, Clock::now() + std::chrono::milliseconds(60), [](bool) {});
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        require(told == Clock::time_point{}, "a launch that came back in time is told of");
        // back past the limit, before the watch looks: found out all the same, and the stage is not let go as if all were well
        ds41::SubmitWatch slow([](const std::string&) {}, std::chrono::minutes(5));
        held.lock();
        std::string late_said;
        try { submit(held, slow, Clock::now() + std::chrono::milliseconds(20), [](bool) { std::this_thread::sleep_for(std::chrono::milliseconds(40)); }); } catch (const std::runtime_error& e) { late_said = e.what(); }
        require(late_said.find("in time") != std::string::npos && held.owns_lock(), "a launch that came back too late passes");
    }
    // A launch that fails with two of four cards done: said as what it is, and the stage is free for whoever takes the engine down
    {
        std::unique_lock<Gate> held(gate);
        std::string said;
        try { submit(held, watch, Clock::now() + std::chrono::seconds(30), [&](bool) { for (int c = 0; c < 4; ++c) if (c == 2) throw std::runtime_error("graph launch: refused"); }); }
        catch (const std::runtime_error& e) { said = e.what(); }
        require(said == "the next window could not be queued behind the draft: graph launch: refused", "a launch that failed is told otherwise");
    }
    // ... and through the decoder: nothing of the reply comes after it
    for (const char* n : needs) setenv(n, "1", 1);
    streams.given = false;
    std::string said;
    try { run_glued(true, 6, 6); } catch (const std::runtime_error& e) { said = e.what(); }
    streams.given = true;
    require(said.find("graph launch: refused by card 6") != std::string::npos, "a failed launch behind a draft is lost");
    pending.clear();
    prompt_test = {};

    // The end of a draft that the host saw late, by the cards' clock and that of the draft before
    {
        ds41::EndClock c;
        const auto at = Clock::now();
        const auto ms = [&](double x) { return at + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(x)); };
        const auto near = [](double a, double b) { return std::abs(a - b) < 1e-3; };
        require(!c.fits(at), "a first draft has nothing to be measured from");
        c.seen(at);
        // one after another that the host sees late, each measured from the one it saw: the sight does not get younger by that, and a second after it there has to be another
        int late_ones = 0;
        for (double end = 16; c.fits(ms(end - 3)); end += 16, ++late_ones) require(near(c.late(ms(end - 2), ms(end + 4.5), end), 4.5), "a draft's end is another one");
        require(late_ones == 62 && !c.fits(ms(1000)) && c.fits(ms(999)), "the clock goes on for longer than a second without a sight");
        c.seen(ms(2000));
        require(c.fits(ms(2100)), "a new sight does not count");
        // never more than the launches took, nor less than nothing, whatever the cards' clock says
        require(near(c.late(ms(2010), ms(2013), 1.0), 3.0) && c.late(ms(2010), ms(2013), 50.0) == 0 && c.late(ms(2013), ms(2010), 1.0) == 0, "more is taken off than the launches took");
    }
    planned_by_the_clock();
    for (const char* n : needs) unsetenv(n);
    unsetenv("FNX_DS41_WIN_GLUE");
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
        test_picture_text_spans();
        test_read_resumes_across_picture();
        test_bulk_picture_checkpoints();
        test_parked_picture_replaced_by_note();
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
        picture_drafts();
        restored_picture_drafts();
        batch_picture_drafts();
        lane_report_controls();
        window_glue();
        verify_timing_report();
        batch_verify_profile();
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_session_test fixture: %s\n", e.what());
        return 2;
    }
}
