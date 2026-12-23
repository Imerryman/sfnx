// A made-up model behind the real Session and BatchDecoder, with no cards: a vocabulary of a few tokens, the next token's chances set by the last two, and a drafter that knows them
// only roughly. Every probability is known, so what the decoder does with them can be held against the truth. Drafts are drawn as the cards draw them (src/ds41_draw.hpp). Included by one program, which is linked with src/session.cpp and
// src/batch.cpp; it stands in for engine*.cu.
#pragma once

#if !FNX_DS41
#error "build this with FNX_MODEL=ds41"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <vector>

#include "../src/batch.hpp"
#include "../src/ds41_draw.hpp"

namespace toy {
inline int V = 24;
constexpr int PLACES = 5;
using Logits = std::vector<float>;

inline double noise(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {   // a fixed number in [-1, 1) for four
    uint64_t x = a * 0x9E3779B97F4A7C15ull ^ (b + 0x632BE59BD9B4E019ull) * 0xD1B54A32D192ED03ull ^ (c + 77) * 0xABC98388FB8FAC03ull ^ (d + 5) * 0x8CB92BA72F3D8DD7ull;
    x = (x ^ (x >> 31)) * 0xBF58476D1CE4E5B9ull, x ^= x >> 29, x *= 0x94D049BB133111EBull, x ^= x >> 32;
    return (double) (x >> 11) / (double) (1ull << 52) - 1.0;
}
// after the tokens a, b: how sure the model is differs from place to place, as in a text
inline Logits target(int a, int b) {
    const double sure = 2.2 + 2.0 * noise(1, a, b, 0);
    Logits z((size_t) V);
    for (int v = 0; v < V; ++v) z[(size_t) v] = (float) (sure * noise(2, a, b, v) * 1.6);
    return z;
}
// the drafter's for its place j (from 0) behind a, b: the model's own, blurred, the more so the deeper
inline double blur = 0.9;
inline Logits drafter(int j, int a, int b) {
    Logits z = target(a, b);
    for (int v = 0; v < V; ++v) z[(size_t) v] = (float) (z[(size_t) v] * (1 - 0.05 * j) + blur * (1 + 0.3 * j) * noise(3 + j, a, b, v));
    return z;
}
inline std::vector<double> chances(const Logits& z, double temperature = 1) {
    std::vector<double> p;
    double top = -1e30, sum = 0;
    for (float x : z) top = std::max(top, (double) x);
    for (float x : z) p.push_back(std::exp((x - top) / temperature)), sum += p.back();
    for (double& x : p) x /= sum;
    return p;
}
inline double overlap(const std::vector<double>& p, const std::vector<double>& q) {
    double s = 0;
    for (size_t i = 0; i < p.size(); ++i) s += std::min(p[i], q[i]);
    return s;
}
inline std::vector<std::pair<float, int>> ranked(const Logits& z) {
    std::vector<std::pair<float, int>> r;
    for (int v = 0; v < (int) z.size(); ++v) r.emplace_back(z[(size_t) v], v);
    std::sort(r.begin(), r.end(), [](const auto& x, const auto& y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
    return r;
}

struct Window {
    std::vector<int> lanes, counts, rows;
    std::vector<Logits> logits;   // a row's, what comes after it
    bool finished = false;
};
struct Counters {   // what the decoder asked of the cards
    std::vector<std::vector<int>> windows;   // each window's rows
    int drafts = 0;                          // draft passes
};
inline std::map<fnx::Engine::Ticket, Window> flying;
inline fnx::Engine::Ticket last_ticket = 0;
inline std::vector<Logits> outputs;   // the rows of the window finished last
inline Counters asked;
inline size_t candidates = 1 << 20;   // of a row, how many the sampler gets to see (the cards': 64)
inline bool best64 = true;            // whether a draft comes with its candidates (FNX_DS41_DRAFT_FAST=0)
inline std::vector<std::vector<int>> texts;   // each lane's tokens, committed
struct Drawn {                                // what a lane's drafts were drawn from: the last pass's rows, gone with the next one unless kept
    std::vector<Logits> rows;
    std::vector<double> log_mass;
    float heat = 0;
    int kept = 0;
};
inline std::map<int, Drawn> drawn;            // [lane]
inline std::map<int, std::vector<int>> first_choice;   // [lane]: the tokens of its last block, best or drawn

inline void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
inline std::pair<int, int> tail2(const std::vector<int>& t) {
    require(!t.empty(), "stand-in: a lane without text");
    return {t.size() > 1 ? t[t.size() - 2] : 0, t.back()};
}
inline std::vector<Logits> rows_of(const std::vector<int>& text, const std::vector<int>& rows) {
    std::vector<int> t(text.end() - (long) std::min<size_t>(2, text.size()), text.end());   // (all that a row hangs on; the texts of the long tests have millions of tokens)
    std::vector<Logits> out;
    for (int r : rows) t.push_back(r), out.push_back(target(tail2(t).first, tail2(t).second));
    return out;
}
inline int best(const Logits& z) { return ranked(z)[0].second; }
// the drafter's block behind a lane's text and its next token: best tokens, each with the chance that one drawn in its place would stand, or drawn ones (`how`)
inline fnx::BlockDraft block(const std::vector<int>& text, int anchor, const fnx::BlockDraw& how = {}, Drawn* from = nullptr) {
    int a = text.back(), b = anchor;
    fnx::BlockDraft out;
    for (int j = 0; j < PLACES; ++j) {
        const Logits z = drafter(j, a, b);
        fnx::BlockPosition p;
        p.token = best(z);
        if (how.temperature > 0) {
            const float heat = 1 / how.temperature;
            const uint32_t key[2] = {(uint32_t) how.key, (uint32_t) (how.key >> 32)};
            float top = -HUGE_VALF;
            std::vector<fnx::ds41::Mass> pieces(3);   // (a row in pieces, as the cards' blocks have it)
            for (int v = 0; v < V; ++v) {
                const float r = fnx::ds41::race(z[(size_t) v], heat, fnx::ds41::draw_numbers(key, j, (uint32_t) v >> 2).x[v & 3]);
                if (r > top) top = r, p.token = v;
                pieces[(size_t) v % 3].top = std::max(pieces[(size_t) v % 3].top, heat * z[(size_t) v]);
            }
            for (int v = 0; v < V; ++v) pieces[(size_t) v % 3].sum += std::exp(heat * z[(size_t) v] - pieces[(size_t) v % 3].top);
            from->heat = heat, from->rows.push_back(z), from->log_mass.push_back(fnx::ds41::log_mass(pieces.data(), 3));
        }
        p.acceptance = (float) overlap(chances(target(a, b)), chances(z));
        if (best64) p.candidates = ranked(z);
        a = b, b = p.token;
        out.push_back(std::move(p));
    }
    return out;
}
}  // namespace toy

namespace fnx {
Gguf::Gguf(const std::string&) {}
Gguf::~Gguf() = default;
PleRows::~PleRows() = default;
Model::Model(const std::string& path, Load, Store*, const std::string*) : g(path) {}
Engine::Engine(Model& model, int context, int lanes) : m_(model), max_ctx_(context) {
    lanes_.resize((size_t) lanes);
    for (auto& lane : lanes_)
        for (int p = 0; p * KVP_POS < context; ++p) lane.pages.push_back(p);
    toy::texts.assign((size_t) lanes, {});
    toy::flying.clear(), toy::outputs.clear(), toy::asked = {}, toy::drawn.clear(), toy::first_choice.clear();
}
Engine::~Engine() = default;
void Engine::use_lane(int lane) {
    lanes_[(size_t) cur_].pos = pos_, lanes_[(size_t) cur_].history = std::move(history_);
    pos_ = lanes_[(size_t) lane].pos, history_ = std::move(lanes_[(size_t) lane].history), cur_ = lane;
}
void Engine::set_images(const std::vector<Image>&) {}
void Engine::reset() { history_.clear(), pos_ = 0, toy::texts[(size_t) cur_].clear(); }
bool Engine::can_pair_prompt() const { return false; }
bool Engine::reads_in_bulk() const { return false; }
int Engine::prompt_segment(size_t) const { return 0; }
int Engine::in_flight() const { return (int) toy::flying.size(); }
void Engine::start_next() {}
void Engine::prefill(const std::vector<int>& tokens, int) {
    history_.insert(history_.end(), tokens.begin(), tokens.end()), pos_ += (int) tokens.size();
    auto& t = toy::texts[(size_t) cur_];
    t.insert(t.end(), tokens.begin(), tokens.end());
}
std::vector<int> Engine::verify(const std::vector<int>& rows) {
    toy::require(pending_.empty() && !rows.empty(), "stand-in: a window over an uncommitted one");
    pending_ = rows, toy::outputs = toy::rows_of(toy::texts[(size_t) cur_], rows), toy::asked.windows.push_back(rows);
    std::vector<int> o;
    for (const auto& z : toy::outputs) o.push_back(toy::best(z));
    return o;
}
void Engine::commit(int n) {
    toy::require(n > 0 && n <= (int) pending_.size(), "stand-in: a commit of more than the window");
    auto& t = toy::texts[(size_t) cur_];
    t.insert(t.end(), pending_.begin(), pending_.begin() + n), history_.insert(history_.end(), pending_.begin(), pending_.begin() + n);
    pos_ += n, pending_.clear();
}
BatchDrafts batch_drafts() { return BatchDrafts::block; }
std::vector<BlockDraft> Engine::draft_block(const std::vector<int>& lanes, const std::vector<int>& anchors) { return draft_block(lanes, anchors, {}); }
std::vector<BlockDraft> Engine::draft_block(const std::vector<int>& lanes, const std::vector<int>& anchors, const std::vector<BlockDraw>& draws) {
    auto rq = block_requests(lanes, anchors);
    toy::require(draws.empty() || draws.size() == rq.size(), "stand-in: lanes and their draws");
    for (size_t i = 0; i < draws.size(); ++i) rq[i].draw = draws[i];
    ++toy::asked.drafts;
    for (auto& [lane, d] : toy::drawn) if (!d.kept) d.rows.clear();   // (the pass writes over the last one's rows)
    std::vector<BlockDraft> out;
    for (const BlockRequest& r : rq) {
        toy::Drawn d;
        out.push_back(toy::block(toy::texts[(size_t) r.lane], r.anchor, r.draw, &d));
        if (r.draw.temperature > 0) toy::drawn[r.lane] = std::move(d);
        else toy::drawn.erase(r.lane);
        toy::first_choice[r.lane].clear();
        for (const auto& p : out.back()) toy::first_choice[r.lane].push_back(p.token);
    }
    return out;
}
void Engine::keep_drafts(int lane, int places) {
    auto& d = toy::drawn.at(lane);
    toy::require(places > 0 && places <= (int) d.rows.size() && !d.kept, "stand-in: rows kept of no drawn draft, or twice");
    d.rows.resize((size_t) places), d.kept = places;
}
std::vector<double> Engine::draft_chances(int lane, int place, const std::vector<int>& tokens) {
    const auto& d = toy::drawn.at(lane);
    toy::require(place >= 0 && place < d.kept, "stand-in: chances of a draft nobody kept");
    std::vector<double> q;
    for (int t : tokens) q.push_back(ds41::chance(d.rows[(size_t) place].at((size_t) t), d.heat, d.log_mass[(size_t) place]));
    return q;
}
Engine::Ticket Engine::launch_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& rows) {
    toy::Window w{lanes, counts, rows, {}, false};
    for (size_t i = 0, r = 0; i < lanes.size(); r += (size_t) counts[i++])
        for (auto& z : toy::rows_of(toy::texts[(size_t) lanes[i]], {rows.begin() + (long) r, rows.begin() + (long) r + counts[i]})) w.logits.push_back(std::move(z));
    toy::require(w.logits.size() == rows.size() && rows.size() <= (size_t) MAXT, "stand-in: a window's rows");
    toy::asked.windows.push_back(rows);
    toy::flying.emplace(++toy::last_ticket, std::move(w));
    return toy::last_ticket;
}
std::vector<int> Engine::finish(Ticket t) {
    auto& w = toy::flying.at(t);
    w.finished = true, toy::outputs = w.logits;
    std::vector<int> o;
    for (const auto& z : w.logits) o.push_back(toy::best(z));
    return o;
}
void Engine::commit_rows(Ticket t, const std::vector<int>& keep) {
    const auto& w = toy::flying.at(t);
    for (size_t i = 0, r = 0; i < keep.size(); r += (size_t) w.counts[i++]) {
        toy::require(w.finished && keep[i] > 0 && keep[i] <= w.counts[i], "stand-in: a commit of more than the window");
        auto& text = toy::texts[(size_t) w.lanes[i]];
        text.insert(text.end(), w.rows.begin() + (long) r, w.rows.begin() + (long) r + keep[i]);
        (w.lanes[i] == cur_ ? pos_ : lanes_[(size_t) w.lanes[i]].pos) += keep[i];
    }
    toy::flying.erase(t);
}
std::vector<int> Engine::verify_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& rows) { return finish(launch_rows(lanes, counts, rows)); }
void Engine::commit_rows(const std::vector<int>& keep) { commit_rows(toy::last_ticket, keep); }
std::vector<std::vector<int>> Engine::held_layouts(const std::vector<int>&) const { return {}; }
bool Engine::ngram_reads_ahead() const { return false; }
void Engine::ngram_prefetch(const std::vector<int>&) const {}
Engine::SeqState::~SeqState() = default;
std::shared_ptr<Engine::SeqState> Engine::save_state(bool) { throw std::logic_error("stand-in: no saved states"); }
void Engine::load_state(const SeqState&) { throw std::logic_error("stand-in: no saved states"); }
size_t Engine::SeqState::total() const { return tokens.size() * sizeof(int); }
int Engine::draft(int, bool from_main, int, const std::vector<int>&, int, const Penalties::Row*, bool cands) {   // (there is no draft layer; main has it read the last rows of a reply, whose draft nobody takes)
    toy::require(from_main && !cands, "stand-in: a draft of a draft layer");
    return 0;
}
std::vector<std::vector<std::pair<float, int>>> Engine::top_tokens(int T, const Penalties& pen) {
    toy::require(T == (int) toy::outputs.size() && (pen.rows.empty() || (int) pen.rows.size() == T), "stand-in: candidates of other rows than the last window's");
    std::vector<std::vector<std::pair<float, int>>> out;
    for (int t = 0; t < T; ++t) {
        toy::Logits z = toy::outputs[(size_t) t];
        if (!pen.rows.empty())
            for (const auto& [token, n] : pen.rows[(size_t) t].counts) {   // (k_topk_rows' rule)
                float& l = z[(size_t) token];
                l = (l <= 0.f ? l * pen.rows[(size_t) t].repeat : l / pen.rows[(size_t) t].repeat) - (float) n * pen.rows[(size_t) t].freq - pen.rows[(size_t) t].present;
            }
        out.push_back(toy::ranked(z));
        out.back().resize(std::min(out.back().size(), toy::candidates));
    }
    return out;
}
#if __has_include("../src/seq_state.cpp")
// main's engine, where this one comes to it: windows ahead of a lone reply's, and one draft call for several lanes. This one says it has neither, and nobody may ask for one.
bool Engine::can_ahead() const { return false; }
bool Engine::drafts_lanes() { return false; }
bool Engine::ahead_fits(int) const { throw std::logic_error("stand-in: no window ahead"); }
bool Engine::ahead(const std::vector<int>&) { throw std::logic_error("stand-in: no window ahead"); }
void Engine::verify_launch(const std::vector<int>&) { throw std::logic_error("stand-in: no window in two parts"); }
std::vector<int> Engine::verify_finish() { throw std::logic_error("stand-in: no window in two parts"); }
void Engine::commit(int, bool) { throw std::logic_error("stand-in: no window in two parts"); }
std::vector<Engine::Drafted> Engine::draft_lanes(const std::vector<DraftAsk>&, bool, bool) { throw std::logic_error("stand-in: no draft layer"); }
#endif
}  // namespace fnx
