#include "batch.hpp"
#include "given_replies.hpp"
#if FNX_DS41
#include "ds41_card_count.hpp"
#endif
#include "env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace fnx {

namespace {
constexpr double DECAY = 0.99;   // the acceptance statistics follow the text (Session::generate's is 0.97)
// priors: a chain draft stands 70% of the time (as alone), a lookup 80% (a match tends to run on)
constexpr double CHAIN_PRIOR = 0.7, LOOKUP_PRIOR = 0.8;
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
std::vector<int> tail(const std::vector<int>& v, int n) {
    return std::vector<int>(v.size() > (size_t) n ? v.end() - n : v.begin(), v.end());
}
void check_limit(const std::vector<BatchLane*>& lanes, const std::vector<int>& limit) {
    if (limit.size() != lanes.size()) throw std::runtime_error("batch decoder: a limit each lane");
    for (int x : limit)
        if (x < 1) throw std::runtime_error("batch decoder: a lane without room for a token");
}
// reach[j]: the chance that drafts 0 .. j all stand, from the decayed counts. A position never reached yet (its counts
// still the prior's: tried exactly 1) follows the trend of the two before it, q_last * min(1, q_last / q_before):
// a lane whose drafts all stand (a code edit) is not held short by the prior until something drafts that deep, and one
// whose drafts stand less the deeper they go (new code's chains) is not drafted deeper than that falling rate pays
std::vector<double> reach_of(const std::vector<double>& tried, const std::vector<double>& stood, int n) {
    std::vector<double> r((size_t) n);
    double p = 1.0, q1 = -1.0, q2 = -1.0;   // the last two positions' rates (q1 the last), -1 before any
    for (int j = 0; j < n; ++j) {
        double q = stood[(size_t) j] / tried[(size_t) j];
        if (tried[(size_t) j] == 1.0 && q1 >= 0.0) q = q2 > 0.0 ? q1 * std::min(1.0, q1 / q2) : q1;
        r[(size_t) j] = p *= q;
        q2 = q1;
        q1 = q;
    }
    return r;
}
}  // namespace

void BatchLane::start(int lane_, const Sampling& s_, const std::mt19937_64& rng_, std::vector<int> ctx_) {
    if (ctx_.empty()) throw std::runtime_error("batch lane: no next token");
    lane = lane_;
    s = s_;
    rng = rng_;
    under = ExtraOdds{};
    probe = ExtraProbe{};
    extra = -1;
    begun = ctx_.size();
    ctx = std::move(ctx_);
    drafts.clear();
    qs.clear();
    chain = false;
    block = false;
    chains = 0;
    shadow = -1;
    shadow_q = Dist{};
    tried.assign(MAXT, 1.0);
    stood.assign(MAXT, CHAIN_PRIOR);
    lk_tried.assign(MAXT, 1.0);
    lk_stood.assign(MAXT, LOOKUP_PRIOR);
    offered = accepted = 0;
}

void BatchLane::cut(int rows) {
    const size_t d = (size_t) std::max(0, rows - 1);
    if (drafts.size() > d) drafts.resize(d), qs.resize(d);
}

BatchDecoder::BatchDecoder(Engine& e, int K, int lookup_k, std::vector<int> eos, BatchDrafts mode)
    : e_(e), K_(K), LK_(lookup_k), eos_(std::move(eos)), mode_(mode) {
    if (mode_ == BatchDrafts::off) throw std::runtime_error("batch decoder: FNX_BATCH_DRAFTS is off");
    if (K_ < 1 || K_ + 1 > MAXT) throw std::runtime_error("batch decoder: K must be 1.." + std::to_string(MAXT - 1));
    if (LK_ < 0 || LK_ + 1 > MAXT) throw std::runtime_error("batch decoder: lookup drafts must be 0.." + std::to_string(MAXT - 1));
    // as Session::generate reads them: whole numbers, a bad value an error here (at start) rather than read as on
    pen_drafts_ = env_int("FNX_DRAFT_PEN", 1) != 0;
    samp_drafts_ = env_int("FNX_DRAFT_SAMPLE", 1) != 0;
    // FNX_BATCH_FIXED=k (sweeps): every lane gets min(k, what it has on offer) drafts, no plan and no exploring
    const long long fixed = env_int("FNX_BATCH_FIXED", -1);
    if (fixed < -1 || fixed + 1 > MAXT) throw std::runtime_error("FNX_BATCH_FIXED: -1 (the plan) or 0.." + std::to_string(MAXT - 1));
    fixed_ = (int) fixed;
    const long long horizon = env_int("FNX_BATCH_HORIZON", 4);
    if (horizon < 1 || horizon > 1000) throw std::runtime_error("FNX_BATCH_HORIZON: 1 to 1000 windows");
    horizon_ = (double) horizon;
    trace_ = env_int("FNX_BATCH_TRACE", 0) != 0;
    extra_ = env_flag("FNX_DRAFT_EXTRA");
    if (extra_ && mode_ != BatchDrafts::block) throw std::runtime_error("FNX_DRAFT_EXTRA is for a block source's words (FNX_BATCH_DRAFTS=block): unset it");
#if FNX_DS41
    if (const char* profile = std::getenv("FNX_DS41_BATCH_VERIFY_MS"))
        cost_ = RowCost::from_verify_profile(profile, MAXT);
    clip_output_ = env_flag("FNX_DS41_BATCH_CLIP_OUTPUT");
#endif
}

bool BatchDecoder::is_eos(int t) const { return std::find(eos_.begin(), eos_.end(), t) != eos_.end(); }

void BatchDecoder::clip_to_output(const std::vector<BatchLane*>& lanes, const std::vector<int>& remaining) const {
    for (size_t i = 0; i < lanes.size(); ++i)
        if (clips_output(lanes[i]->s)) lanes[i]->cut(remaining[i]);
}

void BatchDecoder::fit(const std::vector<BatchLane*>& lanes, const std::vector<int>& remaining) const {
    check_limit(lanes, remaining);
    if (clip_output_) clip_to_output(lanes, remaining);
    fit(lanes);
}

void BatchDecoder::fit(const std::vector<BatchLane*>& lanes) { cut_to_window(lanes, MAXT); }

int BatchDecoder::draft_one(BatchLane& L, int T, bool from_main, int src_row, const std::vector<int>& toks, int pos0,
                            const std::vector<int>& pen_seq, Dist& q) {
    const bool pen = pen_drafts_ && penalizes(L.s), samp = samp_drafts_ && L.s.temperature > 0.f;
    Engine::Penalties::Row row;
    if (pen) row = penalty_row(pen_seq, L.s);
    int d = e_.draft(T, from_main, src_row, toks, pos0, pen ? &row : nullptr, samp);
    ++last_calls;
    q = Dist{};
    if (samp) {
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        q = make_dist(e_.last_draft_cands, L.s);
        d = draw(q, unif(L.rng));
    }
    return d;
}

void BatchDecoder::open(BatchLane& L, const std::vector<int>& rows, int p0) {
    if (mode_ != BatchDrafts::mtp || rows.empty()) return;
    if (!L.drafts.empty() || L.ctx.empty()) throw std::runtime_error("batch decoder: open a lane just started");
    std::vector<int> next(rows.begin() + 1, rows.end());   // the token after each row
    next.push_back(L.ctx.back());
    std::vector<int> pen_seq;
    if (pen_drafts_ && penalizes(L.s)) pen_seq = tail(L.ctx, L.s.pen_last_n);
    const int was = e_.lane();
    e_.use_lane(L.lane);
    Dist q;
    const int d = draft_one(L, (int) rows.size(), true, 0, next, p0, pen_seq, q);
    e_.use_lane(was);
    L.drafts = {d};
    L.qs = {std::move(q)};
    L.chain = true;
    ++L.chains;
}

void BatchDecoder::read(int lane, const std::vector<int>& rows, int p0, int next) {
    if (mode_ != BatchDrafts::mtp || rows.empty()) return;
    std::vector<int> after(rows.begin() + 1, rows.end());
    after.push_back(next);
    const int was = e_.lane();
    e_.use_lane(lane);
    (void) e_.draft((int) rows.size(), true, 0, after, p0);
    e_.use_lane(was);
}

// The window's rows from its lanes, with a final cap check if the caller knows each lane's remaining output.
void BatchDecoder::prepare(const std::vector<BatchLane*>& lanes, const std::vector<int>* limit, Pending& p) const {
    if (lanes.empty()) throw std::runtime_error("batch decoder: one lane or more");
    if (limit) check_limit(lanes, *limit);
    for (const BatchLane* L : lanes) {
        if (L->ctx.empty()) throw std::runtime_error("batch decoder: a lane without its next token");
        if (L->qs.size() != L->drafts.size()) throw std::runtime_error("batch decoder: a lane's drafts without their distributions");
    }
    if (limit && clip_output_) clip_to_output(lanes, *limit);
    p.lanes = lanes;
    for (const BatchLane* lane : lanes) {
        const BatchLane& L = *lane;
        p.ids.push_back(L.lane);
        p.counts.push_back(L.rows());
        p.r0.push_back((int) p.rows.size());
        p.rows.push_back(L.ctx.back());
        p.rows.insert(p.rows.end(), L.drafts.begin(), L.drafts.end());
    }
}

// Whether settle_rows will ask for the candidates of these lanes' rows, and with no penalties.
static bool plain_sampling(const std::vector<BatchLane*>& lanes) {
    const auto draws = [](const BatchLane* L) { return L->s.temperature > 0.f; };
    return std::any_of(lanes.begin(), lanes.end(), draws) && std::none_of(lanes.begin(), lanes.end(), [](const BatchLane* L) { return penalizes(L->s); });
}

#if FNX_DS41
bool BatchDecoder::card_count(const Pending& p, ds41::CardCount& c) const {
    if (mode_ != BatchDrafts::block || p.lanes.size() > (size_t) ds41::DS_LANES || p.rows.size() > (size_t) MAXT) return false;
    c = {};
    c.lanes = (int) p.lanes.size(), c.rows = (int) p.rows.size();
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    for (size_t i = 0; i < p.lanes.size(); ++i) {
        const BatchLane& L = *p.lanes[i];
        if (penalizes(L.s) || L.shadow >= 0 || std::any_of(L.qs.begin(), L.qs.end(), [](const Dist& q) { return !q.ids.empty(); })) return false;
        const size_t r0 = (size_t) p.r0[i], rows = (size_t) p.counts[i], said = L.given ? L.ctx.size() - L.given_from : 0;
        c.lane[i] = {L.lane, 0, p.r0[i], p.counts[i], L.s.top_k, L.s.temperature, L.s.top_p, L.s.min_p, L.s.min_p > 0.f ? std::log(L.s.min_p) : 0.f};
        std::mt19937_64 rng = L.rng;   // (a copy: settle_rows draws them itself)
        for (size_t a = 0; a < rows; ++a) {
            c.word[r0 + a] = p.rows[r0 + a];
            c.given[r0 + a] = L.given && said + a < L.given->size() ? (*L.given)[said + a] : -1;
            c.draw[r0 + a] = L.s.temperature > 0.f ? unif(rng) : 0.0;
        }
    }
    return true;
}
#endif
void BatchDecoder::tell_engine(const Pending& p) const {
    e_.want_top(plain_sampling(p.lanes));
#if FNX_DS41
    ds41::CardCount c;
    if (e_.cards_count() && card_count(p, c)) e_.want_draft(c);
#endif
}

std::vector<BatchDecoder::Emitted> BatchDecoder::window(const std::vector<BatchLane*>& lanes, const std::vector<int>& limit,
                                                        const std::function<void(int, int)>& emit) {
    Pending p;
    p.t0 = std::chrono::steady_clock::now();
    prepare(lanes, &limit, p);
    const int T = (int) p.rows.size();
    tell_engine(p);
    const auto tv = std::chrono::steady_clock::now();
    const std::vector<int> o = e_.verify_rows(p.ids, p.counts, p.rows);
    last_verify_ms = ms_since(tv);
    last_rows = T;
    if (e_.last_capture_ms > 0.0) capture_ms_ = 0.8 * capture_ms_ + 0.2 * e_.last_capture_ms;
    return settle_rows(p, o, limit, emit, [&](const std::vector<int>& keep) { e_.commit_rows(keep); });
}

// ---- pipeline stages (ds41 WP5): a window launched and settled apart (Engine::launch_rows / finish / commit_rows)
BatchDecoder::Pending BatchDecoder::launch(const std::vector<BatchLane*>& lanes, const std::vector<int>& remaining) {
    Pending p;
    p.t0 = std::chrono::steady_clock::now();
    prepare(lanes, remaining.empty() ? nullptr : &remaining, p);
    tell_engine(p);
    p.t = e_.launch_rows(p.ids, p.counts, p.rows);
    return p;
}

std::vector<BatchDecoder::Emitted> BatchDecoder::settle(Pending& p, const std::vector<int>& limit, const std::function<void(int, int)>& emit, const Beside& beside) {
    if (!p.t) throw std::runtime_error("batch decoder: settle a window launch() made");
    check_limit(p.lanes, limit);
    const auto tv = std::chrono::steady_clock::now();
    const std::vector<int> o = e_.finish(p.t);
    last_verify_ms = ms_since(tv);   // the wait for its results
    last_rows = (int) p.rows.size();
    if (e_.last_capture_ms > 0.0) capture_ms_ = 0.8 * capture_ms_ + 0.2 * e_.last_capture_ms;
    const Engine::Ticket t = p.t;
    p.t = 0;
    struct While {
        Beside& b;
        ~While() { b = {}; }
    } now{beside_};
    beside_ = beside;
    return settle_rows(p, o, limit, emit, [&](const std::vector<int>& keep) { e_.commit_rows(t, keep); });
}
// ---- end pipeline stages

// after the window ran (each row's greedy token o): each lane's tokens accepted and emitted, the rows kept committed
// (commit), the drafts for the lanes still going (window's text from here on, unchanged)
std::vector<BatchDecoder::Emitted> BatchDecoder::settle_rows(const Pending& pw, const std::vector<int>& o, const std::vector<int>& limit,
                                                             const std::function<void(int, int)>& emit,
                                                             const std::function<void(const std::vector<int>&)>& commit) {
    const std::vector<BatchLane*>& lanes = pw.lanes;
    const std::vector<int>& counts = pw.counts;
    const std::vector<int>& rows = pw.rows;
    const std::vector<int>& r0 = pw.r0;
    const auto t0 = pw.t0;
    const int n = (int) lanes.size(), T = (int) rows.size();
    bool sample = false, pen = false;
    for (const BatchLane* L : lanes) {
        sample = sample || L->s.temperature > 0.f;
        pen = pen || penalizes(L->s);
    }
    std::vector<std::vector<std::pair<float, int>>> cand;
    if (sample) {
        // each row's penalties as the lane alone would apply them: its window, then its rows before this one
        Engine::Penalties P;
        if (pen)
            for (int i = 0; i < n; ++i) {
                const BatchLane& L = *lanes[(size_t) i];
                const bool p = penalizes(L.s);
                std::vector<int> seq;
                if (p) seq = tail(L.ctx, L.s.pen_last_n);
                for (int j = 0; j < counts[(size_t) i]; ++j) {
                    if (p && j > 0) seq.push_back(rows[(size_t) (r0[(size_t) i] + j)]);
                    P.rows.push_back(p ? penalty_row(seq, L.s) : Engine::Penalties::Row{});
                }
            }
        cand = e_.top_tokens(T, P);
    }
    std::vector<int> keep((size_t) n), going;
    std::vector<Emitted> out((size_t) n);
    std::vector<std::vector<int>> got((size_t) n);
    for (int i = 0; i < n; ++i) {
        BatchLane& L = *lanes[(size_t) i];
        const int k = counts[(size_t) i], b = r0[(size_t) i];
        std::vector<int> oi(o.begin() + b, o.begin() + b + k);
        if (L.shadow >= 0) {   // no drafts this window: the draft layer's unverified first draft, scored as it would have stood
            double stand;
            if (L.s.temperature <= 0.f) {
                stand = L.shadow == oi[0] ? 1.0 : 0.0;
            } else {
                const Dist pd = make_dist(cand[(size_t) b], L.s);
                stand = L.shadow_q.ids.empty() ? pd.prob(L.shadow) : std::min(1.0, pd.prob(L.shadow) / L.shadow_q.prob(L.shadow));
            }
            L.tried[0] = L.tried[0] * DECAY + 1.0;
            L.stood[0] = L.stood[0] * DECAY + stand;
            L.shadow = -1;
            L.shadow_q = Dist{};
        }
        int a = 1;
        if (L.s.temperature <= 0.f) {
            while (a < k && rows[(size_t) (b + a)] == oi[(size_t) a - 1]) ++a;
        } else {
            // speculative sampling as Session::generate: draft j + 1, drawn from q_j (fixed: all on it), stands with
            // probability min(1, p_j / q_j); else row j's token is drawn from max(0, p_j - q_j) normalized and the lane's
            // rows end there. All standing: one more from its last row
            std::uniform_real_distribution<double> unif(0.0, 1.0);
            for (a = 0; a < k; ++a) {
                Dist d = make_dist(cand[(size_t) (b + a)], L.s);
                if (a + 1 < k) {
                    const int dr = rows[(size_t) (b + a + 1)];
                    const Dist& q = L.qs[(size_t) a];
                    const bool fixed = q.ids.empty();
                    if (unif(L.rng) * (fixed ? 1.0 : q.prob(dr)) < d.prob(dr)) {
                        oi[(size_t) a] = dr;
                        continue;
                    }
                    const Dist p0 = d;
                    double rest = 0.0;
                    for (size_t m = 0; m < d.ids.size(); ++m) {
                        const double qm = fixed ? (d.ids[m] == dr ? 1.0 : 0.0) : q.prob(d.ids[m]);
                        d.p[m] = std::max(0.0, d.p[m] - qm);
                        rest += d.p[m];
                    }
                    // p <= q everywhere means p == q, where a draft is never rejected but by rounding: draw from p
                    if (rest > 1e-12) for (double& v : d.p) v /= rest;
                    else d = p0;
                }
                oi[(size_t) a] = draw(d, unif(L.rng));
                ++a;
                break;
            }
        }
        if (L.given)   // (all of the above for its cost)
            if (const int g = give_words(*L.given, L.ctx.size() - L.given_from, rows.data() + b, k, oi)) a = g;
        if (L.probe.word >= 0)
            settle_probe(L, rows.data() + b, k, a, [&](int j) { return o[(size_t) (b + j)]; }, [&](int j) { return make_dist(cand[(size_t) (b + j)], L.s); });
        if (!L.block && !L.drafts.empty()) {   // draft position j was reached if every draft before it stood
            std::vector<double>& tr = L.chain ? L.tried : L.lk_tried;
            std::vector<double>& sd = L.chain ? L.stood : L.lk_stood;
            const int acc = a - 1;
            for (int j = 0; j < (int) L.drafts.size() && j <= acc; ++j) {
                tr[(size_t) j] = tr[(size_t) j] * DECAY + 1.0;
                sd[(size_t) j] = sd[(size_t) j] * DECAY + (j < acc ? 1.0 : 0.0);
            }
        }
        int used = 0;
        for (int j = 0; j < a; ++j) {
            emit(i, oi[(size_t) j]);
            ++used;
            if (is_eos(oi[(size_t) j])) {
                out[(size_t) i].eos = true;
                break;
            }
            if (used >= limit[(size_t) i]) break;
        }
        keep[(size_t) i] = used;
        out[(size_t) i].n = used;
        // ds41 WP11b: acceptance per round for the code-prompt window.
        if(trace_)std::fprintf(stderr,"batch acceptance: lane %d source %s offered %zu accepted %d tokens %d\n",L.lane,L.block?"block":L.chain?"chain":"lookup",L.drafts.size(),used-1,used);
        L.offered += (long) L.drafts.size();
        L.accepted += used - 1;
        if (L.extra >= 0 && L.extra < (int) L.drafts.size()) ++extra.rows[L.extra_by.first][L.extra_by.second], extra.stood[L.extra_by.first][L.extra_by.second] += used - 1 > L.extra;
        L.extra = -1;
        got[(size_t) i].assign(oi.begin(), oi.begin() + used);
        L.ctx.insert(L.ctx.end(), got[(size_t) i].begin(), got[(size_t) i].end());
        L.drafts.clear();
        L.qs.clear();
        L.chain = false;
        if (!out[(size_t) i].eos && used < limit[(size_t) i]) going.push_back(i);
    }
    commit(keep);
    const int was = e_.lane();
    const auto td = std::chrono::steady_clock::now();
    last_calls = 0;
    draft_next(lanes, going, r0, got, limit);
    if (mode_ == BatchDrafts::mtp && reads_last_rows())   // the replies that ended here: their last rows too (Session::generate)
        for (int i = 0; i < n; ++i) {
            if (std::find(going.begin(), going.end(), i) != going.end()) continue;
            e_.use_lane(lanes[(size_t) i]->lane);
            (void) e_.draft(keep[(size_t) i], true, r0[(size_t) i], got[(size_t) i], e_.pos() - keep[(size_t) i]);
            ++last_calls;
        }
    e_.start_next();
    last_draft_ms = ms_since(td);
    e_.use_lane(was);
    last_ms = ms_since(t0);
    return out;
}

void BatchDecoder::join(BatchLane& lane, int id, const Sampling& s, const std::mt19937_64& rng, std::vector<int> ctx, int first) {
    lane.start(id, s, rng, std::move(ctx));
    if (mode_ != BatchDrafts::block || first < 2 || e_.lane_pos(id) < 1) return;   // (a prompt of one token: nothing was read, so there is nothing to draft from)
    const int was = e_.lane();
    const std::vector<BatchLane*> one(1, &lane);
    const std::vector<int> it(1, 0), room(1, first);
    draft_next(one, it, it, std::vector<std::vector<int>>(1), room);   // (nothing emitted yet)
    e_.use_lane(was);
}

// the drafts of the lanes still going for their next window: their lookups, the plan, then per lane the draft layer
// (it reads the lane's kept rows either way, so its cells stay current) and its chain where no lookup stands
void BatchDecoder::draft_next(const std::vector<BatchLane*>& lanes, const std::vector<int>& going, const std::vector<int>& r0,
                              const std::vector<std::vector<int>>& got, const std::vector<int>& limit) {
    if (going.empty()) return;
    const bool mtp = mode_ == BatchDrafts::mtp;
    // ---- ds41 WP11b: one pass for all continuing conversations.
    std::vector<BlockDraft> blocks;
    std::vector<bool> use_block(going.size(),false);
    if(mode_==BatchDrafts::block){
        std::vector<int> ids,anchors;
        for(int i:going){ids.push_back(lanes[i]->lane);anchors.push_back(lanes[i]->ctx.back());}
        blocks=e_.draft_block(ids,anchors);++last_calls;
        e_.start_next();   // (nothing below runs on the cards)
        if(blocks.size()!=going.size())throw std::runtime_error("block source: missing lane");
    }
    const float confidence=float(env_num("FNX_BLOCK_CONF",0.7));
    // ---- end ds41 WP11b
    std::vector<std::vector<int>> look(going.size());
    std::vector<int> chain_room(going.size()), rows_room(going.size());
    std::vector<RowOffer> offers(going.size());
    for (size_t g = 0; g < going.size(); ++g) {
        const size_t i = (size_t) going[g];
        BatchLane& L = *lanes[i];
        // The last emitted token is the next window's anchor. It already counts toward the cap, and its
        // verification can produce one further token. Only the remaining slots after that can use drafts.
        const int draft_room = clips_output(L.s) ? limit[i] - (int) got[i].size() - 1 : MAXT - 1;
        look[g] = lookup_drafts(L.ctx, std::min(LK_, draft_room), -1);
        // a chain's draft j writes the draft layer's cell at the lane's position - 1 + j: within the pages the lane holds
        // (taking a page here could find the pool empty; the next window's own pages come before it runs). Either way
        // the window's rows take positions pos .. pos + drafts, inside the context (as Session::generate clamps them)
        const int pos = e_.lane_pos(L.lane), row_room = std::min(draft_room, std::max(0, e_.max_ctx() - pos - 1));
        const int page_room = e_.lane_pages(L.lane) * KVP_POS - pos;
        if (page_room < 0)
            throw std::logic_error("batch: lane " + std::to_string(L.lane) + " at position " + std::to_string(pos) + " holds " +
                                   std::to_string(e_.lane_pages(L.lane)) + " pages of " + std::to_string(KVP_POS) + " positions");
        chain_room[g] = std::min({K_, page_room, row_room});
        rows_room[g] = std::min({K_, page_room - 2, row_room});   // (a block's drafts within the pages that the lane holds: the row in front of them, and the server asks for the position behind the last)
        RowOffer& of = offers[g];
        L.block=false;
        if(!blocks.empty()){
            auto br=block_reach(blocks[g],confidence,std::min(K_,row_room));
            const int lk=std::min(int(look[g].size()),row_room);
            auto lr=reach_of(L.lk_tried,L.lk_stood,lk);
            if(block_expected(br)>block_expected(lr)){
                use_block[g]=true;of.avail=int(br.size());of.reach=std::move(br);continue;
            }
        }
        if (!look[g].empty() || !mtp) {
            of.avail = std::min((int) look[g].size(), row_room);
            of.reach = reach_of(L.lk_tried, L.lk_stood, of.avail);
        } else {
            of.avail = chain_room[g];
            of.reach = reach_of(L.tried, L.stood, of.avail);
            of.chain = true;
            of.explore = (L.chains + 1) % 4 == 0;
        }
    }
    const int ng = (int) going.size();
    // together, the lanes' draft calls are one a position of the longest chain: a lane's draft costs its share of one
    const bool together = mtp && ng > 1 && Engine::drafts_lanes();
    RowCost cost = cost_;
    if (together) cost.chain_ms /= ng;
    const double base = cost_.round_ms + cost_.rows_ms(ng) + (mtp ? cost_.call_ms * (together ? 1 : ng) : blocks.empty() ? 0.0 : e_.last_draft_ms);
    std::vector<int> plan;
    if (fixed_ >= 0) {
        for (const RowOffer& of : offers) plan.push_back(std::min(fixed_, of.avail));
    } else {
        std::vector<int> ids;
        for (int i : going) ids.push_back(lanes[(size_t) i]->lane);
        const std::vector<std::vector<int>> held = e_.held_layouts(ids);
        plan = choose_rows(offers, MAXT, base, cost, held, e_.graphs_by_rows() ? 0.0 : capture_ms_ / horizon_);
        // what the plan would be with captures free: the same one blocked by the capture's charge SWITCH_AFTER windows
        // in a row is a lasting preference (the first windows' priors can hold a layout that never pays), so it goes in
        // and the capture is paid once
        const std::vector<int> free_plan = choose_rows(offers, MAXT, base, cost, held, 0.0);
        if (free_plan != plan) {
            blocked_streak_ = free_plan == blocked_ ? blocked_streak_ + 1 : 1;
            blocked_ = free_plan;
            if (blocked_streak_ >= SWITCH_AFTER) {
                plan = free_plan;
                blocked_streak_ = 0;
            }
        } else {
            blocked_streak_ = 0;
        }
    }
    if (extra_ && fixed_ < 0) draft_extra(lanes, going, blocks, rows_room, confidence, offers, use_block, plan);
    if (trace_) {   // FNX_BATCH_TRACE: each lane's offer (a block source's, chain or lookup, reach by position) and its plan
        std::string s = "batch plan:";
        for (size_t g = 0; g < offers.size(); ++g) {
            char buf[64];
            std::snprintf(buf, sizeof buf, " | %s d=%d", use_block[g] ? "block" : offers[g].chain ? "chain" : "look", plan[g]);
            s += buf;
            for (size_t j = 0; j < offers[g].reach.size() && j < 6; ++j) {
                std::snprintf(buf, sizeof buf, " %.2f", offers[g].reach[j]);
                s += buf;
            }
        }
        std::fprintf(stderr, "%s\n", s.c_str());
    }
    if (together) return draft_together(lanes, going, r0, got, look, chain_room, plan);
    for (size_t g = 0; g < going.size(); ++g) {
        const int i = going[g];
        BatchLane& L = *lanes[(size_t) i];
        const int used = (int) got[(size_t) i].size(), d = plan[g];
        if(use_block[g]){
            L.block=true;L.drafts.clear();
            for(int j=0;j<d;++j)L.drafts.push_back(blocks[g][j].token);
            L.qs.assign(size_t(d),Dist{});continue;
        }
        if (!mtp) {
            L.drafts.assign(look[g].begin(), look[g].begin() + d);
            L.qs.assign((size_t) d, Dist{});
            continue;
        }
        e_.use_lane(L.lane);
        const int p = e_.pos() - used;   // the lane's position before the window
        std::vector<int> pen_seq;
        if (pen_drafts_ && penalizes(L.s)) pen_seq = tail(L.ctx, L.s.pen_last_n);
        Dist q1;
        const int d1 = draft_one(L, used, true, r0[(size_t) i], got[(size_t) i], p, pen_seq, q1);
        if (d == 0) {
            L.shadow = d1;
            L.shadow_q = q1;
        }
        if (!look[g].empty() && look[g][0] == d1) {   // the lookup stands behind the draft layer's d1, as alone
            L.drafts.assign(look[g].begin(), look[g].begin() + d);
            L.qs.assign((size_t) d, Dist{});
            if (d > 0) L.qs[0] = std::move(q1);
            continue;
        }
        // the chain: each draft from the draft layer's own row for the one before (a lookup that missed d1 gives way to
        // a chain as long as the plan gave it, within the chain's room)
        const int k = std::min(d, chain_room[g]);
        if (k == 0) continue;
        ++L.chains;
        L.chain = true;
        L.drafts = {d1};
        L.qs.clear();
        L.qs.push_back(std::move(q1));
        for (int j = 1; j < k; ++j) {
            if (pen_drafts_ && penalizes(L.s)) pen_seq.push_back(L.drafts.back());
            Dist q;
            L.drafts.push_back(draft_one(L, 1, false, j == 1 ? used - 1 : 0, {L.drafts.back()}, p + used - 1 + j, pen_seq, q));
            L.qs.push_back(std::move(q));
        }
    }
}

void BatchDecoder::draft_extra(const std::vector<BatchLane*>& lanes, const std::vector<int>& going, const std::vector<BlockDraft>& blocks, const std::vector<int>& row_room, float cut,
                               std::vector<RowOffer>& offers, std::vector<bool>& use_block, std::vector<int>& plan) {
    if (beside_.lanes < 1 || (int) going.size() + beside_.lanes < 3) {   // nobody beside them, or fewer than three writers: nothing is watched either
        for (int i : going) lanes[(size_t) i]->probe = ExtraProbe{};
        return;
    }
    std::vector<ExtraLane> all;
    int T = 0;
    for (size_t g = 0; g < going.size(); ++g) {
        BatchLane& L = *lanes[(size_t) going[g]];
        const RowOffer& of = offers[g];
        ExtraLane x;
        x.id = L.lane, x.block = use_block[g], x.planned = plan[g], x.offered = of.avail, x.reach = &of.reach, x.room = plan[g] < row_room[g];
        T += 1 + plan[g];
        size_t j = 0;
        while (j < blocks[g].size() && blocks[g][j].acceptance >= cut) ++j;
        L.probe = ExtraProbe{};
        if (j < blocks[g].size()) {
            L.probe.word = blocks[g][j].token, L.probe.confidence = blocks[g][j].acceptance;
            for (size_t i = 0; i < j; ++i) L.probe.before.push_back(blocks[g][i].token);
            // (behind a block that is offered up to the cut, or where neither it nor a lookup has a word)
            if (use_block[g] ? of.avail == (int) j : of.avail == 0 && j == 0) x.behind = (j ? of.reach.back() : 1.0) * L.under.chance(L.probe.confidence, j > 0);
        }
        all.push_back(x);
    }
    if (going.size() != lanes.size()) return;   // (one of them has just ended: its place goes to others)
    const Extra e = choose_extra(all, T, beside_, MAXT);
    if (e.lane < 0) return;
    const size_t g = (size_t) e.lane;
    if (e.under) offers[g].reach.push_back(e.reach), ++offers[g].avail, use_block[g] = true;
    BatchLane& L = *lanes[(size_t) going[g]];
    L.extra = plan[g]++;
    L.extra_by = {e.under ? ExtraStats::by(L.under.seen(L.probe.confidence, !L.probe.before.empty())) : ExtraStats::left_out, L.ctx.size() >= L.begun + 96};
    if (trace_) std::fprintf(stderr, "batch extra: lane %d draft %d, %s, reach %.2f; %d rows beside %d\n", all[g].id, plan[g], e.under ? "under the cut" : "left out", e.reach, T, beside_.rows);
}

void BatchDecoder::settle_probe(BatchLane& L, const int* rows, int k, int a, const std::function<int(int)>& pick, const std::function<Dist(int)>& dist) {
    const ExtraProbe p = std::move(L.probe);
    L.probe = ExtraProbe{};
    const int j = (int) p.before.size();   // row j is behind the j words in front of it: if they were its lane's drafts, and stood
    if (k < j + 1 || a < j + 1 || !std::equal(p.before.begin(), p.before.end(), rows + 1)) return;
    const double came = L.s.temperature <= 0.f ? (pick(j) == p.word ? 1.0 : 0.0) : dist(j).prob(p.word);
    L.under.learn(p.confidence, j > 0, came);
    ++extra.watched[j > 0], extra.came[j > 0] += came;
}

// as the loop above lane by lane: the same calls' rows, the lane's own draws in the same order, so the same drafts
void BatchDecoder::draft_together(const std::vector<BatchLane*>& lanes, const std::vector<int>& going, const std::vector<int>& r0,
                                  const std::vector<std::vector<int>>& got, const std::vector<std::vector<int>>& look,
                                  const std::vector<int>& chain_room, const std::vector<int>& plan) {
    struct Chain {
        BatchLane* L;
        int k = 0, src = 0, pos = 0;   // its drafts in all; the row its next one goes on from, and that one's cell
        std::vector<int> pen_seq;
    };
    std::vector<Chain> at(going.size());
    bool any_samp = false;
    auto samples = [&](const BatchLane& L) { return samp_drafts_ && L.s.temperature > 0.f; };
    auto ask = [&](Chain& c, std::vector<int> toks, int src, int pos0) {
        Engine::DraftAsk a;
        a.lane = c.L->lane, a.src = src, a.pos0 = pos0, a.tokens = std::move(toks);
        if ((a.pen = pen_drafts_ && penalizes(c.L->s))) a.row = penalty_row(c.pen_seq, c.L->s);
        return a;
    };
    auto take = [&](BatchLane& L, const Engine::Drafted& d, Dist& q) {
        q = Dist{};
        if (!samples(L)) return d.tok;
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        q = make_dist(d.cands, L.s);
        return draw(q, unif(L.rng));
    };
    std::vector<Engine::DraftAsk> asks;
    for (size_t g = 0; g < going.size(); ++g) {
        const int i = going[g], used = (int) got[(size_t) i].size();
        Chain& c = at[g];
        c.L = lanes[(size_t) i];
        c.pos = e_.lane_pos(c.L->lane) - used;   // the lane's position before the window
        any_samp = any_samp || samples(*c.L);
        if (pen_drafts_ && penalizes(c.L->s)) c.pen_seq = tail(c.L->ctx, c.L->s.pen_last_n);
        asks.push_back(ask(c, got[(size_t) i], r0[(size_t) i], c.pos));
    }
    std::vector<Engine::Drafted> r = e_.draft_lanes(asks, true, any_samp);
    ++last_calls;
    int row = 0;
    for (size_t g = 0; g < going.size(); ++g) {
        Chain& c = at[g];
        BatchLane& L = *c.L;
        const int used = (int) got[(size_t) going[g]].size(), d = plan[g];
        row += used;
        c.src = row - 1;
        c.pos += used;   // its first chain draft's cell
        Dist q1;
        const int d1 = take(L, r[g], q1);
        if (d == 0) L.shadow = d1, L.shadow_q = q1;
        if (!look[g].empty() && look[g][0] == d1) {   // the lookup stands behind the draft layer's d1, as alone
            L.drafts.assign(look[g].begin(), look[g].begin() + d);
            L.qs.assign((size_t) d, Dist{});
            if (d > 0) L.qs[0] = std::move(q1);
            continue;
        }
        c.k = std::min(d, chain_room[g]);
        if (c.k == 0) continue;
        ++L.chains;
        L.chain = true;
        L.drafts = {d1};
        L.qs.clear();
        L.qs.push_back(std::move(q1));
    }
    for (int j = 1;; ++j) {
        std::vector<Chain*> on;
        for (Chain& c : at)
            if (j < c.k) on.push_back(&c);
        if (on.empty()) return;
        asks.clear();
        for (Chain* c : on) {
            if (pen_drafts_ && penalizes(c->L->s)) c->pen_seq.push_back(c->L->drafts.back());
            asks.push_back(ask(*c, {c->L->drafts.back()}, c->src, c->pos - 1 + j));
        }
        r = e_.draft_lanes(asks, false, any_samp);
        ++last_calls;
        for (size_t n = 0; n < on.size(); ++n) {
            Dist q;
            on[n]->L->drafts.push_back(take(*on[n]->L, r[n], q));
            on[n]->L->qs.push_back(std::move(q));
            on[n]->src = (int) n;
        }
    }
}

}  // namespace fnx
