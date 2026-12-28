#include "ds41_adapt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <immintrin.h>
#include <limits>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
namespace {
constexpr size_t MX = 17, GROUP = 8 * MX;   // a block of 32 weights; eight rows' blocks as the packed arena keeps them
constexpr int KB = N / 32;

// The arena's group: the eight rows' scales, then four 32-byte vectors, rows j and j + 4 in the halves of vector j. A row's
// block has value i in the low half of byte i and value i + 16 in the high half; its plane has value i in nibble i.
inline void unpack8(const uint8_t* g, uint8_t* code, size_t code_row, uint8_t* scale, size_t scale_row) {
    const __m256i low = _mm256_set1_epi8(15), pair = _mm256_set1_epi16(0x1001);   // a pair's first value + 16 x its second
    for (int j = 0; j < 4; ++j) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g + 8 + 32 * j));
        const __m256i first = _mm256_maddubs_epi16(_mm256_and_si256(v, low), pair);
        const __m256i second = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), low), pair);
        const __m256i c = _mm256_packus_epi16(first, second);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(code + j * code_row), _mm256_castsi256_si128(c));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(code + (j + 4) * code_row), _mm256_extracti128_si256(c, 1));
    }
    for (int r = 0; r < 8; ++r) scale[r * scale_row] = g[r];
}

// A card's slice of an expert in the arena, a run of blocks or rows at a time.
class ArenaSlice {
    const cpu::NumaArena& a_;
    const int layer_, slot_, first_, nb_;
    const uint8_t* unit(int m, int block) const {
        int p = 0;
        while (block >= a_.b1(p)) ++p;
        return a_.unit(p, layer_, m, block - a_.b0(p), slot_);
    }

public:
    // gate's blocks of 32 rows, then up's: 2 blocks() of them, each GU_CODES of codes and GU_SCALES of scales
    static constexpr size_t GU_CODES = size_t(32) * KB * 16, GU_SCALES = size_t(32) * KB;
    ArenaSlice(const cpu::NumaArena& a, const CardPlan& cp, int layer, int slot) : a_(a), layer_(layer), slot_(slot), first_(cp.fb0), nb_(cp.fb1 - cp.fb0) {
        if (!a.packed8() || slot < 0 || slot >= a.slots(layer) || a.b1(a.parts() - 1) != FFB || nb_ < 1 || cp.fb1 > FFB)
            throw std::runtime_error("ds41 residency: a slice outside the packed arena");
    }
    int blocks() const { return nb_; }
    void gate_up(int from, int to, uint8_t* codes, uint8_t* scales) const {
        if (!a_.kinds(layer_).mx_gu()) throw std::logic_error("ds41 residency: planes of gate and up that are not MXFP4");
        for (int i = from; i < to; ++i) {
            const uint8_t* g = unit(i / nb_, first_ + i % nb_);
            for (int r = 0; r < 32; r += 8)
                for (int k = 0; k < KB; ++k, g += GROUP) {
                    const size_t at = (size_t(i - from) * 32 + r) * KB + k;
                    unpack8(g, codes + at * 16, size_t(KB) * 16, scales + at, size_t(KB));
                }
        }
    }
    // output rows [from, to), eights: blocks() x 16 of codes and blocks() of scales each
    void down(int from, int to, uint8_t* codes, uint8_t* scales) const {
        if (!a_.kinds(layer_).mx_dn()) throw std::logic_error("ds41 residency: planes of a down that is not MXFP4");
        const uint8_t* col[FFB];
        for (int b = 0; b < nb_; ++b) col[b] = unit(cpu::NumaArena::DOWN, first_ + b);
        for (int n = from; n < to; n += 8)
            for (int b = 0; b < nb_; ++b) {
                const size_t at = size_t(n - from) * nb_ + b;
                unpack8(col[b] + n * MX, codes + at * 16, size_t(nb_) * 16, scales + at, size_t(nb_));
            }
    }
};
}  // namespace

std::vector<std::vector<int>> backed_residents(const std::vector<std::vector<char>>& resident, const std::vector<ExpertId>& rank, int backed) {
    std::vector<std::vector<int>> out(resident.size());
    std::vector<int> cold(resident.size());
    for (size_t l = 0; l < resident.size(); ++l) cold[l] = int(std::count(resident[l].begin(), resident[l].end(), 0));
    for (auto e = rank.rbegin(); e != rank.rend(); ++e)
        if (cold[size_t(e->layer)] && resident[size_t(e->layer)][size_t(e->expert)] && int(out[size_t(e->layer)].size()) < backed) out[size_t(e->layer)].push_back(e->expert);
    return out;
}

void planes_from_arena(const cpu::NumaArena& a, const CardPlan& cp, int layer, int slot, uint8_t* gu, uint8_t* down) {
    const ArenaSlice s(a, cp, layer, slot);
    const size_t nb = size_t(s.blocks());
    if (gu) s.gate_up(0, 2 * int(nb), gu, gu + 2 * nb * ArenaSlice::GU_CODES);
    if (down) s.down(0, N, down, down + size_t(N) * nb * 16);
}
void slot_from_arena(const cpu::NumaArena& a, const CardPlan& cp, int layer, int slot, uint8_t* to) {
    using cpu::NumaArena;
    const auto& k = a.kinds(layer);
    const auto at = k.slot(cp.fb0, cp.fb1, N, N);
    const bool gu = k.mx_gu(), dn = k.mx_dn();
    if (gu || dn) planes_from_arena(a, cp, layer, slot, gu ? to : nullptr, dn ? to + at.down : nullptr);
    const auto units = [&](int m, uint8_t* first) {
        const size_t bytes = a.unit_bytes(layer, m);
        if (!bytes) return;
        a.runs(layer, m, slot, cp.fb0, cp.fb1, [&](const uint8_t* from, size_t apart, int place, int n) {
            for (int i = 0; i < n; ++i) std::memcpy(first + size_t(place + i) * bytes, from + size_t(i) * apart, bytes);
        });
    };
    if (!gu) units(NumaArena::GATE, to), units(NumaArena::UP, to + at.up);
    if (!dn) units(NumaArena::DOWN, to + at.down), units(NumaArena::DBLK, to + at.d);
}
std::vector<cpu::LayerKinds> free_slots(const Plan& p, int s, int swaps) {
    const auto& st = p.stages.at(size_t(s));
    std::vector<cpu::LayerKinds> kinds, out;
    std::vector<int> layers;
    for (int l = st.lo; l < st.hi; ++l) {
        const auto at = size_t(std::find(kinds.begin(), kinds.end(), p.kinds_of(l)) - kinds.begin());
        if (at == kinds.size()) kinds.push_back(p.kinds_of(l)), layers.push_back(0);
        ++layers[at];
    }
    for (size_t i = 0; i < kinds.size(); ++i) {
        const int n = kinds.size() == 1 ? swaps : std::max(2, (swaps * layers[i] + st.hi - st.lo - 1) / (st.hi - st.lo));
        out.insert(out.end(), size_t(n), kinds[i]);
    }
    return out;
}
size_t packed_bytes(const cpu::LayerKinds& k, int blocks) {
    return size_t(blocks) * N * MX * size_t((k.mx_gu() ? 2 : 0) + (k.mx_dn() ? 1 : 0));
}
size_t moving_bytes(const Plan& p, const CardPlan& c, int swaps) {
    size_t slots = 0, packed = 0;
    for (const auto& k : free_slots(p, c.stage, swaps)) slots += k.slot(c.fb0, c.fb1, N, N).bytes;
    for (int l = 0; l < NL; ++l) packed = std::max(packed, packed_bytes(p.kinds_of(l), c.fb1 - c.fb0));
    return slots + 2 * packed;
}
void planes_from_blocks(const uint8_t* src, size_t blocks, uint8_t* dst) {
    for (size_t i = 0; i < blocks; ++i, src += MX) {
        uint8_t* c = dst + i * 16;
        for (int j = 0; j < 8; ++j) {
            c[j] = uint8_t((src[1 + 2 * j] & 15) | (src[2 + 2 * j] & 15) << 4);
            c[8 + j] = uint8_t(src[1 + 2 * j] >> 4 | (src[2 + 2 * j] >> 4) << 4);
        }
        dst[blocks * 16 + i] = src[0];
    }
}

Residency::Residency(LoadPlan& plan, std::vector<LoadedCard>& cards, const cpu::NumaArena& arena, CardCopies& copies, const Options& o)
    : plan_(plan), cards_(cards), arena_(arena), copies_(copies), o_(o), loaded_(plan.resident), heat_(size_t(NL) * NEXP), held_(size_t(NL) * NEXP), fresh_(plan.model.stages.size()),
      at_once_(o.swaps), plus_(o.plus) {
    const auto& stages = plan.model.stages;
    if (stages.size() > stats_.by_stage.size() || !arena.packed8() || o.swaps < 1 || (o.threads < 1) != copies.queued() || cards.size() != plan.model.cards.size())
        throw std::runtime_error("ds41 residency: needs one or two stages, packed cold experts, a swap and a thread, or cards that order the copies");
    if (!copies.queued() && !experts_mxfp4(plan.model))
        throw std::runtime_error(std::string("ds41 residency: experts in ") + (experts_vtq(plan.model) ? "VTQ_T2P5" : "i-quants") +
                                 " move only out of page-locked RAM (FNX_DS41_PIN=1)");
    for (const auto& st : stages) {
        const auto& lead = cards.at(st.card0).experts;
        std::vector<int> free;
        for (size_t j = 0; j < lead.size(); ++j)
            if (lead[j].layer < 0) free.push_back(int(j));
        if (int(free.size()) < o.swaps) throw std::runtime_error("ds41 residency: a stage has fewer free slots than swaps at once");
        for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
            const auto& ex = cards[k].experts;
            if (ex.size() != lead.size()) throw std::runtime_error("ds41 residency: a stage's cards hold different experts");
            for (size_t j = 0; j < ex.size(); ++j)
                if (ex[j].layer != lead[j].layer || ex[j].expert != lead[j].expert || !(ex[j].kinds == lead[j].kinds) || !ex[j].gu || !ex[j].down)
                    throw std::runtime_error("ds41 residency: a stage's cards hold different experts");
        }
        std::reverse(free.begin(), free.end());   // taken from the back: the first one first
        free_slots_.push_back(std::move(free));
    }
    for (int l = stages.front().lo; l < stages.back().hi; ++l)
        for (int e = 0; e < NEXP; ++e)
            if (!plan.resident[l][e] && arena.slots(l) && arena.slot_of(l, e) < 0) throw std::runtime_error("ds41 residency: a cold expert is not in RAM");
    for (int i = 0; i < o.threads; ++i) threads_.emplace_back([this, i] { run(i); });
}

Residency::~Residency() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
    }
    work_.notify_all();
    for (auto& t : threads_) t.join();
}

void Residency::rule(int swaps, float plus) {
    if (swaps < 1 || swaps > o_.swaps) throw std::runtime_error("FNX_DS41_ADAPT_SWAPS: the load left " + std::to_string(o_.swaps) + " free expert slots a card");
    at_once_ = swaps, plus_ = plus;
}

int Residency::stage_of(int layer) const {
    const auto& stages = plan_.model.stages;
    for (size_t s = 0; s < stages.size(); ++s)
        if (layer >= stages[s].lo && layer < stages[s].hi) return int(s);
    throw std::runtime_error("ds41 residency: layer outside the stages");
}

int Residency::free_slot(int stage, int layer) const {
    const auto& free = free_slots_[size_t(stage)];
    const auto& experts = cards_[size_t(plan_.model.stages[size_t(stage)].card0)].experts;
    for (size_t i = free.size(); i-- > 0;)
        if (experts[size_t(free[i])].kinds == plan_.model.kinds_of(layer)) return int(i);
    return -1;
}

void Residency::copy(const Swap& sw, int card, int thread) {
    const auto& to = cards_[card].experts[sw.slot];
    const ArenaSlice s(arena_, plan_.model.cards[card], sw.layer, arena_.slot_of(sw.layer, sw.in));
    const size_t nb = size_t(s.blocks());
    int which = 0;
    const auto piece = [&](size_t codes, size_t scales, uint8_t* dst, size_t code_at, size_t scale_at, auto convert) {
        uint8_t* p = copies_.buffer(thread, which);
        convert(p, p + codes);
        copies_.send(thread, which, 0, card, dst + code_at, codes);
        copies_.send(thread, which, codes, card, dst + scale_at, scales);
        which = (which + 1) % CardCopies::BUFFERS;
    };
    auto* gu = static_cast<uint8_t*>(to.gu);
    const int blocks = 2 * int(nb), step = int(CardCopies::BUFFER / (ArenaSlice::GU_CODES + ArenaSlice::GU_SCALES));
    for (int b = 0; b < blocks; b += step) {
        const int e = std::min(blocks, b + step);
        piece(size_t(e - b) * ArenaSlice::GU_CODES, size_t(e - b) * ArenaSlice::GU_SCALES, gu, size_t(b) * ArenaSlice::GU_CODES,
              size_t(blocks) * ArenaSlice::GU_CODES + size_t(b) * ArenaSlice::GU_SCALES, [&](uint8_t* c, uint8_t* d) { s.gate_up(b, e, c, d); });
    }
    auto* down = static_cast<uint8_t*>(to.down);
    const int rows = int(CardCopies::BUFFER / (nb * MX)) / 8 * 8;
    for (int n = 0; n < N; n += rows) {
        const int e = std::min(N, n + rows);
        piece(size_t(e - n) * nb * 16, size_t(e - n) * nb, down, size_t(n) * nb * 16, size_t(N) * nb * 16 + size_t(n) * nb,
              [&](uint8_t* c, uint8_t* d) { s.down(n, e, c, d); });
    }
    copies_.finish(thread);
}

void Residency::run(int thread) {
    if (!o_.cpus.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : o_.cpus) CPU_SET(c, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);   // refused: it runs where the caller did
    }
    for (;;) {
        Task t;
        {
            std::unique_lock<std::mutex> lk(m_);
            work_.wait(lk, [&] { return stop_ || !tasks_.empty(); });
            if (stop_) return;
            t = tasks_.front();
            tasks_.pop_front();
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::exception_ptr failed;
        try {
            copy(*t.swap, t.card, thread);
        } catch (...) {
            failed = std::current_exception();
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(m_);
            stats_.copy_ms += ms;
            if (failed && !error_) error_ = failed;
            --t.swap->left;
        }
        done_.notify_all();
    }
}

bool Residency::wait(Swap& sw) {
    std::unique_lock<std::mutex> lk(m_);
    const bool late = sw.left != 0 && !error_;
    if (late) {
        const auto t0 = std::chrono::steady_clock::now();
        done_.wait(lk, [&] { return sw.left == 0; });
        stats_.late_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    // A failed copy leaves the tables as they are. The Model still refuses to go on: its placement is not what it says.
    if (error_) std::rethrow_exception(error_);
    return late;
}
void Residency::wait_copies() {
    for (auto& sw : swaps_) wait(sw);
    copies_.settle();
}

void Residency::settled(const uint32_t* counts) {
    // A prompt read in chunks settles all at once: its picks weigh what they would have, 32 rows a window.
    uint64_t picks = 0;
    for (size_t i = 0; i < heat_.size(); ++i) picks += counts[i];
    const auto windows = std::max<uint64_t>(1, picks / (uint64_t(TOPK) * NL * 32));
    const float keep = std::pow(o_.decay, float(windows));
    const float each = windows == 1 ? 1.f : (1.f - keep) / (float(windows) * (1.f - o_.decay));
    for (size_t i = 0; i < heat_.size(); ++i) heat_[i] = heat_[i] * keep + float(counts[i]) * each;
    std::fill(fresh_.begin(), fresh_.end(), char(1));
}

// The hottest cold expert of a layer and the coldest resident that may go, if the first is that much hotter.
Residency::Best Residency::best(int l) const {
    const size_t at = size_t(l) * NEXP;
    float hot = 0, low = std::numeric_limits<float>::infinity();
    Best b;
    for (int e = 0; e < NEXP; ++e) {
        const float h = heat_[at + e];
        if (held_[at + e]) continue;
        if (!plan_.resident[l][e]) {
            if (h > hot) hot = h, b.in = e;
        } else if (h < low && arena_.slot_of(l, e) >= 0) low = h, b.out = e;
    }
    if (b.in < 0 || b.out < 0 || !(hot > o_.margin * low + plus_)) return {};
    b.gain = hot - low;
    return b;
}

void Residency::start(int layer, int in, int out, long due) {
    const int stage = stage_of(layer);
    const auto& st = plan_.model.stages[stage];
    const int old = cards_[st.card0].slot_of[layer * NEXP + out], place = free_slot(stage, layer);
    if (old < 0 || arena_.slot_of(layer, in) < 0 || arena_.slot_of(layer, out) < 0 || place < 0)
        throw std::runtime_error("ds41 residency: a swap of layer " + std::to_string(layer) + " has no place to go");
    swaps_.push_back({stage, layer, in, out, free_slots_[stage][size_t(place)], old, copies_.queued() ? 0 : st.ncard, due});
    free_slots_[stage].erase(free_slots_[stage].begin() + place);
    held_[size_t(layer) * NEXP + in] = held_[size_t(layer) * NEXP + out] = 1;
    moved_.insert({layer, in}), moved_.insert({layer, out});
    ++stats_.started;
    if (copies_.queued()) {
        const auto& sw = swaps_.back();
        for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
            const auto& to = cards_[k].experts[sw.slot];
            copies_.enqueue(k, layer, arena_.slot_of(layer, in), sw.slot, to.gu, to.down);
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lk(m_);
        for (int k = st.card0; k < st.card0 + st.ncard; ++k) tasks_.push_back({&swaps_.back(), k});
    }
    work_.notify_all();
}

void Residency::retire(long oldest) {
    for (auto it = swaps_.begin(); it != swaps_.end();) {
        if (it->at < 0 || it->at > oldest) {
            ++it;
            continue;
        }
        free_slots_[it->stage].push_back(it->old);
        held_[size_t(it->layer) * NEXP + it->in] = held_[size_t(it->layer) * NEXP + it->out] = 0;
        it = swaps_.erase(it);
    }
}

void Residency::decide(long launched, long oldest, int stage) {
    retire(oldest);
    const long due = launched + (oldest < launched ? 2 : 1);
    const auto& stages = plan_.model.stages;
    for (size_t s = 0; s < stages.size(); ++s) {
        if ((stage >= 0 && size_t(stage) != s) || !fresh_[s]) continue;
        fresh_[s] = 0;
        std::vector<Best> b;
        for (int l = stages[s].lo; l < stages[s].hi; ++l) b.push_back(best(l));
        int moving = int(std::count_if(swaps_.begin(), swaps_.end(), [&](const Swap& w) { return size_t(w.stage) == s; }));   // (or not done with the old slot)
        while (moving < at_once_ && !free_slots_[s].empty()) {
            const auto top = std::max_element(b.begin(), b.end(), [](const Best& x, const Best& y) { return x.gain < y.gain; });
            if (!(top->gain > 0)) break;
            const int l = stages[s].lo + int(top - b.begin());
            if (free_slot(int(s), l) < 0) {   // its size's slots are all taken: another layer's turn
                top->gain = 0;
                continue;
            }
            start(l, top->in, top->out, due);
            *top = best(l);
            ++moving;
        }
    }
}

void Residency::flip(Swap& sw, long ticket) {
    const auto& st = plan_.model.stages[sw.stage];
    for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
        auto& c = cards_[k];
        auto &in = c.experts[sw.slot], &out = c.experts[sw.old];
        in.layer = sw.layer, in.expert = sw.in;
        out.layer = out.expert = -1;
        c.slot_of[sw.layer * NEXP + sw.in] = sw.slot;
        c.slot_of[sw.layer * NEXP + sw.out] = -1;
    }
    plan_.resident[sw.layer][sw.in] = 1;
    plan_.resident[sw.layer][sw.out] = 0;
    sw.at = ticket;
    ++stats_.flipped, ++stats_.by_stage[size_t(sw.stage)];
}

const std::vector<Residency::Flip>& Residency::flips(int stage, long ticket) {
    flips_.clear();
    for (auto& sw : swaps_) {
        if (sw.stage != stage || sw.at >= 0 || sw.due > ticket) continue;
        if (wait(sw)) ++stats_.late;
        flip(sw, ticket);
        flips_.push_back({sw.layer, sw.in, sw.out, sw.slot, sw.old});
    }
    return flips_;
}

void Residency::restart() {
    retire(std::numeric_limits<long>::max());
    for (auto& sw : swaps_) sw.due = 0;
    std::fill(fresh_.begin(), fresh_.end(), char(0));
}

void Residency::finish() {
    for (auto& sw : swaps_)
        if (sw.at < 0) wait(sw), flip(sw, 0);
    retire(std::numeric_limits<long>::max());
    copies_.settle();
    std::fill(fresh_.begin(), fresh_.end(), char(0));
}

void Residency::drop() {
    for (auto& sw : swaps_)
        if (sw.at < 0) wait(sw);
    copies_.settle();
    for (const auto& sw : swaps_) {
        free_slots_[sw.stage].push_back(sw.at < 0 ? sw.slot : sw.old);
        held_[size_t(sw.layer) * NEXP + sw.in] = held_[size_t(sw.layer) * NEXP + sw.out] = 0;
    }
    swaps_.clear();
    std::fill(fresh_.begin(), fresh_.end(), char(0));
}
void Residency::reset() {
    finish();
    for (int l = plan_.model.stages.front().lo; l < plan_.model.stages.back().hi; ++l) {
        std::vector<int> back, away;
        for (int e = 0; e < NEXP; ++e)
            if (bool(plan_.resident[l][e]) != bool(loaded_[l][e])) (loaded_[l][e] ? back : away).push_back(e);
        for (size_t i = 0; i < back.size(); ++i) {
            if (free_slot(stage_of(l), l) < 0) finish();
            start(l, back[i], away.at(i), 0);
        }
    }
    finish();
    std::fill(heat_.begin(), heat_.end(), 0.f);
}

}  // namespace fnx::ds41
