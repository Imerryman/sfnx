#include "ds41_adapt.hpp"

#include <algorithm>
#include <chrono>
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
inline void pack8(uint8_t* g, const uint8_t* code, size_t code_row, const uint8_t* scale, size_t scale_row) {
    const __m256i low = _mm256_set1_epi8(15);
    for (int j = 0; j < 4; ++j) {
        const __m256i c = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(code + j * code_row))),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + (j + 4) * code_row)), 1);
        const __m256i even = _mm256_and_si256(c, low), odd = _mm256_and_si256(_mm256_srli_epi16(c, 4), low);
        const __m256i q = _mm256_or_si256(_mm256_unpacklo_epi8(even, odd), _mm256_slli_epi16(_mm256_unpackhi_epi8(even, odd), 4));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(g + 8 + 32 * j), q);
    }
    for (int r = 0; r < 8; ++r) g[r] = scale[r * scale_row];
}

// f(group in the arena, its first row's codes, bytes to the next row's, its first row's scale, bytes to the next row's)
// over a card's slice of one expert.
template<class Arena, class Byte, class F>
void groups(Arena& a, const CardPlan& cp, int layer, int slot, Byte* gu, Byte* down, F f) {
    if (!a.packed8() || slot < 0 || slot >= a.slots(layer) || a.b1(a.parts() - 1) != FFB || cp.expert != 3 * size_t(cp.fb1 - cp.fb0) * N * MX)
        throw std::runtime_error("ds41 residency: a slice outside the packed arena");
    const int nb = cp.fb1 - cp.fb0;
    const auto unit = [&](int m, int block) {
        int p = 0;
        while (block >= a.b1(p)) ++p;
        return a.unit(p, layer, m, block - a.b0(p), slot);
    };
    Byte* const gu_scale = gu + 2 * size_t(nb) * 32 * KB * 16;
    for (int m = 0; m < 2; ++m)
        for (int b = 0; b < nb; ++b) {
            auto* g = unit(m, cp.fb0 + b);
            for (int r = 0; r < 32; r += 8)
                for (int k = 0; k < KB; ++k, g += GROUP) {
                    const size_t at = (size_t(m * nb + b) * 32 + r) * KB + k;
                    f(g, gu + at * 16, size_t(KB) * 16, gu_scale + at, size_t(KB));
                }
        }
    Byte* const down_scale = down + size_t(N) * nb * 16;
    decltype(unit(0, 0)) col[FFB];
    for (int b = 0; b < nb; ++b) col[b] = unit(cpu::NumaArena::DOWN, cp.fb0 + b);
    for (int n = 0; n < N; n += 8)
        for (int b = 0; b < nb; ++b) {
            const size_t at = size_t(n) * nb + b;
            f(col[b] + n * MX, down + at * 16, size_t(nb) * 16, down_scale + at, size_t(nb));
        }
}
}  // namespace

void planes_from_arena(const cpu::NumaArena& a, const CardPlan& cp, int layer, int slot, uint8_t* gu, uint8_t* down) {
    groups(a, cp, layer, slot, gu, down, unpack8);
}
void planes_to_arena(cpu::NumaArena& a, const CardPlan& cp, int layer, int slot, const uint8_t* gu, const uint8_t* down) {
    groups(a, cp, layer, slot, gu, down, pack8);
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

Residency::Residency(LoadPlan& plan, std::vector<LoadedCard>& cards, cpu::NumaArena& arena, CardCopies& copies,
                     uint8_t* staging, const Options& o)
    : plan_(plan), cards_(cards), arena_(arena), copies_(copies), staging_(staging), admission_(plan.resident, o.heat) {
    const auto& stages = plan.model.stages;
    const int spares = o.heat.inflight;
    if (!arena.packed8() || !staging || spares < 1 || o.threads < 1 || cards.size() != plan.model.cards.size())
        throw std::runtime_error("ds41 residency: needs packed cold experts, staging, free slots and a thread");
    for (const auto& st : stages) {
        const auto& lead = cards.at(st.card0).experts;
        std::vector<int> free;
        for (size_t j = 0; j < lead.size(); ++j)
            if (lead[j].layer < 0) free.push_back(int(j));
        if (int(free.size()) < spares) throw std::runtime_error("ds41 residency: a stage has fewer free slots than swaps at once");
        for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
            const auto& ex = cards[k].experts;
            if (ex.size() != lead.size()) throw std::runtime_error("ds41 residency: a stage's cards hold different experts");
            for (size_t j = 0; j < ex.size(); ++j)
                if (ex[j].layer != lead[j].layer || ex[j].expert != lead[j].expert || !ex[j].gu || !ex[j].down)
                    throw std::runtime_error("ds41 residency: a stage's cards hold different experts");
        }
        std::reverse(free.begin(), free.end());   // taken from the back: the first one first
        free_slots_.push_back(std::move(free));
    }
    free_ram_.assign(NL, -1);
    for (int l = 0; l < NL; ++l) {
        int cold = 0;
        for (int s = 0; s < arena.slots(l); ++s)
            if (arena.expert_of(l, s) < 0) free_ram_[l] = s;
            else ++cold;
        if (cold && free_ram_[l] < 0) throw std::runtime_error("ds41 residency: a layer has no free RAM slot");
    }
    for (int i = spares; i-- > 0;) free_buffers_.push_back(i);
    for (int i = 0; i < o.threads; ++i) threads_.emplace_back([this, cpus = o.cpus] { run(cpus); });
}

Residency::~Residency() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
    }
    work_.notify_all();
    for (auto& t : threads_) t.join();
}

int Residency::stage_of(int layer) const {
    const auto& stages = plan_.model.stages;
    for (size_t s = 0; s < stages.size(); ++s)
        if (layer >= stages[s].lo && layer < stages[s].hi) return int(s);
    throw std::runtime_error("ds41 residency: layer outside the stages");
}

void Residency::copy(const Swap& sw, int card) {
    const auto& cp = plan_.model.cards[card];
    const auto &in = cards_[card].experts[sw.slot], &out = cards_[card].experts[sw.old];
    SliceCopy c;
    c.card = card, c.buffer = sw.buffer, c.matrix = cp.expert / 3;
    // Each card has its own part of the swap's two buffers.
    c.in = staging_ + 2 * size_t(sw.buffer) * EXPERT_BYTES + size_t(cp.fb0) * 3 * N * MX, c.out = c.in + EXPERT_BYTES;
    c.in_gu = in.gu, c.in_down = in.down, c.out_gu = out.gu, c.out_down = out.down;
    copies_.download(c);
    planes_from_arena(arena_, cp, sw.layer, sw.cold, c.in, c.in + 2 * c.matrix);
    copies_.upload(c);
    planes_to_arena(arena_, cp, sw.layer, sw.spare, c.out, c.out + 2 * c.matrix);
}

void Residency::run(const std::vector<int>& cpus) {
    if (!cpus.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : cpus) CPU_SET(c, &set);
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
            copy(*t.swap, t.card);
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
}

void Residency::settled(const uint32_t* counts, int rows) {
    admission_.window(counts, rows);
    fresh_ = true;
}

void Residency::start(const tier::Swap& s, long launched) {
    const int stage = stage_of(s.layer), cold = arena_.slot_of(s.layer, s.in);
    const auto& st = plan_.model.stages[stage];
    const int old = cards_[st.card0].slot_of[s.layer * NEXP + s.out];
    if (cold < 0 || old < 0 || free_ram_[s.layer] < 0 || free_slots_[stage].empty() || free_buffers_.empty())
        throw std::runtime_error("ds41 residency: a swap of layer " + std::to_string(s.layer) + " has no place to go");
    swaps_.push_back({stage, s.layer, s.in, s.out, cold, free_ram_[s.layer], free_slots_[stage].back(), old, free_buffers_.back(), st.ncard, launched});
    free_ram_[s.layer] = -1;
    free_slots_[stage].pop_back();
    free_buffers_.pop_back();
    moved_.insert({s.layer, s.in}), moved_.insert({s.layer, s.out});
    ++stats_.started;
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
        arena_.set_slot(it->layer, it->in, -1);
        free_ram_[it->layer] = it->cold;
        free_slots_[it->stage].push_back(it->old);
        free_buffers_.push_back(it->buffer);
        admission_.finish({it->layer, it->in, it->out});
        it = swaps_.erase(it);
    }
}

void Residency::decide(long launched, long oldest) {
    retire(oldest);
    if (!fresh_) return;
    fresh_ = false;
    admission_.tick(picked_);
    for (const auto& s : picked_) start(s, launched);
}

const std::vector<Residency::Flip>& Residency::flips(int stage, long ticket) {
    flips_.clear();
    for (auto& sw : swaps_) {
        if (sw.stage != stage || sw.at >= 0 || sw.decided >= ticket) continue;
        if (wait(sw)) ++stats_.late;
        const auto& st = plan_.model.stages[stage];
        // The RAM copy of `out` is published before any window can ask the CPU for it.
        arena_.set_slot(sw.layer, sw.out, sw.spare);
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
        ++stats_.flipped;
        flips_.push_back({sw.layer, sw.in, sw.out, sw.slot, sw.old});
    }
    return flips_;
}

void Residency::restart() {
    retire(std::numeric_limits<long>::max());
    for (auto& sw : swaps_) sw.decided = -1;
    fresh_ = false;
}

}  // namespace fnx::ds41
