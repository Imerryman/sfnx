// FNX_DS41_CEILING, a lab's setting: how fast the engine would be if more of its experts were on the cards, before they can be.
//
//   off      nothing changes. The load has to have the setting too, so that the CPU's service asks here
//   record   the CPU's answers are kept, a row at a time, under everything that goes into one
//   FILE     as many experts count as on the cards as would fit if they had the sizes FILE gives them: its lines, "layer expert bytes", are an
//            order, and each stage takes from the top while the bytes of the experts it holds now last
//   all      every expert counts as on the cards
//   none     only those that are: what the ways below cost by themselves
//
// The text stays the engine's own under all of them. An expert that counts as on the cards and is not (a stand-in's) is still asked of the CPU,
// which gives the row it kept under `record`; the cards compute a resident of its layer in its place, in a job of its own, into rows that nobody
// adds. A request's other experts the CPU computes as always, for their time alone. A row that was never kept is computed whole, and counted.
#pragma once

#include "cpu_pool.hpp"
#include "ds41_model.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fnx::ds41 {

// The jobs of a window's stand-ins, numbered on from the router's, by a thread a pick with a barrier after each of the steps. ep: a cold expert's
// weights are null unless a resident stands in for it.
struct StandIns {
    static constexpr int MOST = cpu::MB_ROWS * TOPK;
    short expert[MOST], rank[MOST], job[MOST];   // by pick: its expert, the picks of it before this one, the job that begins here
    int before;                                  // jobs of the router's
    FNX_HD void find(int p, int picks, const int* topi, const int* slot_of, const char* const* ep) {
        if (p < picks) expert[p] = short(slot_of[topi[p]] < 0 && ep[topi[p]] ? topi[p] : -1);
    }
    FNX_HD void count(int p, int picks) {
        if (p >= picks) return;
        int r = 0;
        for (int q = 0; q < p; ++q) r += expert[q] == expert[p];
        rank[p] = short(expert[p] < 0 ? -1 : r);
    }
    FNX_HD bool begins(int p, int rows) const { return rank[p] >= 0 && rank[p] % rows == 0; }
    FNX_HD void number(int p, int picks, int rows) {
        if (p >= picks) return;
        int j = before;
        for (int q = 0; q < p; ++q) j += begins(q, rows);
        job[p] = short(begins(p, rows) ? j : -1);
    }
    template <class Job> FNX_HD void write(int p, int picks, int rows, Job* jobs) const {
        if (p >= picks || rank[p] < 0) return;
        int first = p, all = 0;
        for (int q = 0; q < picks; ++q) {
            if (expert[q] != expert[p]) continue;
            ++all;
            if (rank[q] == rank[p] / rows * rows) first = q;
        }
        Job& j = jobs[job[first]];
        j.y[rank[p] % rows] = p / TOPK, j.out[rank[p] % rows] = p;
        if (first == p) j.w = expert[p], j.n = all - rank[p] < rows ? all - rank[p] : rows;
    }
    FNX_HD int jobs(int picks, int rows) const {
        int j = before;
        for (int q = 0; q < picks; ++q) j += begins(q, rows);
        return j;
    }
};

class Ceiling {
public:
    enum class Mode { off, record, stand_in };
    explicit Ceiling(size_t most_bytes = size_t(12) << 30) : most_(most_bytes), of_(size_t(NL) * NEXP) {
        for (auto& r : of_) r = -1;
    }
    // Between two Engines: no window is on its way. rank: the load's order, best first
    void begin(const std::string& setting, const std::vector<StagePlan>& stages, const std::vector<std::vector<char>>& resident, const std::vector<ExpertId>& rank) {
        std::lock_guard<std::mutex> lock(m_);
        mode_ = Mode::off, said_ = "ds41 ceiling: " + (setting.empty() ? std::string("off") : setting), count_ = {};
        for (auto& r : of_) r = -1;
        if (setting.empty() || setting == "off") return;
        if (setting == "record") return void(mode_ = Mode::record);
        std::vector<char> on(size_t(NL) * NEXP, char(setting == "all"));
        if (setting != "all" && setting != "none") on = by_order(setting, stages, resident);
        // In their place the residents that the text asks for least, several of them: two jobs of one window should not find each other's weights in the L2
        std::vector<std::vector<int>> cool(size_t{NL});
        for (auto e = rank.rbegin(); e != rank.rend(); ++e)
            if (auto& c = cool[size_t(e->layer)]; resident[size_t(e->layer)][size_t(e->expert)] && c.size() < 96) c.push_back(e->expert);
        size_t stand_ins = 0, over = 0;
        for (int l = 0; l < NL; ++l)
            for (int e = 0, k = 0; e < NEXP; ++e) {
                const size_t at = size_t(l) * NEXP + size_t(e);
                const bool here = resident[size_t(l)][size_t(e)] != 0;
                over += here && !on[at];
                if (here || !on[at]) continue;
                const auto& c = cool[size_t(l)];
                if (c.empty()) throw std::runtime_error("FNX_DS41_CEILING: layer " + std::to_string(l) + " has no expert on the cards to stand in");
                of_[at] = c[size_t(k++) % c.size()], ++stand_ins;
            }
        mode_ = Mode::stand_in;
        said_ += ", " + std::to_string(stand_ins) + " cold experts count as on the cards" + (setting == "all" || setting == "none" ? std::string() : ", " + std::to_string(over) + " residents would not be there");
    }
    Mode mode() const { return mode_; }
    const std::string& said() const { return said_; }
    // the resident the cards compute in expert e's place; -1: none
    int resident_for(int layer, int e) const { return of_[size_t(layer) * NEXP + size_t(e)].load(std::memory_order_relaxed); }

    // CpuPool::run for a request
    uint32_t run(cpu::CpuPool& pool, const cpu::Batch& b, cpu::CpuPool::Last* dispatch) {
        std::lock_guard<std::mutex> lock(m_);
        if (mode_ == Mode::off) return pool.run(b, dispatch);
        std::array<std::vector<std::pair<int, float>>, cpu::MB_ROWS> picks;   // by row: its experts and their weights
        for (int i = 0; i < b.nent; ++i)
            for (int k = 0; k < b.ent[i].n; ++k) picks[b.ent[i].row[k]].push_back({b.ent[i].expert, b.ent[i].w[k]});
        const size_t n = size_t(pool.arena().shape().n_out), parts = size_t(pool.parts());
        const auto key = [&](int t) {
            auto& p = picks[size_t(t)];
            std::sort(p.begin(), p.end());
            return key_of(b.layer, static_cast<const uint8_t*>(b.xq) + size_t(t) * b.xq_row, b.xq_row, p);
        };
        count_.entries += uint64_t(b.nent);
        if (mode_ == Mode::record) {
            const uint32_t mask = pool.run(b, dispatch);
            count_.computed += uint64_t(b.nent);
            for (int t = 0; t < b.nrows; ++t) {
                if (picks[size_t(t)].empty() || !(mask >> t & 1)) continue;
                const auto [at, fresh] = kept_.try_emplace(key(t), nullptr);
                if (!fresh) continue;
                float* to = room(parts * n);
                if (!to) { kept_.erase(at); continue; }
                for (size_t q = 0; q < parts; ++q) std::memcpy(to + q * n, b.out[q] + size_t(t) * b.out_stride, n * sizeof(float));
                at->second = to;
            }
            return mask;
        }
        ent_.clear(), slot_.clear();
        for (int i = 0; i < b.nent; ++i)
            if (resident_for(b.layer, b.ent[i].expert) < 0) ent_.push_back(b.ent[i]), slot_.push_back(b.slot[i]);
        if (dispatch) *dispatch = {};
        if (!ent_.empty()) {
            scratch_.resize(parts * cpu::MB_ROWS * b.out_stride);
            cpu::Batch r = b;
            r.ent = ent_.data(), r.slot = slot_.data(), r.nent = int(ent_.size());
            for (size_t q = 0; q < parts; ++q) r.out[q] = scratch_.data() + q * cpu::MB_ROWS * b.out_stride;
            pool.run(r, dispatch);
            count_.computed += ent_.size();
        }
        uint32_t mask = 0;
        std::array<const float*, cpu::MB_ROWS> from{};
        for (int t = 0; t < b.nrows; ++t) {
            if (picks[size_t(t)].empty()) continue;
            const auto at = kept_.find(key(t));
            if (at == kept_.end()) {
                ++count_.missed;
                return pool.run(b);
            }
            from[size_t(t)] = at->second, mask |= 1u << t;
        }
        for (size_t q = 0; q < parts; ++q)
            for (int t = 0; t < b.nrows; ++t)
                if (mask >> t & 1) std::memcpy(b.out[q] + size_t(t) * b.out_stride, from[size_t(t)] + q * n, n * sizeof(float));
        count_.answered += uint64_t(__builtin_popcount(mask));
        return mask;
    }
    std::string report() const {
        std::lock_guard<std::mutex> lock(m_);
        std::ostringstream o;
        o << "ds41_ceiling_v1 mode=" << (mode_ == Mode::off ? "off" : mode_ == Mode::record ? "record" : "stand_in") << " experts_asked=" << count_.entries << " computed=" << count_.computed
          << " rows_answered=" << count_.answered << " requests_missed=" << count_.missed << " rows_kept=" << kept_.size() << " kept_mib=" << (bytes_ >> 20);
        return o.str();
    }

private:
    struct Key {
        uint64_t a, b;
        bool operator==(const Key& o) const { return a == o.a && b == o.b; }
    };
    struct Hash {
        size_t operator()(const Key& k) const { return size_t(k.a); }
    };
    struct Count {
        uint64_t entries = 0, computed = 0, answered = 0, missed = 0;
    };
    mutable std::mutex m_;
    std::atomic<Mode> mode_{Mode::off};
    const size_t most_;
    std::vector<std::atomic<int>> of_;   // [NL * NEXP] (the service's thread asks while nothing runs, too)
    std::string said_ = "ds41 ceiling: off";
    Count count_;                        // since begin()
    std::unordered_map<Key, const float*, Hash> kept_;
    std::vector<std::unique_ptr<float[]>> chunk_;
    size_t left_ = 0, bytes_ = 0;
    std::vector<cpu::MbEnt> ent_;
    std::vector<int> slot_;
    std::vector<float> scratch_;

    float* room(size_t n) {
        constexpr size_t CHUNK = size_t(16) << 20;   // floats
        if (left_ < n) {
            if (bytes_ + CHUNK * sizeof(float) > most_) return nullptr;
            chunk_.emplace_back(new float[std::max(CHUNK, n)]);
            left_ = std::max(CHUNK, n), bytes_ += left_ * sizeof(float);
            size_ = left_;
        }
        float* p = chunk_.back().get() + (size_ - left_);
        left_ -= n;
        return p;
    }
    size_t size_ = 0;   // of the last chunk
    // A row's answer follows from the layer, its int8 values and scales, and its cold experts with their weights: two sums of 64 bits over all of them.
    static Key key_of(int layer, const uint8_t* row, size_t bytes, const std::vector<std::pair<int, float>>& picks) {
        Key k{0x9e3779b97f4a7c15ull + uint64_t(layer), 0xc2b2ae3d27d4eb4full ^ uint64_t(layer)};
        const auto in = [&](uint64_t w) {
            k.a = (k.a ^ w) * 0xff51afd7ed558ccdull, k.a ^= k.a >> 32;
            k.b = (k.b + w) * 0xc4ceb9fe1a85ec53ull, k.b ^= k.b >> 29;
        };
        uint64_t w;
        size_t i = 0;
        for (; i + 8 <= bytes; i += 8) std::memcpy(&w, row + i, 8), in(w);
        if (i < bytes) w = 0, std::memcpy(&w, row + i, bytes - i), in(w);
        for (const auto& [e, x] : picks) {
            uint32_t bits;
            std::memcpy(&bits, &x, 4);
            in(uint64_t(uint32_t(e)) << 32 | bits);
        }
        return k;
    }
    static std::vector<char> by_order(const std::string& path, const std::vector<StagePlan>& stages, const std::vector<std::vector<char>>& resident) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("FNX_DS41_CEILING: off, record, all, none or a file, not '" + path + "'");
        std::vector<char> on(size_t(NL) * NEXP), seen(size_t(NL) * NEXP);
        std::vector<double> left;
        for (const auto& st : stages) {
            double n = 0;
            for (int l = st.lo; l < st.hi; ++l) n += double(std::count_if(resident[size_t(l)].begin(), resident[size_t(l)].end(), [](char c) { return c != 0; }));
            left.push_back(n * double(EXPERT_BYTES));
        }
        int l, e;
        double bytes;
        size_t lines = 0;
        for (; in >> l >> e >> bytes; ++lines) {
            if (l < 0 || l >= NL || e < 0 || e >= NEXP || !(bytes > 0) || seen[size_t(l) * NEXP + size_t(e)]++) throw std::runtime_error("FNX_DS41_CEILING: " + path + ": line " + std::to_string(lines + 1));
            for (size_t s = 0; s < stages.size(); ++s)
                if (l >= stages[s].lo && l < stages[s].hi && bytes <= left[s]) left[s] -= bytes, on[size_t(l) * NEXP + size_t(e)] = 1;
        }
        if (!in.eof() || lines != size_t(NL) * NEXP) throw std::runtime_error("FNX_DS41_CEILING: " + path + ": " + std::to_string(lines) + " lines, not one for every expert");
        return on;
    }
};

}  // namespace fnx::ds41
