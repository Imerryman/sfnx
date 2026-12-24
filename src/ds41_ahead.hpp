// What the CPU pool reads ahead while two stages take turns on it (FNX_DS41_WARM_BOTH=1; round two's R13).
//
// Each stage guesses which cold experts its next layer will ask for, and the pool reads them into the CPUs' caches while it has nothing to compute. It has room for one such list. So where the other stage's request, or its guess,
// comes first, what was not read yet of this stage's is forgotten, though its own request is still to come. Here a stage's guess is kept, with how far it has been read, until its request is there, or a later one of the same
// window, or a millisecond has passed. Whenever the pool has nothing to compute, the next list is made of both: each stage's best expert that is not read yet, the older guess's before the other's, and then the rest by rank,
// `most` experts' worth to read at the most, as without this. Nobody waits for a guess, nobody is woken for one, and what is read is only the arena: no result depends on it.
//
// The service's thread alone (ds41_tier.cu). Plain C++, no clock of its own: tools/ds41_contract_test.cpp plays the pool.
#pragma once
#include "env.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
namespace fnx::ds41 {
inline bool warm_both_option() {
    const auto v = env_int("FNX_DS41_WARM_BOTH", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_WARM_BOTH: 0 or 1");
    if (v && env_int("FNX_DS41_WARM", 0) < 1) throw std::runtime_error("FNX_DS41_WARM_BOTH=1 needs FNX_DS41_WARM: there is nothing to read ahead without it");
    return v == 1;
}
class Ahead {
public:
    static constexpr int MOST = 8, PARTS = 4, STAGES = 2;
    static constexpr double OLD_US = 1000;
    using Pieces = std::array<uint64_t, PARTS>;
    struct List {                    // for CpuPool::warm: experts in the order in which they are read
        int n = 0, layer[MOST] = {}, expert[MOST] = {};
        Pieces begin{}, upto{};      // pieces of each part, counted from the first expert's first one: where to begin (that expert may be read in part already), and where to stop
    };
    Ahead() = default;
    // one: the pieces an expert has in each part
    Ahead(int parts, const Pieces& one) : parts_(parts), one_(one) {
        if (parts < 1 || parts > PARTS) throw std::logic_error("ds41 read ahead: one to four parts");
        for (int p = 0; p < parts; ++p) if (!one[size_t(p)]) throw std::logic_error("ds41 read ahead: a part without pieces");
    }
    // Stage s is about to ask for these experts of a layer, the likeliest first, by request seq (window * 64 + layer). False: too late, or the stage has another request before that one
    bool guess(int s, uint32_t seq, int layer, const int* expert, int n, double now_us) {
        Guess& g = stage_[size_t(s)];
        if (n < 1 || late(s, seq)) return false;
        if (open(g, now_us) && g.seq / 64 != seq / 64 && seq > g.seq) return false;   // (the next window's first layer: this window's comes before it)
        ++heard_;
        Guess was = g;
        g = {}, g.seq = seq, g.layer = layer, g.n = std::min(n, MOST), g.since = now_us;
        for (int i = 0; i < g.n; ++i) {
            g.expert[i] = expert[i];
            for (int j = 0; was.seq == seq && j < was.n; ++j)   // (the same request, by a better guesser: what is read is read)
                if (was.expert[j] == expert[i]) g.done[i] = was.done[j];
        }
        return true;
    }
    // Stage s's request seq is answered: nothing that was guessed for it, or for one before it, is worth anything now
    void served(int s, uint32_t seq) {
        served_[size_t(s)] = seq, any_[size_t(s)] = true;
        if (stage_[size_t(s)].seq <= seq) stage_[size_t(s)] = {};
    }
    bool out() const { return out_.n > 0; }
    uint32_t heard() const { return heard_; }   // goes up with every guess that is taken
    // How far the list that is out has got, in pieces of each part from its first expert's first one. Before another is asked for, and once a run has taken it back
    void progress(const Pieces& at) {
        for (int k = 0; k < out_.n; ++k) {
            Guess& g = stage_[size_t(whose_[k].stage)];
            if (g.seq != whose_[k].seq || !g.n) continue;
            for (int p = 0; p < parts_; ++p) {
                const uint64_t from = uint64_t(k) * one_[size_t(p)];
                const uint64_t got = at[size_t(p)] > from ? std::min(at[size_t(p)] - from, one_[size_t(p)]) : 0;
                auto& d = g.done[whose_[k].rank][size_t(p)];
                d = std::max(d, got);
            }
        }
    }
    void taken_back() { out_ = {}; }
    // The list to read now; wanted(layer, expert): whether that one is in RAM alone. False: nothing is left
    template <class Wanted>
    bool next(double now_us, int most, const Wanted& wanted, List& list) {
        out_ = {};
        for (auto& g : stage_) if (g.n && !open(g, now_us)) g = {};
        const int a = stage_[1].n && (!stage_[0].n || stage_[1].since < stage_[0].since);   // the older one's stage
        bool in[STAGES][MOST] = {};
        double left = most;
        const auto put = [&](int s, int i) {
            const Guess& g = stage_[size_t(s)];
            if (i >= g.n || in[s][i] || left <= 0 || out_.n == MOST || read(g, i) || !wanted(g.layer, g.expert[i])) return false;
            in[s][i] = true, whose_[out_.n] = {s, i, g.seq};
            out_.layer[out_.n] = g.layer, out_.expert[out_.n] = g.expert[i];
            left -= out_.n ? 1.0 : unread(g, i);   // (one that is not the first is read from its beginning)
            ++out_.n;
            return true;
        };
        for (int s : {a, 1 - a})
            for (int i = 0; i < MOST && !put(s, i); ++i) {}
        for (int i = 0; i < MOST; ++i)
            for (int s : {a, 1 - a}) put(s, i);
        if (!out_.n) return false;
        const Guess& first = stage_[size_t(whose_[0].stage)];
        for (int p = 0; p < parts_; ++p) {
            const auto all = uint64_t(out_.n) * one_[size_t(p)];
            out_.begin[size_t(p)] = std::min(first.done[whose_[0].rank][size_t(p)], one_[size_t(p)]);
            out_.upto[size_t(p)] = std::min(all, out_.begin[size_t(p)] + uint64_t(most) * one_[size_t(p)]);
        }
        list = out_;
        return true;
    }
    void restart() { stage_ = {}, out_ = {}, any_ = {}; }

private:
    struct Guess {
        uint32_t seq = 0;
        int layer = 0, n = 0, expert[MOST] = {};
        Pieces done[MOST] = {};
        double since = 0;
    };
    struct Whose { int stage = 0, rank = 0; uint32_t seq = 0; };
    int parts_ = 1;
    Pieces one_{};
    std::array<Guess, STAGES> stage_{};
    std::array<uint32_t, STAGES> served_{};
    std::array<bool, STAGES> any_{};
    uint32_t heard_ = 0;
    List out_;
    Whose whose_[MOST];
    static bool open(const Guess& g, double now_us) { return g.n && now_us - g.since < OLD_US; }
    // (the last few windows' alone: when the rings are cleared the numbers begin again)
    bool late(int s, uint32_t seq) const { return any_[size_t(s)] && seq <= served_[size_t(s)] && served_[size_t(s)] - seq < 256; }
    double unread(const Guess& g, int i) const {
        double most = 0;
        for (int p = 0; p < parts_; ++p) most = std::max(most, 1.0 - double(std::min(g.done[i][size_t(p)], one_[size_t(p)])) / double(one_[size_t(p)]));
        return most;
    }
    bool read(const Guess& g, int i) const { return unread(g, i) <= 0; }
};
}  // namespace fnx::ds41
