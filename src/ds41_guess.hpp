// FNX_DS41_WARM=K: which cold experts will the next layer ask the CPU for?
//
// A cold expert costs the pool the time to read it from RAM, and RAM is idle while the cards compute the next layer's
// attention. The likeliest few are read into the CPUs' L3 in that time (CpuPool::warm). A layer's experts follow the token
// more than anything else the host can see, and a window's tokens are known when it is launched: what a token asked for in
// this layer last time, then what the last window did, then what the layer asks for most. A wrong guess costs idle
// bandwidth and nothing else.
#pragma once

#include "cpu_mailbox.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace fnx::ds41 {

class ExpertGuess {
public:
    struct Weights {
        float last = 1, token = 1, heat = 0.1f;
    };

private:
    static constexpr int KEEP = 4;   // cold experts kept a token a layer: a row picks six, about one of them cold
    static constexpr uint16_t NONE = 0xffff;
    struct Window {
        uint32_t tag = 0;
        uint64_t serial = 0;   // tags start again with an Engine, serials do not
        int rows = 0;
        std::array<int, cpu::MB_ROWS> token{};
    };
    const int layers_, experts_, vocab_;
    const Weights w_;
    // the engine's thread writes these, the service's copies one out
    std::mutex mutex_;
    std::array<Window, 4> windows_;
    uint64_t serial_ = 0;
    std::atomic<uint32_t> latest_{0};
    // the service's thread alone
    Window now_;
    uint32_t served_ = 0;
    std::vector<uint16_t> by_token_;               // [layer][token][KEEP]
    std::vector<std::vector<uint16_t>> last_;      // [layer]: the last request's
    std::vector<float> heat_, score_;              // [layer][expert]; [expert]

    bool find(uint32_t tag) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto& w = windows_[tag % windows_.size()];
        if (!tag || w.tag != tag) return false;
        if (now_.serial != w.serial) now_ = w;
        return true;
    }
    uint16_t* kept(int layer, int token) { return &by_token_[(size_t(layer) * vocab_ + token) * KEEP]; }

public:
    ExpertGuess(int layers, int experts, int vocab, Weights w)
        : layers_(layers), experts_(experts), vocab_(vocab), w_(w), by_token_(size_t(layers) * vocab * KEEP, NONE), last_(layers),
          heat_(size_t(layers) * experts), score_(experts) {
        if (layers < 1 || experts < 1 || experts >= NONE || vocab < 1) throw std::runtime_error("ds41 guess: its shape");
        for (auto& l : last_) l.reserve(size_t(experts));   // (learn() runs between two requests of the cards: it allocates nothing)
    }

    // The engine's thread, before a window's first stage is launched. tag: the window's (never 0).
    void window(uint32_t tag, const std::vector<int>& tokens) {
        if (!tag || tokens.empty() || tokens.size() > cpu::MB_ROWS) return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto& w = windows_[tag % windows_.size()];
        w.tag = tag;
        w.serial = ++serial_;
        w.rows = int(tokens.size());
        std::copy(tokens.begin(), tokens.end(), w.token.begin());
        latest_.store(tag, std::memory_order_release);
    }
    // A new Engine: its tags start again. What was learned stays.
    void restart() {
        std::lock_guard<std::mutex> lock(mutex_);
        windows_ = {};
        latest_.store(0, std::memory_order_release);
    }

    // The service's thread, all below. The window launched last, the first time this is asked after its launch; else 0.
    uint32_t fresh() {
        const uint32_t tag = latest_.load(std::memory_order_acquire);
        if (tag == served_) return 0;
        return served_ = tag;
    }
    void learn(uint32_t tag, int layer, const cpu::MbEnt* ent, int nent) {
        if (layer < 0 || layer >= layers_) return;
        auto& last = last_[layer];
        last.clear();
        float* const heat = &heat_[size_t(layer) * experts_];
        for (int e = 0; e < experts_; ++e) heat[e] *= 0.97f;
        for (int i = 0; i < nent; ++i)
            if (ent[i].expert >= 0 && ent[i].expert < experts_) last.push_back(uint16_t(ent[i].expert)), heat[ent[i].expert] += 1.f;
        if (!find(tag)) return;
        std::array<int, cpu::MB_ROWS> n{};
        for (int r = 0; r < now_.rows; ++r)
            if (now_.token[r] >= 0 && now_.token[r] < vocab_) std::fill_n(kept(layer, now_.token[r]), KEEP, NONE);
        for (int i = 0; i < nent; ++i)
            for (int k = 0; k < ent[i].n; ++k) {
                const int r = ent[i].row[k];
                if (r < now_.rows && now_.token[r] >= 0 && now_.token[r] < vocab_ && n[r] < KEEP) kept(layer, now_.token[r])[n[r]++] = uint16_t(ent[i].expert);
            }
    }
    // Up to `most` experts for a window's layer, the likeliest first, of those for which cold(expert) holds.
    template<class Cold>
    int guess(uint32_t tag, int layer, int most, int* out, Cold cold) {
        if (layer < 0 || layer >= layers_) return 0;
        const float* const heat = &heat_[size_t(layer) * experts_];
        for (int e = 0; e < experts_; ++e) score_[e] = w_.heat * heat[e];
        for (const uint16_t e : last_[layer]) score_[e] += w_.last;
        if (find(tag))
            for (int r = 0; r < now_.rows; ++r)
                if (now_.token[r] >= 0 && now_.token[r] < vocab_)
                    for (const uint16_t* e = kept(layer, now_.token[r]); e < kept(layer, now_.token[r]) + KEEP; ++e)
                        if (*e != NONE) score_[*e] += w_.token;
        int n = 0;
        while (n < most) {
            const auto best = std::max_element(score_.begin(), score_.end());
            if (!(*best > 0.05f)) break;
            const int e = int(best - score_.begin());
            *best = 0;
            if (cold(e)) out[n++] = e;
        }
        return n;
    }
};

}  // namespace fnx::ds41
