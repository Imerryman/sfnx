// The expert tier's host policy (src/expert_tier.hpp): placement by smoothed route share per byte, heat admission.
#include "expert_tier.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "env.hpp"

namespace fnx::tier {

namespace {
double smoothed(const PlaceLayer& L, double total, int e, double s) {
    const int n = (int) L.count.size();
    const double share = total > 0 ? L.count[(size_t) e] / total : 1.0 / n;
    return (1.0 - s) * share + s / n;
}
double total_of(const PlaceLayer& L, size_t i) {
    double t = 0;
    for (double c : L.count) {
        if (!(c >= 0) || !std::isfinite(c)) throw std::runtime_error("tier::place: layer " + std::to_string(i) + " has a count that is not a finite number >= 0");
        t += c;
    }
    return t;
}
}  // namespace

double price(const PlaceLayer& L, int e, const PlaceOpts& o) {
    if (e < 0 || e >= (int) L.count.size()) throw std::runtime_error("tier::price: no expert " + std::to_string(e));
    return smoothed(L, total_of(L, 0), e, o.smooth) / L.bytes;
}

std::vector<std::vector<char>> place(const std::vector<PlaceLayer>& layers, double budget, const PlaceOpts& o) {
    if (!(o.smooth >= 0 && o.smooth <= 1)) throw std::runtime_error("tier::place: smoothing outside 0..1");
    if (!(budget >= 0) || !std::isfinite(budget)) throw std::runtime_error("tier::place: the budget is not a finite number >= 0");
    struct It {
        double price, count;
        int layer, e;
    };
    std::vector<It> all;
    std::vector<std::vector<char>> keep(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        const PlaceLayer& L = layers[i];
        keep[i].assign(L.count.size(), 0);
        if (L.count.empty()) continue;
        if (!(L.bytes > 0) || !std::isfinite(L.bytes)) throw std::runtime_error("tier::place: layer " + std::to_string(i) + "'s expert bytes are not > 0");
        const double t = total_of(L, i);
        for (int e = 0; e < (int) L.count.size(); ++e) all.push_back({smoothed(L, t, e, o.smooth) / L.bytes, L.count[(size_t) e], (int) i, e});
    }
    std::sort(all.begin(), all.end(), [](const It& a, const It& b) {
        if (a.price != b.price) return a.price > b.price;
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.count != b.count) return a.count > b.count;
        return a.e < b.e;
    });
    double used = 0;
    for (const It& it : all) {
        const double b = layers[(size_t) it.layer].bytes;
        if (used + b > budget) continue;   // a smaller expert of another layer may still fit
        keep[(size_t) it.layer][(size_t) it.e] = 1;
        used += b;
    }
    return keep;
}

double coverage(const std::vector<double>& count, const std::vector<char>& keep) {
    if (count.size() != keep.size()) throw std::runtime_error("tier::coverage: counts and keep differ in length");
    double t = 0, k = 0;
    for (size_t e = 0; e < count.size(); ++e) {
        t += count[e];
        if (keep[e]) k += count[e];
    }
    return t > 0 ? k / t : 0.0;
}

std::vector<uint32_t> read_profile(const std::string& path, int nl, int nexp) {
    std::vector<uint32_t> v((size_t) 2 * nl * nexp);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    const bool ok = f && std::fread(v.data(), sizeof(uint32_t), v.size(), f) == v.size() && std::fgetc(f) == EOF;
    if (f) std::fclose(f);
    if (!ok)
        throw std::runtime_error("route profile " + path + ": not " + std::to_string(v.size()) + " tallies ([decode | prompt][" + std::to_string(nl) +
                                 "][" + std::to_string(nexp) + "] u32, FNX_ROUTE_COUNT's)");
    return v;
}

HeatOpts HeatOpts::from_env() {
    HeatOpts o;
    o.decay = env_num("FNX_TIER_DECAY", o.decay);
    o.decay_rows = (int) env_int("FNX_TIER_DECAY_ROWS", o.decay_rows);
    o.margin = env_num("FNX_TIER_MARGIN", o.margin);
    o.plus = env_num("FNX_TIER_PLUS", o.plus);
    o.inflight = (int) env_int("FNX_TIER_INFLIGHT", o.inflight);
    if (!(o.decay > 0 && o.decay <= 1)) throw std::runtime_error("FNX_TIER_DECAY: want a factor in (0, 1]");
    if (o.decay_rows < 1) throw std::runtime_error("FNX_TIER_DECAY_ROWS: want rows >= 1");
    if (!(o.margin >= 1)) throw std::runtime_error("FNX_TIER_MARGIN: want 1 or more");
    if (!(o.plus >= 0)) throw std::runtime_error("FNX_TIER_PLUS: want 0 or more");
    if (o.inflight < 0 || o.inflight > 64) throw std::runtime_error("FNX_TIER_INFLIGHT: want 0 (no swaps) to 64");
    return o;
}

Admission::Admission(std::vector<std::vector<char>> resident, const HeatOpts& o) : o_(o), res_(std::move(resident)) {
    nl_ = (int) res_.size();
    nexp_ = nl_ ? (int) res_[0].size() : 0;
    for (const auto& r : res_)
        if ((int) r.size() != nexp_) throw std::runtime_error("tier::Admission: layers with different expert counts");
    heat_.assign((size_t) nl_ * nexp_, 0.f);
    last_.assign((size_t) nl_ * nexp_, 0u);
    layer_busy_.assign((size_t) nl_, 0);
    swappable_.assign((size_t) nl_, 0);
    for (int l = 0; l < nl_; ++l) {
        const auto& r = res_[(size_t) l];
        const int in = (int) std::count(r.begin(), r.end(), 1);
        swappable_[(size_t) l] = in > 0 && in < nexp_;
    }
}

void Admission::window(const uint32_t* cnt, int rows) {
    const size_t n = (size_t) nl_ * nexp_;
    for (size_t i = 0; i < n; ++i) heat_[i] += (float) cnt[i];
    std::copy(cnt, cnt + n, last_.begin());
    rows_ += std::max(rows, 0);
    while (rows_ >= o_.decay_rows) {
        rows_ -= o_.decay_rows;
        for (float& h : heat_) h *= (float) o_.decay;
    }
}

std::vector<Swap> Admission::tick() {
    std::vector<Swap> out;
    tick(out);
    return out;
}

void Admission::tick(std::vector<Swap>& out) {
    out.clear();
    if (nl_ == 0) return;
    for (int k = 0; k < nl_ && inflight_ < o_.inflight; ++k) {
        const int l = (next_ + k) % nl_;
        if (!swappable_[(size_t) l] || layer_busy_[(size_t) l]) continue;
        const auto& r = res_[(size_t) l];
        const float* h = &heat_[(size_t) l * nexp_];
        const uint32_t* used = &last_[(size_t) l * nexp_];
        int in = -1, out_e = -1;
        float hin = -1.f, hout = std::numeric_limits<float>::infinity();
        for (int e = 0; e < nexp_; ++e) {
            if (!r[(size_t) e] && used[e] && h[e] > hin) in = e, hin = h[e];
            if (r[(size_t) e] && h[e] < hout) out_e = e, hout = h[e];
        }
        if (in < 0 || out_e < 0 || !((double) hin > o_.margin * hout + o_.plus)) continue;
        out.push_back({l, in, out_e});
        layer_busy_[(size_t) l] = 1;
        ++inflight_;
        ++started;
    }
    next_ = (next_ + 1) % nl_;
}

void Admission::finish(const Swap& s) {
    if (s.layer < 0 || s.layer >= nl_ || !layer_busy_[(size_t) s.layer]) throw std::runtime_error("tier::Admission::finish: no such swap in flight");
    res_[(size_t) s.layer][(size_t) s.in] = 1;
    res_[(size_t) s.layer][(size_t) s.out] = 0;
    layer_busy_[(size_t) s.layer] = 0;
    --inflight_;
    ++finished;
}

void Admission::cancel(const Swap& s) {
    if (s.layer < 0 || s.layer >= nl_ || !layer_busy_[(size_t) s.layer]) throw std::runtime_error("tier::Admission::cancel: no such swap in flight");
    layer_busy_[(size_t) s.layer] = 0;
    --inflight_;
    ++cancelled;
}

}  // namespace fnx::tier
