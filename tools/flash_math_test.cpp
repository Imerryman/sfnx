// Flash's router and GDP decay (src/nano_math.hpp) against llama.cpp's operators for them, as src/models/nemochonk.cpp and build_moe_ffn at
// 3ea58b12 chain them, on the CPU: the same ten experts in the same order, their weights, and the decays. Random rows, and rows made to
// hit what random ones do not: a pick the bias alone decides, equal sums, scores near 0 and 1, exponents at and past the floor.
//   make -f flash.mk GGML=path/to/llama.cpp GGML_LIB=its/built/libraries bin/flash_math_test && bin/flash_math_test
#include "../src/nano_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

using namespace fnx::nano;
static_assert(LOGIT_BIAS && DECAY_MIN == -20.0f, "build with FNX_FLASH=1 (flash.mk)");

namespace {

int fails = 0;
void failed(const char* what, int row, double got, double want) {
    if (++fails <= 20) std::printf("FAIL: %s, row %d: %.9g, llama.cpp %.9g\n", what, row, got, want);
}
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct Graph {
    std::vector<uint8_t> mem = std::vector<uint8_t>((size_t) 256 << 20);
    ggml_context* c = ggml_init({mem.size(), mem.data(), false});
    ~Graph() { ggml_free(c); }
    ggml_tensor* put(const std::vector<float>& v, int64_t n0, int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(c, GGML_TYPE_F32, n0, n1);
        std::memcpy(t->data, v.data(), v.size() * 4);
        return t;
    }
    void run(std::initializer_list<ggml_tensor*> outs) {
        ggml_cgraph* g = ggml_new_graph(c);
        for (ggml_tensor* t : outs) ggml_build_forward_expand(g, t);
        if (ggml_graph_compute_with_ctx(c, g, 2) != GGML_STATUS_SUCCESS) throw std::runtime_error("ggml_graph_compute failed");
    }
};

void router(std::mt19937& rng) {
    constexpr int T = 400;
    constexpr float SCALE = 3.16f;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> lg((size_t) T * NEXP), bias(NEXP);
    for (float& b : bias) b = 0.7f * nd(rng);
    for (int t = 0; t < T; ++t)
        for (int e = 0; e < NEXP; ++e) {
            float x = 2.0f * nd(rng) - 2.0f;
            if (t % 5 == 1) x = -30.0f + 3.0f * nd(rng);                  // every score near 0: the weights' sum is tiny
            if (t % 5 == 2) x = 12.0f + 4.0f * nd(rng);                   // near 1: score space could not tell them apart
            if (t % 5 == 3) x = 0.5f - bias[(size_t) e] * (e % 7 != 0);   // the sums nearly all equal: the bias decides
            lg[(size_t) t * NEXP + e] = x;
        }
    Graph g;
    ggml_tensor *l = g.put(lg, NEXP, T), *b = g.put(bias, NEXP, 1);
    ggml_tensor* probs = ggml_sigmoid(g.c, l);
    ggml_tensor* top = ggml_argsort_top_k(g.c, ggml_add(g.c, l, b), TOPK);
    ggml_tensor* w = ggml_get_rows(g.c, ggml_reshape_3d(g.c, probs, 1, NEXP, T), top);
    w = ggml_reshape_2d(g.c, w, TOPK, T);
    w = ggml_scale(g.c, ggml_div(g.c, w, ggml_clamp(g.c, ggml_sum_rows(g.c, w), 6.103515625e-5f, INFINITY)), SCALE);
    ggml_tensor* ids = ggml_cont(g.c, top);
    g.run({ids, w});
    int moved = 0;
    for (int t = 0; t < T; ++t) {
        const float* x = &lg[(size_t) t * NEXP];
        std::vector<float> sel(NEXP), in_scores(NEXP);
        for (int e = 0; e < NEXP; ++e) {
            sel[(size_t) e] = select_score(x[e], sigmoid(x[e]), bias[(size_t) e]);
            in_scores[(size_t) e] = sigmoid(x[e]) + bias[(size_t) e];
        }
        const auto order = [](const std::vector<float>& v) {
            std::vector<int> o(NEXP);
            for (int e = 0; e < NEXP; ++e) o[(size_t) e] = e;
            std::stable_sort(o.begin(), o.end(), [&](int a, int c) { return v[(size_t) a] > v[(size_t) c]; });   // the kernel's: lower index on a tie
            o.resize(TOPK);
            return o;
        };
        const std::vector<int> mine = order(sel);
        std::vector<int> as_nano = order(in_scores), sorted = mine;
        std::sort(as_nano.begin(), as_nano.end()), std::sort(sorted.begin(), sorted.end());
        moved += as_nano != sorted;
        const int* want = (const int*) ids->data + (size_t) t * TOPK;
        // equal sums may come in either order from ggml's sort: compare the sums, then the weights of the same expert
        float sum = 0;
        for (int e : mine) sum += sigmoid(x[e]);
        for (int k = 0; k < TOPK; ++k) {
            if (sel[(size_t) mine[(size_t) k]] != sel[(size_t) want[k]]) failed("the router's pick", t, mine[(size_t) k], want[k]);
            const float ww = ((const float*) w->data)[(size_t) t * TOPK + k], mw = sigmoid(x[want[k]]) / std::max(sum, 6.103515625e-5f) * SCALE;
            if (mine[(size_t) k] == want[k] && std::fabs(mw - ww) > 2e-6f * std::max(1.0f, std::fabs(ww))) failed("an expert's weight", t, mw, ww);
        }
    }
    if (moved < T / 4) failed("rows where Nano's rule would pick others (the test must tell the two apart)", moved, moved, T / 4);
}

void decay(std::mt19937& rng) {
    constexpr int T = 4000;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> al((size_t) T * GH), dt(GH), a(GH);
    for (float& v : dt) v = nd(rng);
    for (int h = 0; h < GH; ++h) a[(size_t) h] = h == 0 ? 0.0f : -0.01f * std::exp(0.15f * (float) h);
    for (size_t i = 0; i < al.size(); ++i) al[i] = 4.0f * nd(rng) + (i % 11 == 0 ? 60.0f : 0.0f);   // large ones pass the floor
    Graph g;
    ggml_tensor* e = ggml_mul(g.c, ggml_softplus(g.c, ggml_add(g.c, g.put(al, GH, T), g.put(dt, GH, 1))), g.put(a, GH, 1));
    e = ggml_exp(g.c, ggml_clamp(g.c, e, DECAY_MIN, 0.0f));
    g.run({e});
    int floored = 0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < GH; ++h) {
            const float x = al[(size_t) t * GH + h] + dt[(size_t) h];
            const float sp = x > 20.0f ? x : std::log1p(std::exp(x));   // as the kernel has it
            const float g1 = decay_exponent(sp, a[(size_t) h]), mine = std::exp(g1), want = ((const float*) e->data)[(size_t) t * GH + h];
            floored += g1 == DECAY_MIN;
            if (std::fabs(mine - want) > 5e-6f * std::max(1e-3f, want)) failed("a decay", t, mine, want);   // an exponent of 20 carries 1e-6
        }
    if (floored < 100) failed("decays at the floor (the test must reach it)", floored, floored, 100);
    if (decay_exponent(1e9f, -1.0f) != DECAY_MIN || decay_exponent(1.0f, -3.0f) != -3.0f || decay_exponent(1.0f, 2.0f) != 0.0f) failed("the bounds", 0, 0, 0);
}

}  // namespace

int main() {
    std::mt19937 rng(20261222);
    router(rng);
    decay(rng);
    if (fails) return std::printf("flash_math_test: %d failed\n", fails), 1;
    std::printf("flash_math_test: ok\n");
    return 0;
}
