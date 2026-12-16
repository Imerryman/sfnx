// Host-only check of the UD-IQ4_XS decoders (src/xs_units.hpp: the prompt path's MoE tiles, its Q6_K dense matrices,
// decode's T_Q2_0S dot; src/quant_host.hpp: the loader's Q2_0 repack and host dequantization, which the token
// embedding's IQ4_XS rows share) on a model's own blocks: every IQ3_XXS, IQ2_S, IQ4_XS, IQ4_NL, Q5_0, Q2_0 and Q6_K
// tensor, on rows spread through it, against ggml's own dequantize_row_* (its CPU library), bit for bit in f32, so the
// f16 the tiles round each value to is the f16 llama.cpp's dequantization to f16 makes. Q2_0 rows go through the
// loader's repack (q2s_block) at every 32-column unit, as a card's FF slice cuts them; the T_Q2_0S dot's integer sum is
// checked against the codes read straight from the Q2_0 block, on random q8_1 quants. What it can't reach: the device
// load path (16-bit loads from VRAM, the tables' device copies) and vec_dot itself, which is ggml's code.
// make bin/xs_check && bin/xs_check MODEL.gguf [ROWS]   (ROWS per tensor, default 64; the first shard of a split model)
#include "../src/gguf.hpp"
#include "../src/quant_host.hpp"
#include "../src/xs_units.hpp"

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace fnx;

const IqTabs& tabs() {
    static const IqTabs t{iq3xxs_grid, iq2s_grid, ksigns_iq2xs, kvalues_iq4nl};
    return t;
}

// the 32 values of unit u (32 columns from 32 u) of a row, by xs_units.hpp's decoder for the type (Q2_0: repacked)
template <class U>
void unit_of(const uint8_t* row, int qk, int bytes, int u, float* x) {
    U v;
    if (qk == 32) xs_load(v, row + (size_t) u * bytes, 0);
    else xs_load(v, row + (size_t) (u * 32 / qk) * bytes, (u * 32 % qk) / 32);
    xs_decode(v, tabs(), x);
}
void units(uint32_t type, const uint8_t* row, int u, float* x) {
    switch (type) {
        case T_IQ3_XXS: unit_of<XIq3xxs>(row, 256, 98, u, x); break;
        case T_IQ2_S: unit_of<XIq2s>(row, 256, 82, u, x); break;
        case T_IQ4_XS: unit_of<XIq4xs>(row, 256, 136, u, x); break;
        case T_IQ4_NL: unit_of<XIq4nl>(row, 32, 18, u, x); break;
        case T_Q5_0: unit_of<XQ50>(row, 32, 22, u, x); break;
        case T_Q2_0: {
            uint8_t blk[Q2S_BLOCK_BYTES];
            q2s_block(row + (size_t) (u / 2) * 18, u % 2, blk);
            unit_of<XQ2s>(blk, 32, Q2S_BLOCK_BYTES, 0, x);
            break;
        }
        case T_Q6_K:
            for (int j = 0; j < 32; ++j) x[j] = xs_q6k_value(row + (size_t) (u / 8) * 210, (u % 8) * 32 + j);
            break;
        default: throw std::runtime_error("units: type " + std::to_string(type));
    }
}
ggml_type gtype(uint32_t t) {
    switch (t) {
        case T_IQ3_XXS: return GGML_TYPE_IQ3_XXS;
        case T_IQ2_S: return GGML_TYPE_IQ2_S;
        case T_IQ4_XS: return GGML_TYPE_IQ4_XS;
        case T_IQ4_NL: return GGML_TYPE_IQ4_NL;
        case T_Q5_0: return GGML_TYPE_Q5_0;
        case T_Q2_0: return GGML_TYPE_Q2_0;
        case T_Q6_K: return GGML_TYPE_Q6_K;
    }
    return GGML_TYPE_COUNT;
}
bool host_dequant(uint32_t t) { return t == T_IQ4_XS || t == T_IQ4_NL || t == T_Q5_0 || t == T_Q2_0 || t == T_Q6_K; }

struct Tally {
    long long rows = 0, values = 0, bad_unit = 0, bad_host = 0, dots = 0, bad_dot = 0;
    int tensors = 0, bad_tensors = 0;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [ROWS]\n", argv[0]);
        return 2;
    }
    const int want = argc == 3 ? std::atoi(argv[2]) : 64;
    if (want < 1) {
        std::fprintf(stderr, "xs_check: ROWS must be at least 1\n");
        return 2;
    }
    try {
        const Gguf g(argv[1]);
        std::map<uint32_t, Tally> by;
        std::mt19937 rng(12345);
        std::uniform_int_distribution<int> q8(-127, 127);
        for (const auto& kv : g.tensors()) {
            const Tensor& t = kv.second;
            const ggml_type gt = gtype(t.type);
            if (gt == GGML_TYPE_COUNT) continue;
            const auto* tr = ggml_get_type_traits(gt);
            if (!tr || !tr->to_float) throw std::runtime_error("ggml has no to_float for " + t.name);
            if (t.ne[0] % 32) throw std::runtime_error(t.name + ": rows not whole 32-value units");
            Tally& ty = by[t.type];
            const int64_t nrows = t.nrows(), step = nrows > want ? nrows / want : 1;
            std::vector<float> ref((size_t) t.ne[0]);
            bool bad = false;
            for (int64_t r = 0; r < nrows; r = r + step < nrows || r == nrows - 1 ? r + step : nrows - 1) {
                const uint8_t* row = t.data + (size_t) r * t.row_bytes();
                tr->to_float(row, ref.data(), t.ne[0]);
                for (int u = 0; u < (int) (t.ne[0] / 32); ++u) {
                    float x[32];
                    units(t.type, row, u, x);
                    if (std::memcmp(x, &ref[(size_t) u * 32], sizeof x) != 0) {
                        for (int j = 0; j < 32; ++j)
                            if (std::memcmp(&x[j], &ref[(size_t) u * 32 + j], 4) != 0) {
                                if (!bad)
                                    std::fprintf(stderr, "%s row %lld value %d: unit decoder %.9g, ggml %.9g\n", t.name.c_str(), (long long) r,
                                                 u * 32 + j, x[j], ref[(size_t) u * 32 + j]);
                                break;
                            }
                        ++ty.bad_unit;
                        bad = true;
                    }
                    if (t.type == T_Q2_0) {   // the dot's integer sum on this unit, by the codes in the Q2_0 block itself
                        const uint8_t* src = row + (size_t) (u / 2) * 18;
                        uint8_t blk[Q2S_BLOCK_BYTES];
                        q2s_block(src, u % 2, blk);
                        int8_t a[32];
                        int want_sum = 0;
                        for (int j = 0; j < 32; ++j) {
                            a[j] = (int8_t) q8(rng);
                            const int jj = 32 * (u % 2) + j, c = (src[2 + jj / 4] >> (2 * (jj % 4))) & 3;
                            want_sum += a[j] * (c - 1);
                        }
                        int ai[8];
                        uint16_t codes[4];
                        std::memcpy(ai, a, 32);
                        std::memcpy(codes, blk + 2, 8);
                        ++ty.dots;
                        if (xs_q2s_sumi(codes, ai) != want_sum) {
                            if (!bad) std::fprintf(stderr, "%s row %lld unit %d: T_Q2_0S dot sum wrong\n", t.name.c_str(), (long long) r, u);
                            ++ty.bad_dot;
                            bad = true;
                        }
                    }
                }
                if (host_dequant(t.type)) {
                    Tensor one = t;
                    one.ne[1] = one.ne[2] = one.ne[3] = 1;
                    one.data = row;
                    one.nbytes = t.row_bytes();
                    const std::vector<float> h = dequant(one);
                    if (std::memcmp(h.data(), ref.data(), ref.size() * 4) != 0) {
                        if (!bad) std::fprintf(stderr, "%s row %lld: quant_host dequant differs from ggml\n", t.name.c_str(), (long long) r);
                        ++ty.bad_host;
                        bad = true;
                    }
                }
                ++ty.rows;
                ty.values += t.ne[0];
                if (r == nrows - 1) break;
            }
            ++ty.tensors;
            if (bad) ++ty.bad_tensors;
        }
        int failed = 0;
        for (const auto& [type, ty] : by) {
            std::printf("%-8s %4d tensors %8lld rows %11lld values: unit decoder %s, host dequant %s%s\n", type_name(type).c_str(), ty.tensors,
                        ty.rows, ty.values, ty.bad_unit ? ("FAIL (" + std::to_string(ty.bad_unit) + " units)").c_str() : "exact",
                        !host_dequant(type) ? "n/a" : ty.bad_host ? ("FAIL (" + std::to_string(ty.bad_host) + " rows)").c_str() : "exact",
                        type == T_Q2_0 ? (", T_Q2_0S dot sums " + std::string(ty.bad_dot ? "FAIL" : "exact") + " (" + std::to_string(ty.dots) + ")").c_str()
                                       : "");
            failed += ty.bad_tensors;
        }
        if (by.empty()) {
            std::fprintf(stderr, "xs_check: no tensor of the checked types\n");
            return 1;
        }
        std::printf("%s\n", failed ? "FAIL" : "PASS");
        return failed ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xs_check: %s\n", e.what());
        return 1;
    }
}
