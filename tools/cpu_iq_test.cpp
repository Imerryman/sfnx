// src/cpu_iq.inc's AVX2 kernels against src/cpu_iq_ref.hpp, bit for bit, on the CPU alone: gate and up by bands of eight rows, down by runs of
// eights over a part's FF blocks, for every i-quant and 1 to 32 rows of activations; on weights of random bits and on those that go to the
// limits (d zero, denormal and the largest, scales all 0 and all 15, the grids' largest values with every product of a row of one sign, which
// fill the kernels' 16-bit sums), against activations random, all 127, all -127 and with -128 among them.
//   bin/cpu_iq_test
//   bin/cpu_iq_test --speed     nothing but the kernels' speed: cycles a step (eight rows by 32 values) of one thread with its weights in the
//                               caches, by rows of activations, MXFP4's kernels beside them; against each other only, on whatever box this is
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../src/cpu_iq_ref.hpp"
#include "../src/iq_tabs.hpp"

namespace fnx::cpu {
namespace {
#include "../src/cpu_mx.inc"
#include "../src/cpu_iq.inc"
}  // namespace

using iq::Kind;

namespace {

constexpr Kind ALL[] = {Kind::IQ2_XXS, Kind::IQ2_XS, Kind::IQ2_S, Kind::IQ3_XXS, Kind::IQ3_S};
long long checks = 0, fails = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++fails <= 30) std::printf("  FAIL %s\n", what.c_str());
}
const iqk::Grids& grids() {
    static const iqk::Grids g(iq::ggml_tabs());
    return g;
}
using Bytes = std::vector<uint8_t>;
using Rng = std::mt19937;
int below(Rng& g, int n) { return (int) (g() % (uint32_t) n); }

// ---------------------------------------------------------------- weights
// eighth c of a file's block with these grid indices, signs (bit j: value j is negative; where a kind keeps seven of eight, the eighth makes
// their number even) and scales: what iq::fields reads, the other way round
void put(Kind k, uint8_t* block, int c, const int* grid, uint32_t signs, int s0, int s1) {
    const auto seven = [&](int i) { return signs >> 8 * i & 127; };
    const uint32_t packed = seven(0) | seven(1) << 7 | seven(2) << 14 | seven(3) << 21 | (uint32_t) s0 << 28;
    uint8_t* q = block + 2 + (k == Kind::IQ2_S ? 4 : 8) * c;
    switch (k) {
        case Kind::IQ2_XXS:
            for (int i = 0; i < 4; ++i) q[i] = (uint8_t) grid[i];
            std::memcpy(q + 4, &packed, 4);
            break;
        case Kind::IQ2_XS:
            for (int i = 0; i < 4; ++i) {
                const uint16_t u = (uint16_t) ((uint32_t) grid[i] | seven(i) << 9);
                std::memcpy(q + 2 * i, &u, 2);
            }
            block[66 + c] = (uint8_t) (s0 | s1 << 4);
            break;
        case Kind::IQ2_S:
            block[66 + c] = 0;
            for (int i = 0; i < 4; ++i) q[i] = (uint8_t) grid[i], block[66 + c] |= (uint8_t) (grid[i] >> 8 << 2 * i);
            std::memcpy(block + 34 + 4 * c, &signs, 4);
            block[74 + c] = (uint8_t) (s0 | s1 << 4);
            break;
        case Kind::IQ3_XXS:
            for (int i = 0; i < 8; ++i) q[i] = (uint8_t) grid[i];
            std::memcpy(block + 66 + 4 * c, &packed, 4);
            break;
        case Kind::IQ3_S:
            block[66 + c] = 0;
            for (int i = 0; i < 8; ++i) q[i] = (uint8_t) grid[i], block[66 + c] |= (uint8_t) (grid[i] >> 8 << i);
            std::memcpy(block + 74 + 4 * c, &signs, 4);
            block[106 + c / 2] = (uint8_t) ((block[106 + c / 2] & (c % 2 ? 0x0f : 0xf0)) | s0 << 4 * (c % 2));
            break;
        case Kind::MXFP4: break;
    }
}
int entries(Kind k) { return k == Kind::IQ2_XXS || k == Kind::IQ3_XXS ? 256 : k == Kind::IQ2_S ? 1024 : 512; }
int grid_value(Kind k, int i, int j) {
    const iq::Tabs& t = iq::ggml_tabs();
    return iq::grid8(k) ? (int) ((k == Kind::IQ2_XXS ? t.iq2xxs : k == Kind::IQ2_XS ? t.iq2xs : t.iq2s)[i] >> 8 * j & 255)
                        : (int) ((k == Kind::IQ3_XXS ? t.iq3xxs : t.iq3s)[i] >> 8 * j & 255);
}
// the entry with the most in word w of a lane: values 2 w, 2 w + 1 of each four
int fullest(Kind k, int w) {
    int best = 0, most = -1;
    for (int i = 0; i < entries(k); ++i) {
        int s = 0;
        for (int j = 0; j < (iq::grid8(k) ? 8 : 4); j += 4) s += grid_value(k, i, j + 2 * w) + grid_value(k, i, j + 2 * w + 1);
        if (s > most) most = s, best = i;
    }
    return best;
}
enum class Of { RANDOM, D, SCALE0, SCALE15, FULL };
const char* name(Of o) { return o == Of::RANDOM ? "random" : o == Of::D ? "d at its limits" : o == Of::SCALE0 ? "scales 0" : o == Of::SCALE15 ? "scales 15" : "the grid's largest"; }

struct Matrix {   // rows of cols values, as the file has them
    Kind k;
    int rows, cols;
    Bytes m;
    size_t row() const { return (size_t) cols / iq::BLOCK * iq::block_bytes(k); }
    const uint8_t* at(int r) const { return m.data() + (size_t) r * row(); }
};
Matrix make(Kind k, int rows, int cols, Of of, Rng& g) {
    Matrix M{k, rows, cols, Bytes((size_t) rows * cols / iq::BLOCK * iq::block_bytes(k))};
    for (auto& x : M.m) x = (uint8_t) g();
    const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x8001, 0x0400, 0x7bff, 0xfbff};
    const int big[2] = {fullest(k, 0), fullest(k, 1)};
    const size_t blocks = M.m.size() / iq::block_bytes(k);
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* block = &M.m[b * iq::block_bytes(k)];
        uint16_t d = of == Of::D ? edge[below(g, 8)] : (uint16_t) g();
        if ((d & 0x7c00) == 0x7c00) d ^= 0x4000;   // (no file has an infinite one)
        std::memcpy(block, &d, 2);
        for (int c = 0; c < 8 && of != Of::RANDOM && of != Of::D; ++c) {
            int grid[8];
            for (int& i : grid) i = of == Of::FULL ? big[b % 3 == 2 ? below(g, 2) : b % 3] : below(g, entries(k));
            const uint32_t signs = b % 4 == 0 ? 0 : b % 4 == 1 ? ~0u : (uint32_t) g();
            const int s = of == Of::SCALE0 ? 0 : 15;
            put(k, block, c, grid, signs, s, s);
            uint8_t a[iq::A_BYTES] = {}, rest[48] = {};   // (put is this test's own)
            iq::put(k, block, c, 0, a, rest);
            const iq::Fields f = iq::fields(k, a, rest, 0, iq::ggml_tabs());
            bool same = f.scale[0] == s && f.scale[1] == s;
            for (int i = 0; i < (iq::grid8(k) ? 4 : 8); ++i) same = same && f.grid[i] == grid[i];
            for (int i = 0; i < 4; ++i) same = same && (f.signs[i] & 127) == (signs >> 8 * i & 127) && ((k != Kind::IQ2_S && k != Kind::IQ3_S) || f.signs[i] == (signs >> 8 * i & 255));
            if (!same) throw std::logic_error(std::string("the test's own fields of ") + iq::name(k));
        }
    }
    return M;
}

// ---------------------------------------------------------------- activations
// Row t of the 32: random, all 127, all -127, with -128 among them, or with row t % rows' signs, so that all its products are of one sign
void fill(int8_t* q, int n, int t, Rng& g, const std::function<int(int)>& sign_of) {
    for (int j = 0; j < n; ++j) {
        const int any = below(g, 255) - 127;
        q[j] = (int8_t) (t % 8 == 1 ? 127 : t % 8 == 2 ? -127 : t % 8 == 3 ? (below(g, 3) ? any : -128) : t % 8 == 4 ? 127 * sign_of(j) : t % 8 == 5 ? -127 * sign_of(j) : t % 8 == 6 ? -128 * sign_of(j) : any);
    }
}
constexpr int T = MB_ENT_ROWS;
const int COUNTS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 31, 32};

bool same(const float* a, const float* b, size_t n) { return !std::memcmp(a, b, n * 4); }
std::string first_bad(const float* got, const float* want, int n) {
    for (int i = 0; i < n; ++i)
        if (std::memcmp(got + i, want + i, 4)) {
            char s[96];
            std::snprintf(s, sizeof s, " (value %d: %.9g, reference %.9g)", i, got[i], want[i]);
            return s;
        }
    return "";
}
// a row-unit's signed value j in the file's row
int weight_sign(const Matrix& M, int r, int j) {
    const uint8_t* block = M.at(r) + (size_t) (j / iq::BLOCK) * iq::block_bytes(M.k);
    uint8_t a[iq::A_BYTES] = {}, rest[48] = {};
    iq::put(M.k, block, j % iq::BLOCK / 32, 0, a, rest);
    int8_t v[32];
    iq::values(M.k, iq::fields(M.k, a, rest, 0, iq::ggml_tabs()), iq::ggml_tabs(), v);
    return v[j % 32] < 0 ? -1 : 1;
}

void gate_up(Kind k, Of of, int cols, Rng& g) {
    const Matrix M = make(k, 32, cols, of, g);
    const std::string tag = std::string(iq::name(k)) + ", " + name(of) + ", gate / up of " + std::to_string(cols);
    const int kb = cols / 32;
    std::vector<Bytes> x((size_t) T, Bytes((size_t) kb * 36));   // q8_1 rows
    std::vector<std::vector<int8_t>> q((size_t) T, std::vector<int8_t>((size_t) cols));
    std::vector<Bytes> u((size_t) T, Bytes((size_t) cols));
    std::vector<std::vector<int32_t>> c((size_t) T, std::vector<int32_t>((size_t) kb * 4));
    std::vector<std::vector<float>> d((size_t) T, std::vector<float>((size_t) kb));
    iqk::Rows R;
    const iqk::Kernels& K = iqk::kernels(k);
    for (int t = 0; t < T; ++t) {
        std::vector<int8_t> raw((size_t) cols);
        fill(raw.data(), cols, t, g, [&](int j) { return weight_sign(M, t / 8 * 9 % 32, j); });
        for (int b = 0; b < kb; ++b) {
            const uint16_t h = b % 13 == 5 ? (uint16_t) below(g, 1024) : (uint16_t) (0x1000 + below(g, 0x3000));   // some denormal
            std::memcpy(&x[(size_t) t][(size_t) b * 36], &h, 2);
            std::memcpy(&x[(size_t) t][(size_t) b * 36 + 4], &raw[(size_t) b * 32], 32);
        }
        K.prep(x[(size_t) t].data(), kb, true, true, q[(size_t) t].data(), u[(size_t) t].data(), c[(size_t) t].data(), d[(size_t) t].data());
        bool ok = true;
        for (int b = 0; b < kb; ++b) {
            uint16_t h;
            std::memcpy(&h, &x[(size_t) t][(size_t) b * 36], 2);
            ok = ok && ref::half_to_float(h) == d[(size_t) t][(size_t) b];
            for (int j = 0; j < 32; ++j) {
                const int v = std::max<int>(raw[(size_t) (b * 32 + j)], -127);
                ok = ok && q[(size_t) t][(size_t) (b * 32 + j)] == v && u[(size_t) t][(size_t) (b * 32 + j)] == v + 128;
            }
        }
        check(ok, tag + ": the activations of row " + std::to_string(t));
        R.q[t] = q[(size_t) t].data(), R.u[t] = u[(size_t) t].data(), R.c[t] = c[(size_t) t].data(), R.d[t] = d[(size_t) t].data();
    }
    std::vector<float> want((size_t) T * 32);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < 32; ++r) want[(size_t) t * 32 + r] = ref::iq_row_q81(k, M.at(r), x[(size_t) t].data(), cols, iq::ggml_tabs());
    Bytes unit(iq::gu_unit(k, cols));
    iq::pack_gu(k, M.m.data(), cols, unit.data());
    const size_t band = iq::band_bytes(k, cols);
    for (int n : COUNTS)
        for (int from = 0; from + n <= T; from += n <= 2 ? n : T)   // (one and two rows have kernels of their own: with every row)
            for (int b = 0; b < 4; ++b) {
                iqk::Rows S;
                for (int t = 0; t < n; ++t) S.q[t] = R.q[from + t], S.u[t] = R.u[from + t], S.c[t] = R.c[from + t], S.d[t] = R.d[from + t];
                float y[T][8], *to[T];
                for (int t = 0; t < n; ++t) to[t] = y[t];
                const int pf = b == 0 ? 0 : b == 1 ? 512 : b == 2 ? 1100 : 16384;
                K.rows(grids(), unit.data() + (size_t) b * band, cols, S, n, to, pf, b < 3 ? unit.data() + (size_t) (b + 1) * band : nullptr);
                for (int t = 0; t < n; ++t) {
                    const float* w = &want[(size_t) (from + t) * 32 + (size_t) b * 8];
                    check(same(y[t], w, 8), tag + ", " + std::to_string(n) + " rows, row " + std::to_string(from + t) + ", band " + std::to_string(b) + first_bad(y[t], w, 8));
                }
            }
}

void down(Kind k, Of of, int rows, int ff, Rng& g) {
    const Matrix M = make(k, rows, ff, of, g);
    const std::string tag = std::string(iq::name(k)) + ", " + name(of) + ", down";
    const int fbs = ff / 32;
    std::vector<std::vector<int8_t>> q((size_t) T, std::vector<int8_t>((size_t) ff));
    std::vector<std::vector<float>> d((size_t) T, std::vector<float>((size_t) fbs));
    for (int t = 0; t < T; ++t) {
        fill(q[(size_t) t].data(), ff, t, g, [&](int j) { return weight_sign(M, t / 8 * 9 % rows, j); });
        for (int b = 0; b < fbs; ++b) {   // f32 scales, as h's are: zero and denormal ones too
            const uint32_t bits = b % 11 == 3 ? 0u : b % 11 == 7 ? 1u + (uint32_t) below(g, 0x7fffff) : (uint32_t) (90 + below(g, 40)) << 23 | (uint32_t) below(g, 0x800000);
            std::memcpy(&d[(size_t) t][(size_t) b], &bits, 4);
        }
    }
    // the arena's order: FF blocks a stride apart, their D-blocks another
    const size_t unit = iq::dn_unit(k, rows), stride = 3 * unit, dunit = iq::d_block(k, rows), dstride = 2 * dunit;
    Bytes w((size_t) fbs * stride, 0xee), db((size_t) (ff / iq::BLOCK) * dstride, 0xee);
    for (int b = 0; b < fbs; ++b) iq::pack_dn(k, M.m.data(), rows, ff, b, w.data() + (size_t) b * stride);
    for (int b = 0; b < ff / iq::BLOCK; ++b) iq::pack_d(k, M.m.data(), rows, ff, b, db.data() + (size_t) b * dstride);
    const iqk::Kernels& K = iqk::kernels(k);
    const std::pair<int, int> parts[] = {{0, fbs}, {fbs / 2, fbs}, {3, 8}, {5, 9}, {7, 17}, {8, 9}};
    for (const auto& [b0, b1] : parts) {
        if (b1 > fbs) continue;
        std::vector<float> want((size_t) T * rows);
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < rows; ++r) {
                float acc = 0.0f;
                for (int b = b0; b < b1; ++b)
                    acc = ref::iq_add(k, M.at(r) + (size_t) (b / 8) * iq::block_bytes(k), b % 8, &q[(size_t) t][(size_t) b * 32], d[(size_t) t][(size_t) b], iq::ggml_tabs(), acc);
                want[(size_t) t * rows + r] = acc;
            }
        for (int n : COUNTS)
            for (int from = 0; from + n <= T; from += n <= 2 ? n : T) {
                const int ng = n % 3 == 0 ? 1 : n % 3 == 1 ? 5 : rows / 8, g0 = ng == rows / 8 ? 0 : below(g, rows / 8 - ng + 1);
                iqk::Rows S;
                std::vector<float> y((size_t) n * ng * 8);
                float* to[T];
                for (int t = 0; t < n; ++t) S.q[t] = &q[(size_t) (from + t)][(size_t) b0 * 32], S.d[t] = &d[(size_t) (from + t)][(size_t) b0], to[t] = &y[(size_t) t * ng * 8];
                iqk::Down at;
                at.a = w.data() + (size_t) b0 * stride + (size_t) g0 * iq::A_BYTES;
                at.r = w.data() + (size_t) b0 * stride + (size_t) (rows / 8) * iq::A_BYTES + (size_t) g0 * iq::rest_bytes(k);
                at.d = db.data() + (size_t) (b0 / 8) * dstride + (size_t) g0 * iq::D_BYTES;
                at.block = stride, at.dblock = dstride, at.fb0 = b0;
                K.band(grids(), at, b1 - b0, ng, S, n, to, n % 2 ? 512 : 0, nullptr);
                for (int t = 0; t < n; ++t) {
                    const float* v = &want[(size_t) (from + t) * rows + (size_t) g0 * 8];
                    check(same(to[t], v, (size_t) ng * 8), tag + ", FF blocks " + std::to_string(b0) + " to " + std::to_string(b1) + ", " + std::to_string(n) + " rows, row " + std::to_string(from + t) + first_bad(to[t], v, ng * 8));
                }
            }
    }
}

// The kernels' pieces by themselves: every grid entry, sign byte and scale at every place, against iq::fields and iq::values
template <Kind K> void pieces(Rng& g) {
    alignas(32) uint8_t a[iq::A_BYTES], rest[64] = {};
    bool ok = true;
    for (int round = 0; round < 4096 && ok; ++round) {
        for (auto& v : a) v = (uint8_t) g();
        for (int i = 0; i < iq::rest_bytes(K); ++i) rest[i] = (uint8_t) g();
        if (K == Kind::IQ3_S)
            for (int r = 0; r < 8; ++r) rest[33 + 2 * r] &= 15;
        iqk::Step S;
        iqk::decode<K>(grids().of<K>(), a, rest, S);
        alignas(32) int8_t w[8][32];
        alignas(32) int16_t s[2][16];
        for (int e = 0; e < 8; ++e) _mm256_store_si256((__m256i*) w[e], S.w[e]);
        for (int h = 0; h < 2; ++h) _mm256_store_si256((__m256i*) s[h], S.s[iqk::Fields8<K>::TWO ? h : 0]);
        const int half = K == Kind::IQ3_XXS ? 2 : 1;
        for (int r = 0; r < 8; ++r) {
            const iq::Fields f = iq::fields(K, a, rest, r, iq::ggml_tabs());
            int8_t v[32];
            iq::values(K, f, iq::ggml_tabs(), v);
            for (int j = 0; j < 32; ++j) ok = ok && w[j / 4][4 * r + j % 4] * half == v[j] && s[j / 16][2 * r + j % 2] == half * iq::weight(f, j);
        }
    }
    check(ok, std::string(iq::name(K)) + ": a step's weights and scales, decoded");
}

// ---------------------------------------------------------------- speed
double ghz() {   // the core's clock at this moment: a chain of dependent adds
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t x = 1;
    for (int i = 0; i < 400000; ++i) asm volatile("add $1, %0\n add $1, %0\n add $1, %0\n add $1, %0\n add $1, %0\n add $1, %0\n add $1, %0\n add $1, %0\n" : "+r"(x));
    return 3200000.0 / (double) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}
// The least of many short spells, as a shared box only ever adds time. A spell counts when the clock was the same before and after: one whose clock
// was read low, because something else had the core just then, would come out with too few cycles. f runs unmeasured for a moment first: a core
// that did without 256-bit instructions for a while, as here while its clock is read, is several times slower with the first ones
template <class F> double cycles(F&& f, double steps) {
    double best = 1e30;
    for (int k = 0, good = 0; k < 400 && good < 80; ++k) {
        const double g0 = ghz();
        for (const auto from = std::chrono::steady_clock::now(); std::chrono::steady_clock::now() - from < std::chrono::microseconds(50);) f();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 8; ++i) f();
        const double ns = (double) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count() / 8, g1 = ghz();
        if (std::min(g0, g1) < 0.98 * std::max(g0, g1)) continue;
        ++good, best = std::min(best, ns * std::max(g0, g1) / steps);
    }
    return best;
}
template <int NT> void mx_rows(const uint8_t* w, int kb, const mx::Rows& x, float* const* y) { mx::rows8<NT, true>(w, 0, kb, x, 0, y, 512, nullptr, nullptr); }
template <int NT> void mx_band(const uint8_t* w, size_t bs, int nb, int ng, const mx::Rows& x, float* const* y) { mx::band8<NT, true>(w, bs, nb, ng, x, 0, y, 512, nullptr); }
void speed() {
    constexpr int COLS = 5120, KB = COLS / 32, NB = 8, NG = 20;   // (a band of gate or up; 160 rows of down over eight FF blocks: what the pool's jobs take)
    Rng g(3);
    std::vector<int8_t> q((size_t) T * COLS);
    std::vector<uint8_t> u(q.size());
    std::vector<int32_t> c((size_t) T * KB * 4), c1((size_t) T * KB);
    std::vector<float> d((size_t) T * KB);
    for (size_t i = 0; i < q.size(); ++i) q[i] = (int8_t) (below(g, 255) - 127), u[i] = (uint8_t) (q[i] + 128);
    for (auto& v : d) v = 0.01f;
    std::vector<float> y((size_t) T * NG * 8);
    float* to[T];
    iqk::Rows x;
    mx::Rows m;
    m.qs = 32;
    for (int t = 0; t < T; ++t) {
        x.q[t] = &q[(size_t) t * COLS], x.u[t] = &u[(size_t) t * COLS], x.c[t] = &c[(size_t) t * KB * 4], x.d[t] = &d[(size_t) t * KB];
        m.q[t] = x.q[t], m.d[t] = x.d[t], m.c[t] = &c1[(size_t) t * KB];
        to[t] = &y[(size_t) t * NG * 8];
    }
    std::printf("cycles a step of eight rows by 32 values, one thread, weights in its caches, clock %.2f GHz\n%-8s %-10s", ghz(), "", "");
    const int ns[] = {1, 2, 3, 4, 8, 16, 32};
    for (int n : ns) std::printf(" %5d %s", n, n == 1 ? "row " : "rows");
    std::printf("\n");
    Bytes w(4 << 20, 0);
    uint8_t* mem = (uint8_t*) (((uintptr_t) w.data() + 4095) / 4096 * 4096);
    for (Kind k : {Kind::MXFP4, Kind::IQ2_XXS, Kind::IQ2_XS, Kind::IQ2_S, Kind::IQ3_XXS, Kind::IQ3_S}) {
        for (size_t i = 0; i < 2 << 20; ++i) mem[i] = (uint8_t) g();
        if (k == Kind::MXFP4)
            for (size_t i = 0; i < 2 << 20; ++i)
                if (i % 136 < 8) mem[i] = (uint8_t) (118 + mem[i] % 6);
        const size_t band = iq::band_bytes(k, COLS), unit = k == Kind::MXFP4 ? (NG + 1) * 136 : iq::dn_unit(k, NG * 8) + 192;   // (MXFP4: a scale every 136 bytes)
        if (k != Kind::MXFP4)   // d's of a trained size
            for (int b = 0; b < 4; ++b)
                for (int i = 0; i < KB; ++i) {
                    const uint16_t h = (uint16_t) (0x1c00 + below(g, 0x400));
                    std::memcpy(mem + (size_t) (b + 1) * band - KB * 2 + (size_t) i * 2, &h, 2);
                }
        std::printf("%-8s %-10s", iq::name(k), "gate / up");
        for (int n : ns) {
            int b = 0;
            const auto one = [&] {
                const uint8_t* at = mem + (size_t) (b++ % 4) * band;
                if (k != Kind::MXFP4) return iqk::kernels(k).rows(grids(), at, COLS, x, n, to, 512, at);
                for (int left = n; left > 0; left -= 8) left >= 8 ? mx_rows<8>(at, KB, m, to) : left == 4 ? mx_rows<4>(at, KB, m, to) : left == 3 ? mx_rows<3>(at, KB, m, to) : left == 2 ? mx_rows<2>(at, KB, m, to) : mx_rows<1>(at, KB, m, to);
            };
            std::printf(" %10.1f", cycles(one, KB));
            std::fflush(stdout);
        }
        std::printf("\n%-8s %-10s", iq::name(k), "down");
        iqk::Down at;
        at.a = mem, at.r = mem + NG * iq::A_BYTES, at.d = mem + band - 320, at.block = unit, at.dblock = 320;
        for (int n : ns) {
            const auto one = [&] {
                if (k != Kind::MXFP4) return iqk::kernels(k).band(grids(), at, NB, NG, x, n, to, 512, nullptr);
                for (int left = n; left > 0; left -= 8) {
                    if (left >= 8) mx_band<8>(mem, unit, NB, NG, m, to);
                    else if (left == 4) mx_band<4>(mem, unit, NB, NG, m, to);
                    else if (left == 3) mx_band<3>(mem, unit, NB, NG, m, to);
                    else if (left == 2) mx_band<2>(mem, unit, NB, NG, m, to);
                    else mx_band<1>(mem, unit, NB, NG, m, to);
                }
            };
            std::printf(" %10.1f", cycles(one, NB * NG));
            std::fflush(stdout);
        }
        std::printf("\n");
    }
}

}  // namespace
}  // namespace fnx::cpu

int main(int argc, char** argv) {
    using namespace fnx::cpu;
    try {
        if (argc == 2 && std::string(argv[1]) == "--speed") {
            speed();
            return 0;
        }
        if (argc > 1) throw std::runtime_error("usage: cpu_iq_test [--speed]");
        Rng g(20261223);
        pieces<Kind::IQ2_XXS>(g), pieces<Kind::IQ2_XS>(g), pieces<Kind::IQ2_S>(g), pieces<Kind::IQ3_XXS>(g), pieces<Kind::IQ3_S>(g);
        for (Kind k : ALL) {
            const long long before = checks, bad = fails;
            for (Of of : {Of::RANDOM, Of::D, Of::SCALE0, Of::SCALE15, Of::FULL}) {
                gate_up(k, of, 1280, g);
                down(k, of, 160, 768, g);
            }
            gate_up(k, Of::RANDOM, 5120, g);
            std::printf("%s: %lld checks, %lld failed\n", fnx::iq::name(k), checks - before, fails - bad);
        }
        std::printf("cpu_iq_test: %lld checks, %lld failed\n", checks, fails);
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cpu_iq_test: %s\n", e.what());
        return 2;
    }
}
