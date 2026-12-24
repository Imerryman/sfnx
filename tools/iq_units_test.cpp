// src/iq_units.hpp against ggml's own dequantize_row_* (its ggml-quants.c), on the CPU alone: every value of every kind bit for bit in f32
// through the engine's layout, in both cuts (gate and up by rows, down by columns at every FF block), the file's bytes back out of it, and
// the whole-number sum a row-unit makes with int8 activations against the same values taken one by one; then the CPU pool's arena with the
// file's pairs of kinds, every unit of every expert against the same cut made straight from its matrices.
//   bin/iq_units_test                          blocks of random bits and the edge cases of d
//   bin/iq_units_test MODEL.gguf [EXPERTS]     and a file's routed experts, whole matrices (default 2 a layer; 0: all of them), on every CPU it may use
#include "../src/iq_units.hpp"
#include "../src/numa_arena.hpp"
#if FNX_DS41
#include "../src/gguf.hpp"
#endif

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" {
void dequantize_row_iq2_xxs(const block_iq2_xxs*, float*, int64_t);
void dequantize_row_iq2_xs(const block_iq2_xs*, float*, int64_t);
void dequantize_row_iq2_s(const block_iq2_s*, float*, int64_t);
void dequantize_row_iq3_xxs(const block_iq3_xxs*, float*, int64_t);
void dequantize_row_iq3_s(const block_iq3_s*, float*, int64_t);
// what else ggml-quants.c calls, none of it on the way to these (ggml.h declares them)
void ggml_abort(const char* file, int line, const char*, ...) {
    std::fprintf(stderr, "ggml_abort at %s:%d\n", file, line);
    std::abort();
}
size_t ggml_row_size(ggml_type, int64_t) { std::abort(); }
const char* ggml_type_name(ggml_type) { std::abort(); }
size_t ggml_type_size(ggml_type) { std::abort(); }
}

namespace {
using namespace fnx::iq;
constexpr int N = 5120, FF = 2304;
constexpr Kind ALL[] = {Kind::IQ2_XXS, Kind::IQ2_XS, Kind::IQ2_S, Kind::IQ3_XXS, Kind::IQ3_S};
static_assert(sizeof(block_iq2_xxs) == block_bytes(Kind::IQ2_XXS) && sizeof(block_iq2_xs) == block_bytes(Kind::IQ2_XS) && sizeof(block_iq2_s) == block_bytes(Kind::IQ2_S) &&
              sizeof(block_iq3_xxs) == block_bytes(Kind::IQ3_XXS) && sizeof(block_iq3_s) == block_bytes(Kind::IQ3_S));

std::atomic<long long> checks{0}, fails{0};
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++fails <= 20) std::printf("  FAIL %s\n", what.c_str());
}
const Tabs& tabs() {
    static const Tabs t{iq2xxs_grid, iq2xs_grid, iq2s_grid, iq3xxs_grid, iq3s_grid, ksigns_iq2xs};
    return t;
}
void ggml_row(Kind k, const uint8_t* p, float* y, int64_t n) {
    switch (k) {
        case Kind::IQ2_XXS: return dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(p), y, n);
        case Kind::IQ2_XS: return dequantize_row_iq2_xs(reinterpret_cast<const block_iq2_xs*>(p), y, n);
        case Kind::IQ2_S: return dequantize_row_iq2_s(reinterpret_cast<const block_iq2_s*>(p), y, n);
        case Kind::IQ3_XXS: return dequantize_row_iq3_xxs(reinterpret_cast<const block_iq3_xxs*>(p), y, n);
        case Kind::IQ3_S: return dequantize_row_iq3_s(reinterpret_cast<const block_iq3_s*>(p), y, n);
        case Kind::MXFP4: break;
    }
    throw std::logic_error("not an i-quant");
}
// a row-unit's 32 values from its place
void decode(Kind k, const uint8_t* a, const uint8_t* rest, const uint8_t* d8, int r, float* y) {
    uint16_t d;
    std::memcpy(&d, d8 + 2 * r, 2);
    const Fields f = fields(k, a, rest, r, tabs());
    int8_t v[VALUES];
    values(k, f, tabs(), v);
    const float D = unit_scale(k, d);
    for (int j = 0; j < VALUES; ++j) y[j] = D * float(weight(f, j)) * float(v[j]);
}
bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }

// ff rows of N values (gate or up) through units
void gate_up(Kind k, const uint8_t* m, int ff, const std::string& tag) {
    const size_t row = size_t(N) / BLOCK * block_bytes(k);
    std::vector<uint8_t> unit(gu_unit(k, N)), back(32 * row);
    std::vector<float> want(size_t(32) * N), got(want.size());
    for (int fb = 0; fb < ff / 32; ++fb) {
        const uint8_t* rows = m + size_t(fb) * 32 * row;
        pack_gu(k, rows, N, unit.data());
        for (int r = 0; r < 32; ++r) ggml_row(k, rows + size_t(r) * row, &want[size_t(r) * N], N);
        for (int r = 0; r < 32; ++r)
            for (int u = 0; u < N / 32; ++u) {
                const uint8_t* band = unit.data() + size_t(r / 8) * band_bytes(k, N);
                const uint8_t* rest = band + size_t(N / 32) * A_BYTES;
                decode(k, band + size_t(u) * A_BYTES, rest + size_t(u) * rest_bytes(k), rest + size_t(N / 32) * rest_bytes(k) + size_t(u / 8) * D_BYTES, r % 8, &got[size_t(r) * N + u * 32]);
            }
        check(same(want, got), tag + ": FF block " + std::to_string(fb));
        take_gu(k, back.data(), N, unit.data());
        check(!std::memcmp(back.data(), rows, back.size()), tag + ": FF block " + std::to_string(fb) + "'s bytes back");
    }
}
// `rows` rows of FF values (down) through units and D-blocks
void down(Kind k, const uint8_t* m, int rows, const std::string& tag) {
    const size_t row = size_t(FF) / BLOCK * block_bytes(k);
    std::vector<float> want(size_t(rows) * FF), got(want.size());
    for (int n = 0; n < rows; ++n) ggml_row(k, m + size_t(n) * row, &want[size_t(n) * FF], FF);
    std::vector<uint8_t> unit(dn_unit(k, rows)), d(size_t(FF / BLOCK) * d_block(k, rows));
    for (int b = 0; b < FF / BLOCK; ++b) pack_d(k, m, rows, FF, b, d.data() + size_t(b) * d_block(k, rows));
    for (int fb = 0; fb < FF / 32; ++fb) {
        pack_dn(k, m, rows, FF, fb, unit.data());
        for (int n = 0; n < rows; ++n)
            decode(k, unit.data() + size_t(n / 8) * A_BYTES, unit.data() + size_t(rows / 8) * A_BYTES + size_t(n / 8) * rest_bytes(k),
                   d.data() + size_t(fb / 8) * d_block(k, rows) + size_t(n / 8) * D_BYTES, n % 8, &got[size_t(n) * FF + fb * 32]);
    }
    check(same(want, got), tag);
}
// float(sum) x D is the exact dot product, and f32 holds the sum
void sums(Kind k, std::mt19937& g) {
    std::vector<uint8_t> a(A_BYTES), rest(size_t(rest_bytes(k)) + 1);
    long most_seen = 0;
    for (int i = 0; i < 20000; ++i) {
        for (auto& x : a) x = uint8_t(g());
        for (auto& x : rest) x = uint8_t(g());
        if (k == Kind::IQ3_S)
            for (int r = 0; r < 8; ++r) rest[33 + 2 * r] &= 15;
        const int r = i % 8;
        const Fields f = fields(k, a.data(), rest.data(), r, tabs());
        int8_t v[VALUES], q[VALUES];
        values(k, f, tabs(), v);
        for (int j = 0; j < VALUES; ++j) q[j] = i % 4 ? int8_t(int(g() % 255) - 127) : int8_t(v[j] < 0 ? -127 : 127);   // (now and then all one way: the largest)
        double exact = 0;
        for (int j = 0; j < VALUES; ++j) exact += double(weight(f, j)) * v[j] * q[j];
        const int s = sum(f, v, q);
        most_seen = std::max(most_seen, std::labs(long(s)));
        if (double(float(s)) != exact || std::labs(long(s)) >= 1 << 24) return check(false, std::string(name(k)) + ": the sum of row-unit " + std::to_string(i));
    }
    check(true, "");
    std::printf("  %s: the largest sum %ld of 2^24 = 16777216, 4 units make a slot of %zu bytes\n", name(k), most_seen, slot(k, k, 0, 4, N, N).bytes);
}
// How fast one thread lays an expert out, as a card's loader does it: for the record, nothing is asked of it
void packing(Kind k, std::mt19937& g) {
    const size_t gu = size_t(N) / BLOCK * block_bytes(k) * FF, dn = size_t(FF) / BLOCK * block_bytes(k) * N;
    std::vector<uint8_t> rows(gu), cols(dn), to(slot(k, k, 0, FF / 32, N, N).bytes);
    for (auto* m : {&rows, &cols})
        for (size_t i = 0; i + 4 <= m->size(); i += 4) {
            const uint32_t x = g();
            std::memcpy(m->data() + i, &x, 4);
        }
    const auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < FF / 32; ++b) pack_gu(k, rows.data() + size_t(b) * (gu / (FF / 32)), N, to.data() + size_t(b) * gu_unit(k, N));
    const auto t1 = std::chrono::steady_clock::now();
    for (int b = 0; b < FF / 32; ++b) pack_dn(k, cols.data(), N, FF, b, to.data() + size_t(b) * dn_unit(k, N));
    const std::chrono::duration<double> a = t1 - t0, c = std::chrono::steady_clock::now() - t1;
    std::printf("  %s: one thread packs gate or up at %.2f GB/s, down at %.2f\n", name(k), double(gu) / a.count() / 1e9, double(dn) / c.count() / 1e9);
}
// Two parts, two experts a layer, all filled before any is looked at: a unit in another's place would show.
void arena(std::mt19937& g) {
    using fnx::cpu::NumaArena;
    const std::vector<fnx::cpu::LayerKinds> kinds{{Kind::IQ2_XS, Kind::MXFP4},   {Kind::IQ2_XXS, Kind::IQ2_XXS}, {Kind::IQ2_XXS, Kind::IQ3_XXS}, {Kind::IQ2_S, Kind::MXFP4},
                                                  {Kind::IQ2_S, Kind::IQ3_S},    {Kind::IQ3_XXS, Kind::IQ3_S},   {Kind::IQ3_XXS, Kind::IQ3_XXS}, {Kind::MXFP4, Kind::MXFP4}};
    fnx::cpu::ExpertShape shape;
    shape.k_in = 512, shape.ff = FF, shape.n_out = 64, shape.nexp = 2;
    fnx::cpu::AllocOpts o;
    o.pack8 = true, o.hugetlb = false;
    const std::vector<int> slots(kinds.size(), 2), nodes(2, fnx::cpu::topology().nodes.at(0));
    NumaArena a(shape, nodes, slots, o, kinds), mx(shape, nodes, slots, o);   // mx: MXFP4 as it was, for the matrices that are
    using Bytes = std::vector<uint8_t>;
    const auto random = [&](Kind k, int rows, int cols) {
        Bytes m(size_t(rows) * cols / BLOCK * block_bytes(k));
        for (auto& x : m) x = uint8_t(g());
        return m;
    };
    std::vector<std::array<Bytes, 3>> all;
    for (size_t l = 0; l < kinds.size(); ++l)
        for (int s = 0; s < 2; ++s) {
            all.push_back({random(kinds[l].gu, FF, shape.k_in), random(kinds[l].gu, FF, shape.k_in), random(kinds[l].dn, shape.n_out, FF)});
            const auto& x = all.back();
            a.fill(int(l), s, x[0].data(), x[1].data(), x[2].data());
            const Bytes none(size_t(FF) * shape.k_in / 32 * 17), nodown(size_t(FF) * shape.n_out / 32 * 17);
            const bool gu = kinds[l].gu == Kind::MXFP4, dn = kinds[l].dn == Kind::MXFP4;
            mx.fill(int(l), s, gu ? x[0].data() : none.data(), gu ? x[1].data() : none.data(), dn ? x[2].data() : nodown.data());
        }
    for (size_t l = 0; l < kinds.size(); ++l)
        for (int s = 0; s < 2; ++s)
            for (int p = 0; p < a.parts(); ++p)
                for (int m = NumaArena::GATE; m <= NumaArena::DBLK; ++m) {
                    const Kind k = m <= NumaArena::UP ? kinds[l].gu : kinds[l].dn;
                    const size_t bytes = a.unit_bytes(int(l), m);
                    if (!bytes) continue;
                    const Bytes& x = all[l * 2 + size_t(s)][size_t(std::min(m, 2))];
                    Bytes want(bytes);
                    bool ok = true;
                    for (int b = 0; b < a.units(p, m); ++b) {
                        const uint8_t* got = a.unit(p, int(l), m, b, s);
                        if (k == Kind::MXFP4) ok = ok && bytes == mx.unit_bytes(m) && !std::memcmp(got, mx.unit(p, int(l), m, b, s), bytes);
                        else {
                            if (m <= NumaArena::UP) pack_gu(k, x.data() + size_t(a.b0(p) + b) * 32 * (size_t(shape.k_in) / BLOCK * block_bytes(k)), shape.k_in, want.data());
                            else if (m == NumaArena::DOWN) pack_dn(k, x.data(), shape.n_out, FF, a.b0(p) + b, want.data());
                            else pack_d(k, x.data(), shape.n_out, FF, a.d0(p) + b, want.data());
                            ok = ok && !std::memcmp(got, want.data(), bytes);
                        }
                    }
                    check(ok, "the arena: layer " + std::to_string(l) + ", slot " + std::to_string(s) + ", part " + std::to_string(p) + ", matrix " + std::to_string(m));
                }
    check(a.d0(0) == 0 && a.d1(0) == 5 && a.d0(1) == 4 && a.d1(1) == 9, "the D-blocks of two parts cut at FF block 36");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::mt19937 g(20261223);
        for (Kind k : ALL) {
            const auto random = [&](size_t blocks) {
                std::vector<uint8_t> m(blocks * size_t(block_bytes(k)));
                for (auto& x : m) x = uint8_t(g());
                const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x8001};   // zeros, denormals, the largest
                for (size_t b = 0; b < blocks; ++b) {
                    uint16_t d = b < 8 ? edge[b] : uint16_t(g());
                    if ((d & 0x7c00) == 0x7c00) d ^= 0x4000;   // (no file has an infinite one)
                    std::memcpy(&m[b * size_t(block_bytes(k))], &d, 2);
                }
                return m;
            };
            gate_up(k, random(size_t(96) * (N / BLOCK)).data(), 96, std::string(name(k)) + ", random gate");
            down(k, random(size_t(256) * (FF / BLOCK)).data(), 256, std::string(name(k)) + ", random down");
            sums(k, g);
            packing(k, g);
            for (int b0 = 0; b0 < FF / 32; ++b0)   // a card's part: where its D-blocks lie
                for (int b1 = b0 + 1; b1 <= FF / 32; ++b1) check(d_first(b0) + d_count(b0, b1) == d_first(b1 - 1) + 1, "D-blocks of a part");
        }
        check(gu_unit(Kind::MXFP4, N) == size_t(N) * 17 && dn_unit(Kind::MXFP4, N) == size_t(N) * 17 && slot(Kind::MXFP4, Kind::MXFP4, 0, FF / 32, N, N).bytes == size_t(3) * N * FF / 32 * 17,
              "MXFP4's units and expert");
        arena(g);
#if FNX_DS41
        if (argc > 1) {
            const fnx::Gguf file(fnx::split_shards_present(argv[1]));
            const int each = argc > 2 ? std::atoi(argv[2]) : 2;
            struct Item {
                Kind k;
                bool down;
                const uint8_t* m;
                int rows;
                std::string tag;
            };
            std::vector<Item> items;
            for (const auto& [name_, t] : file.tensors()) {
                Kind k;
                if (name_.find("_exps.weight") == std::string::npos || !kind_of(t.type, k) || k == Kind::MXFP4) continue;
                const size_t one = t.nbytes / size_t(t.ne[2]);
                const int n = each ? std::min<int>(each, int(t.ne[2])) : int(t.ne[2]);
                for (int i = 0; i < n; ++i) {
                    const int e = int(int64_t(i) * t.ne[2] / n);
                    items.push_back({k, name_.find("ffn_down") != std::string::npos, t.data + size_t(e) * one, int(t.ne[1]), name_ + " expert " + std::to_string(e)});
                }
            }
            std::atomic<size_t> next{0};
            std::vector<std::thread> threads;
            std::mutex m;
            std::string threw;
            for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency()); ++i)
                threads.emplace_back([&] {
                    try {
                        for (size_t j; (j = next++) < items.size();) {
                            const auto& x = items[j];
                            if (x.down) down(x.k, x.m, x.rows, x.tag);
                            else gate_up(x.k, x.m, x.rows, x.tag);
                        }
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lock(m);
                        threw = e.what();
                    }
                });
            for (auto& t : threads) t.join();
            if (!threw.empty()) throw std::runtime_error(threw);
            check(!items.empty(), "a file without experts in i-quants");
            const auto empty = std::count_if(items.begin(), items.end(), [](const Item& x) { return std::all_of(x.m, x.m + 4096, [](uint8_t b) { return b == 0; }); });
            std::printf("  %zu matrices of the file, whole; %td of them empty, nothing but zeros\n", items.size(), empty);
        }
#else
        if (argc > 1) throw std::runtime_error("a file's experts: make FNX_MODEL=ds41");
        (void) argv;
#endif
        std::printf("iq_units_test: %lld checks, %lld failed\n", checks.load(), fails.load());
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "iq_units_test: %s\n", e.what());
        return 2;
    }
}
