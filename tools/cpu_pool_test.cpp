// The CPU expert pool on the CPU alone (src/cpu_pool.hpp, src/numa_arena.hpp, src/cpu_mailbox.hpp):
//   - each AVX2 kernel against its scalar twin (src/cpu_mx_ref.hpp), bit for bit;
//   - the arena's units against the experts they were filled from, its slot table, its pages' NUMA node;
//   - whole batches at DeepSeek's shape (5120 -> 2304 -> 5120, SwiGLU clamped at 10) and Nano's (768 -> 4096 -> 768,
//     relu(16 tanh(x/16))^2), on one part and on two, bit for bit against the scalar reference at 1, 2, 4, 8 and 18
//     threads, every gate / up split and several down bands, with the entries in other orders;
//   - batches back to back through an oversubscribed pool, workers sleeping or spinning between them (the handoff), both
//     shapes' and both part counts;
//   - the CPUs a caller pins (PoolOpts::cpus, PoolOpts::caller_cpu): one list a part, a short list wrapping over, a
//     caller CPU no part lists, and what they refuse (a wrong count of lists, a CPU off this process's affinity, a part
//     left with no CPU once the caller's is taken off its list);
//   - the same batches against the f32 math of the dequantized weights (ggml's MXFP4 to_float, $LLAMA's
//     ggml-quants.c): the tolerance;
//   - the mailbox through FakeDevice: sequence numbers over slots and tags, self-answered calls, two stages at once,
//     every refusal, the card's timeout, the service held, stopped and aborted, a slot republished while its call is
//     still being computed, and MB_ERR_POOL when another thread holds the pool;
//   - the pool's own refusals: a second service over it, and entry rows past PoolOpts::max_rows (MB_ERR_LIMIT);
//   - calibration runs and gives numbers (their values are the bench's, in a test window);
//   - layers whose matrices are i-quants, and MXFP4 beside them (UD-Q2_K_XL's seven pairs): the same batches bit for bit against
//     src/cpu_iq_ref.hpp, alone, several windows together and with guesses among them (--iq: these alone).
// What the box cannot show (one NUMA node, mbind or move_pages refused) is printed as NOT CHECKED. Exits 1 after
// reporting every failure.
//   bin/cpu_pool_test
#include <map>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sched.h>
#include <sys/mman.h>

#include "../src/cpu_iq_ref.hpp"
#include "../src/cpu_mailbox.hpp"
#include "../src/cpu_mx_ref.hpp"
#include "../src/cpu_pool.hpp"
#include "../src/ds41_guess.hpp"
#include "../src/ds41_cold_alloc.hpp"
#include "../src/ds41_tier_report.hpp"
#include "../src/ds41_phase_report.hpp"
#include "../src/numa_arena.hpp"
#include "ggml.h"

// ggml-quants.c at $LLAMA (llama.cpp a37cc46), compiled from its source (the Makefile): ggml's own MXFP4
// dequantization, the f32 reference's weights. Its other functions call these four of ggml.c's; the test calls only
// dequantize_row_mxfp4, which needs none of them, so they stop the test if they are ever reached
extern "C" {
void dequantize_row_mxfp4(const void* x, float* y, int64_t k);
[[noreturn]] void ggml_abort(const char* file, int line, const char*, ...) {
    std::fprintf(stderr, "cpu_pool_test: ggml_abort at %s:%d\n", file, line);
    std::abort();
}
size_t ggml_row_size(ggml_type, int64_t) {
    std::fprintf(stderr, "cpu_pool_test: ggml_row_size reached\n");
    std::abort();
}
const char* ggml_type_name(ggml_type) {
    std::fprintf(stderr, "cpu_pool_test: ggml_type_name reached\n");
    std::abort();
}
size_t ggml_type_size(ggml_type) {
    std::fprintf(stderr, "cpu_pool_test: ggml_type_size reached\n");
    std::abort();
}
}

using namespace fnx::cpu;
namespace iq = fnx::iq;

namespace {

int fails = 0;
void fail(const std::string& m) {
    std::printf("FAIL: %s\n", m.c_str());
    ++fails;
}
void not_checked(const std::string& m) { std::printf("NOT CHECKED: %s\n", m.c_str()); }
void ok(const std::string& m) { std::printf("ok: %s\n", m.c_str()); }

uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) {}
    uint32_t u32() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t) (s >> 32);
    }
    float uni() { return (float) (u32() >> 8) * (1.0f / 16777216.0f); }
    float sym() { return uni() * 2.0f - 1.0f; }
    float normal() {
        const float a = std::max(uni(), 1e-7f), b = uni();
        return std::sqrt(-2.0f * std::log(a)) * std::cos(6.28318531f * b);
    }
    int below(int n) { return (int) (u32() % (uint32_t) n); }
};

bool same_bits(const float* a, const float* b, size_t n, size_t* at) {
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(&a[i], &b[i], 4) != 0) {
            if (at) *at = i;
            return false;
        }
    return true;
}

// ---------------------------------------------------------------- the kernels against their twins
void test_kernels() {
    Rng r(1);
    {   // exp: a sweep, the clamps, signed zeros, tiny and huge values
        std::vector<float> x;
        for (int i = -20000; i <= 20000; ++i) x.push_back((float) i * 0.005f);
        for (float v : {0.0f, -0.0f, 86.0f, -86.0f, 88.0f, -88.0f, 87.99f, -86.01f, 1e-30f, -1e-30f, 1e30f, -1e30f, 0.34657359f, -0.34657359f})
            x.push_back(v);
        for (int i = 0; i < 4096; ++i) x.push_back(r.sym() * 120.0f);
        while (x.size() % 8) x.push_back(0.5f);
        std::vector<float> y(x.size());
        kern::exp(x.data(), y.data(), (int) x.size());
        int bad = 0;
        double worst = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const float t = ref::exp_twin(x[i]);
            if (std::memcmp(&t, &y[i], 4) != 0 && bad++ < 3)
                fail("exp(" + std::to_string(x[i]) + "): AVX2 " + std::to_string(y[i]) + ", twin " + std::to_string(t));
            if (x[i] >= -86.0f && x[i] <= 88.0f) worst = std::max(worst, std::fabs((double) t / std::exp((double) x[i]) - 1.0));
        }
        if (!bad) ok("exp: AVX2 = twin on " + std::to_string(x.size()) + " values");
        if (worst > 3e-7) fail("exp: relative error " + std::to_string(worst) + " against e^x");
        else ok("exp: relative error " + std::to_string(worst) + " against e^x on [-86, 88]");
    }
    {   // activations, both kinds, clamped and not
        const int n = 8192;
        std::vector<float> g(n), u(n), h(n);
        for (int i = 0; i < n; ++i) {
            const float sc = i % 4 == 0 ? 40.0f : i % 4 == 1 ? 3.0f : i % 4 == 2 ? 0.01f : 200.0f;
            g[(size_t) i] = r.sym() * sc;
            u[(size_t) i] = r.sym() * sc;
        }
        g[0] = u[0] = 0.0f;
        g[1] = -0.0f;
        u[1] = -0.0f;
        g[2] = 10.0f;
        u[2] = -10.0f;
        struct K {
            Act a;
            float lim;
            const char* name;
        };
        for (const K& k : {K{Act::SWIGLU, 10.0f, "SwiGLU, clamp 10"}, K{Act::SWIGLU, 0.0f, "SwiGLU, no clamp"},
                           K{Act::RELU2, 16.0f, "relu(16 tanh(x/16))^2"}, K{Act::RELU2, 0.0f, "relu^2"}}) {
            kern::act(k.a, k.lim, k.a == Act::SWIGLU ? g.data() : nullptr, u.data(), h.data(), n);
            int bad = 0;
            for (int i = 0; i < n; ++i) {
                const float t = ref::act(k.a, k.lim, g[(size_t) i], u[(size_t) i]);
                if (std::memcmp(&t, &h[(size_t) i], 4) != 0 && bad++ < 3)
                    fail(std::string(k.name) + " at g " + std::to_string(g[(size_t) i]) + " u " + std::to_string(u[(size_t) i]) + ": AVX2 " +
                         std::to_string(h[(size_t) i]) + ", twin " + std::to_string(t));
            }
            if (!bad) ok(std::string("activation ") + k.name + ": AVX2 = twin on " + std::to_string(n) + " values");
        }
    }
    {   // h blocks: random, zero, exact ties (round half away from zero), one large value, and the values outside that
        // (non-finite, denormal), which both twins define as saturating to the int8 range with a NaN read as 0
        int bad = 0, n = 0;
        auto one = [&](const float* h, const std::string& what) {
            int8_t q1[32], q2[32];
            float d1, d2;
            kern::quant32(h, q1, &d1);
            ref::quant_h(h, q2, &d2);
            ++n;
            if ((std::memcmp(q1, q2, 32) || std::memcmp(&d1, &d2, 4)) && bad++ < 3)
                fail("h block (" + what + "): AVX2 and twin differ");
        };
        float h[32];
        for (int k = 0; k < 2000; ++k) {
            const float sc = k % 3 == 0 ? 1e-3f : k % 3 == 1 ? 7.0f : 300.0f;
            for (float& v : h) v = r.normal() * sc;
            one(h, "random");
        }
        for (float& v : h) v = 0.0f;
        one(h, "zero");
        for (int j = 0; j < 32; ++j) h[j] = (float) (j - 16) + 0.5f;   // amax 15.5: ties once scaled? use 127 below
        h[0] = 127.0f;                                                 // d = 1: every x.5 is a tie
        one(h, "ties");
        {
            int8_t q[32];
            float d;
            kern::quant32(h, q, &d);
            if (q[1] != -15 || q[31] != 16 || q[17] != 2) fail("h block ties: not rounded half away from zero (q[1] " + std::to_string(q[1]) + ")");
        }
        for (float& v : h) v = r.sym();
        h[5] = -1e6f;
        one(h, "one large value");
        {   // outside what sane weights show: a non-finite or denormal h, in every position of the block, and the scales
            // that flush to 0
            auto bits = [](uint32_t b) {
                float f;
                std::memcpy(&f, &b, 4);
                return f;
            };
            for (int j = 0; j < 32; ++j)
                for (float nv : {INFINITY, -INFINITY, std::nanf("x"), bits(0x7fc00001u)}) {
                    for (float& v : h) v = r.normal();
                    h[(size_t) j] = nv;
                    one(h, "a non-finite value in lane " + std::to_string(j));
                }
            for (float& v : h) v = INFINITY;
            one(h, "every value +inf");
            for (float& v : h) v = -INFINITY;
            one(h, "every value -inf");
            for (float& v : h) v = std::nanf("y");
            one(h, "every value a NaN");
            for (float& v : h) v = r.normal();
            h[7] = INFINITY;
            h[19] = std::nanf("z");
            h[31] = -INFINITY;
            one(h, "inf, a NaN and -inf together");
            for (float& v : h) v = r.sym() * 3.0e38f;   // the whole block near FLT_MAX: dd stays finite
            one(h, "values near FLT_MAX");
            for (float& v : h) v = r.sym();
            h[3] = std::numeric_limits<float>::max();
            h[20] = -std::numeric_limits<float>::max();
            one(h, "FLT_MAX and its negative");
            for (float& v : h) v = -0.0f;
            one(h, "signed zeros");
            for (uint32_t hi : {1u, 0x8000u, 0x7fffffu}) {   // the largest denormal is 0x7fffff
                for (int j = 0; j < 32; ++j) h[j] = bits(1u + (hi - 1u) * (uint32_t) j / 31u);
                one(h, "a denormal block (amax to " + std::to_string(hi) + ")");
                for (int j = 0; j < 32; ++j) h[j] = -bits(1u + (hi - 1u) * (uint32_t) j / 31u);
                one(h, "a negative denormal block");
            }
            for (float& v : h) v = r.normal();
            for (int j = 0; j < 32; j += 3) h[j] = bits(0x7fffffu);
            one(h, "denormals among normals");
            for (int j = 0; j < 32; ++j) h[j] = bits(1u + (uint32_t) j * 4u);
            h[0] = ref::H_AMAX_MIN;
            h[9] = -ref::H_AMAX_MIN;   // the smallest normal amax: its scale amax / 127 is itself denormal
            one(h, "the smallest normal amax (a denormal scale)");
        }
        if (!bad)
            ok("h blocks: AVX2 = twin on " + std::to_string(n) +
               " blocks (ties away from zero; a non-finite or denormal h saturates to the int8 range and a NaN reads as 0 both twins)");
    }
    {   // q8_1 rows' scales, extremes and f16 subnormal scales included
        const int kb = 160;
        std::vector<uint8_t> row((size_t) kb * 36);
        for (int b = 0; b < kb; ++b) {
            uint8_t* blk = row.data() + (size_t) b * 36;
            const uint16_t hd = b % 7 == 0 ? (uint16_t) (1 + r.below(1023)) : ref::float_to_half(r.uni() * 0.1f);
            std::memcpy(blk, &hd, 2);
            for (int j = 0; j < 32; ++j) blk[4 + j] = (uint8_t) (int8_t) (b % 5 == 0 ? (j % 2 ? 127 : -127) : r.below(255) - 127);
        }
        std::vector<float> d((size_t) kb);
        kern::prep_row(row.data(), kb, d.data());
        int bad = 0;
        for (int b = 0; b < kb; ++b) {
            const uint8_t* blk = row.data() + (size_t) b * 36;
            uint16_t hd;
            std::memcpy(&hd, blk, 2);
            const float dr = ref::half_to_float(hd);
            if (std::memcmp(&dr, &d[(size_t) b], 4) && bad++ < 3) fail("q8_1 row block " + std::to_string(b));
        }
        if (!bad) ok("q8_1 rows: scales as the twin's on " + std::to_string(kb) + " blocks");
    }
}

// ---------------------------------------------------------------- models: shapes, random experts, arenas
struct Src {
    std::vector<uint8_t> gate, up, down;   // the GGUF's layouts
};
void rand_mx(std::vector<uint8_t>& v, size_t blocks, Rng& r, int e0, int e1) {
    v.resize(blocks * 17);
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* p = v.data() + b * 17;
        p[0] = (uint8_t) (e0 + r.below(e1 - e0 + 1));
        for (int j = 1; j < 17; j += 4) {
            const uint32_t w = r.u32();
            for (int k = 0; k < 4 && j + k < 17; ++k) p[j + k] = (uint8_t) (w >> (8 * k));
        }
    }
}

struct Model {
    const char* name = "";
    ExpertShape s;
    float lim = 0;
    int layers = 0, slots = 0;
    std::vector<Src> src;                    // [layer * slots + slot]
    std::vector<std::vector<int>> expert;    // [layer][slot]: the expert it holds
    std::vector<LayerKinds> kinds = {};      // [layer]: its matrices (none: MXFP4 all)
    const Src& of(int l, int sl) const { return src[(size_t) (l * slots + sl)]; }
};

// rows of `cols` values of an i-quant, random bits, d so that a product of random x comes out near the activation's range
void rand_iq(std::vector<uint8_t>& v, iq::Kind k, int rows, int cols, Rng& r) {
    const size_t one = (size_t) iq::block_bytes(k);
    v.resize((size_t) rows * cols / iq::BLOCK * one);
    for (uint8_t& x : v) x = (uint8_t) r.u32();
    for (size_t b = 0; b < v.size(); b += one) {
        const uint16_t d = (uint16_t) ((k == iq::Kind::IQ3_S ? 0x0400 : 0x0c00) + r.below(0x800) + (r.below(2) << 15));
        std::memcpy(&v[b], &d, 2);
    }
}

Model make_model(const char* name, const ExpertShape& s, float lim, int layers, int slots, uint64_t seed, const std::vector<LayerKinds>& kinds = {}) {
    Model M;
    M.name = name;
    M.s = s;
    M.lim = lim;
    M.layers = layers;
    M.slots = slots;
    M.kinds = kinds;
    Rng r(seed);
    for (int l = 0; l < layers; ++l) {
        std::vector<int> ids((size_t) s.nexp);
        for (int e = 0; e < s.nexp; ++e) ids[(size_t) e] = e;
        for (int e = s.nexp - 1; e > 0; --e) std::swap(ids[(size_t) e], ids[(size_t) r.below(e + 1)]);
        M.expert.emplace_back(ids.begin(), ids.begin() + slots);
        for (int sl = 0; sl < slots; ++sl) {
            Src x;
            if (!kinds.empty()) {
                const LayerKinds& k = kinds[(size_t) l];
                for (auto* m : {&x.gate, &x.up})
                    k.gu == iq::Kind::MXFP4 ? rand_mx(*m, (size_t) s.ff * s.kb(), r, 118, 123) : rand_iq(*m, k.gu, s.ff, s.k_in, r);
                k.dn == iq::Kind::MXFP4 ? rand_mx(x.down, (size_t) s.n_out * s.nb(), r, 118, 123) : rand_iq(x.down, k.dn, s.n_out, s.ff, r);
                M.src.push_back(std::move(x));
                continue;
            }
            if (s.gated) rand_mx(x.gate, (size_t) s.ff * s.kb(), r, 118, 123);
            rand_mx(x.up, (size_t) s.ff * s.kb(), r, 118, 123);
            rand_mx(x.down, (size_t) s.n_out * s.nb(), r, 118, 123);
            // blocks of nothing but the largest value, or the smallest: with the like in x (make_batch), the kernels' largest sums
            for (auto* m : {&x.gate, &x.up, &x.down})
                for (size_t b = 0; b * 17 < m->size(); ++b)
                    if (b % 11 < 2) std::memset(m->data() + b * 17 + 1, b % 11 ? 0x77 : 0xff, 16);
            M.src.push_back(std::move(x));
        }
    }
    return M;
}

std::unique_ptr<NumaArena> make_arena(const Model& M, const std::vector<int>& nodes, const AllocOpts& opts = {}) {
    auto A = std::make_unique<NumaArena>(M.s, nodes, std::vector<int>((size_t) M.layers, M.slots), opts, M.kinds);
    for (int l = 0; l < M.layers; ++l)
        for (int sl = 0; sl < M.slots; ++sl) {
            const Src& x = M.of(l, sl);
            A->fill(l, sl, M.s.gated ? x.gate.data() : nullptr, x.up.data(), x.down.data());
            A->set_slot(l, M.expert[(size_t) l][(size_t) sl], sl);
        }
    return A;
}

void test_arena(const Model& M, const NumaArena& A) {
    const ExpertShape& s = M.s;
    const size_t rb = s.row_bytes_in(), rd = s.row_bytes_ff();
    int bad = 0;
    int cover = 0;
    for (int p = 0; p < A.parts(); ++p) {
        if (A.b0(p) != cover) fail(std::string(M.name) + " arena: part " + std::to_string(p) + " starts at block " + std::to_string(A.b0(p)));
        cover = A.b1(p);
        for (int l = 0; l < M.layers; ++l) {
            for (int m = NumaArena::GATE; m <= NumaArena::DOWN; ++m) {
                if (!A.has(m)) continue;
                if (A.span(p, l, m) != A.unit(p, l, m, 0, 0) || A.span_bytes(p, l, m) != (size_t) A.nbp(p) * A.slots(l) * A.unit_bytes(m))
                    fail("span of part " + std::to_string(p) + " layer " + std::to_string(l));
                if (l + 1 < M.layers && m == NumaArena::DOWN && A.unit(p, l, m, A.nbp(p) - 1, A.slots(l) - 1) + A.unit_bytes(m) > A.unit(p, l + 1, NumaArena::GATE + !A.has(NumaArena::GATE), 0, 0))
                    fail("layer " + std::to_string(l) + "'s units overlap the next layer's");
            }
            for (int sl = 0; sl < M.slots; ++sl) {
                const Src& x = M.of(l, sl);
                for (int b = 0; b < A.nbp(p); ++b) {
                    const size_t off = (size_t) (A.b0(p) + b) * 32 * rb;
                    if (s.gated && std::memcmp(A.unit(p, l, NumaArena::GATE, b, sl), x.gate.data() + off, 32 * rb) && bad++ < 3)
                        fail("gate unit differs from its expert's rows");
                    if (std::memcmp(A.unit(p, l, NumaArena::UP, b, sl), x.up.data() + off, 32 * rb) && bad++ < 3) fail("up unit differs");
                    const uint8_t* u = A.unit(p, l, NumaArena::DOWN, b, sl);
                    for (int n = 0; n < s.n_out; ++n)
                        if (std::memcmp(u + (size_t) n * 17, x.down.data() + (size_t) n * rd + (size_t) (A.b0(p) + b) * 17, 17) && bad++ < 3)
                            fail("down unit row " + std::to_string(n) + " differs");
                }
            }
        }
    }
    if (cover != s.nb()) fail(std::string(M.name) + " arena: parts cover blocks to " + std::to_string(cover) + " of " + std::to_string(s.nb()));
    if (!bad) ok(std::string(M.name) + " arena, " + std::to_string(A.parts()) + " part(s): every unit holds its expert's bytes");
}

void test_slots(NumaArena& A) {
    const int e0 = A.expert_of(0, 0), e1 = A.expert_of(0, 1);
    bool threw = false;
    try {
        A.set_slot(0, e1, 0);   // slot 0 holds e0
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) fail("set_slot: a slot holding another expert was given away");
    A.set_slot(0, e0, -1);
    if (A.slot_of(0, e0) != -1 || A.expert_of(0, 0) != -1) fail("set_slot: clearing");
    A.set_slot(0, e1, 0);   // e1 moves from slot 1 to slot 0
    if (A.slot_of(0, e1) != 0 || A.expert_of(0, 1) != -1 || A.expert_of(0, 0) != e1) fail("set_slot: moving an expert");
    A.set_slot(0, e1, 1);
    A.set_slot(0, e0, 0);
    if (A.slot_of(0, e0) != 0 || A.slot_of(0, e1) != 1) fail("set_slot: back");
    ok("slot table: give, refuse, clear, move");
}

void test_paced_touch(int node) {
    const auto partial = placement_status({1, 0, -ENOENT, -EBUSY, -EFAULT, -EBUSY}, 1);
    if (partial.checked || partial.ok() || partial.pages != 6 || partial.on_node != 1 || partial.elsewhere != 1 ||
        partial.absent != 1 || partial.unknown != 3 || partial.detail.find("err" + std::to_string(EBUSY) + "=2 ") == std::string::npos)
        fail("mixed page statuses or raw error histogram");
    const auto errors = placement_status({-EFAULT, -EACCES, -1, std::numeric_limits<int>::min()}, 0);
    if (errors.checked || errors.ok() || errors.unknown != 4 || errors.absent) fail("all page errors");
    const auto absent = placement_status({-ENOENT, -ENOENT}, 0);
    if (!absent.checked || absent.ok() || absent.absent != 2 || absent.unknown) fail("confirmed absence");
    if (!placement_status({1, 1}, 1).ok() || placement_status({}, 1).checked || placement_status({0, 1}, 1).ok())
        fail("local, empty or remote status");
    if (!fails) ok("move_pages status accounting: local, remote, absent, unknown and raw errors");
    using fnx::ds41::cold_alloc_options;
    const char* var = "FNX_DS41_PACED_TOUCH";
    const bool had = std::getenv(var) != nullptr;
    const std::string prev = had ? std::getenv(var) : "";
    unsetenv(var);
    if (cold_alloc_options().paced_parts || AllocOpts{}.paced_parts) fail("paced by default");
    setenv(var, "0", 1);
    if (cold_alloc_options().paced_parts) fail("paced when disabled");
    for (const char* v : {"", "1x", "2", "-1"}) {
        setenv(var, v, 1);
        bool refused = false;
        try { (void) cold_alloc_options(); } catch (const std::runtime_error&) { refused = true; }
        if (!refused) fail("paced accepted an invalid flag");
    }
    setenv(var, "1", 1);
    AllocOpts opts = cold_alloc_options();
    if (had) setenv(var, prev.c_str(), 1);
    else unsetenv(var);
    if (!opts.paced_parts) fail("paced flag ignored");
    opts.hugetlb = false;
    opts.thp = false;
    cpu_set_t before{}, after{};
    if (sched_getaffinity(0, sizeof before, &before)) fail("affinity before paced allocation");
    // Three blocks divided 2+1. Only the first part has a second, short step.
    ExpertShape shape{512, 96, 512, 1300};
    {
        NumaArena a(shape, {node, node}, {0, 1300}, opts);
        if (a.mem(0).bytes <= (64u << 20) || a.mem(1).bytes >= (64u << 20)) fail("paced test geometry");
        for (int p : {0, 1}) {
            const NodeMem& m = a.mem(p);
            std::vector<unsigned char> pages(m.bytes / 4096);
            if (mincore(m.p, m.bytes, pages.data())) fail("paced mincore");
            if (std::any_of(pages.begin(), pages.end(), [](unsigned char v) { return !(v & 1); }))
                fail("paced skipped pages");
            const auto* bytes = (const unsigned char*) m.p;
            if (std::any_of(bytes, bytes + m.bytes, [](unsigned char v) { return v != 0; })) fail("paced not zeroed");
        }
    }
    bool refused = false;
    try { NumaArena bad(shape, {node, -1}, {1}, opts); } catch (const std::runtime_error&) { refused = true; }
    if (!refused) fail("paced accepted a bad second part");
    const Model m = make_model("paced", shape, 10.0f, 2, 4, 771);
    for (int parts : {1, 2, 3}) {
        auto a = make_arena(m, std::vector<int>((size_t) parts, node), opts);
        test_arena(m, *a);
        test_slots(*a);
    }
    shape.ff = 160;
    const Model m4 = make_model("paced four", shape, 10.0f, 2, 4, 772);
    test_arena(m4, *make_arena(m4, {node, node, node, node}, opts));
    if (sched_getaffinity(0, sizeof after, &after) || !CPU_EQUAL(&before, &after)) fail("paced changed caller affinity");
    if (!fails) ok("paced first touch: flags, uneven multi-step residency, zero fill, bad node, reuse, caller affinity");
}

void test_placement(const NumaArena& A, const char* what) {
    for (int p = 0; p < A.parts(); ++p) {
        const Placement pl = A.placement(p);
        const NodeMem& m = A.mem(p);
        const std::string tag = std::string(what) + " part " + std::to_string(p) + " (node " + std::to_string(A.node(p)) + ")";
        if (!m.mbind) not_checked(tag + ": mbind (refused: " + m.mbind_err + "); the first touch from the node's CPUs placed the pages");
        if (!pl.checked) {
            not_checked(tag + ": where its pages are (" + pl.method + ")");
            continue;
        }
        if (!pl.ok()) fail(tag + ": pages off the node: " + pl.detail + " by " + pl.method);
        else ok(tag + ": every page on its node (" + pl.method + ": " + pl.detail + "), " + std::to_string(pl.huge_bytes >> 20) + " MiB on huge pages");
    }
}

// ---------------------------------------------------------------- batches
struct TB {
    int layer = 0, T = 0;
    std::vector<MbEnt> ent;
    std::vector<int> slot;
    std::vector<float> x;      // [T][k_in], the f32 rows
    std::vector<uint8_t> xq;   // [T] q8_1 rows
    std::string what;
};

TB make_batch(const Model& M, Rng& r, int layer, int T, const std::vector<int>& nrows, const std::string& what, float xscale = 1.0f) {
    TB b;
    b.layer = layer;
    b.T = T;
    b.what = what;
    const int ne = (int) nrows.size();
    std::vector<int> sl((size_t) M.slots);
    for (int i = 0; i < M.slots; ++i) sl[(size_t) i] = i;
    for (int i = M.slots - 1; i > 0; --i) std::swap(sl[(size_t) i], sl[(size_t) r.below(i + 1)]);
    for (int i = 0; i < ne; ++i) {
        MbEnt e{};
        e.expert = M.expert[(size_t) layer][(size_t) sl[(size_t) i]];
        e.n = nrows[(size_t) i];
        std::vector<int> rows((size_t) T);
        for (int t = 0; t < T; ++t) rows[(size_t) t] = t;
        for (int t = T - 1; t > 0; --t) std::swap(rows[(size_t) t], rows[(size_t) r.below(t + 1)]);
        for (int k = 0; k < e.n; ++k) {
            e.row[k] = (uint8_t) rows[(size_t) k];
            e.w[k] = 0.05f + 0.5f * r.uni();
        }
        b.ent.push_back(e);
        b.slot.push_back(sl[(size_t) i]);
    }
    const size_t qr = (size_t) M.s.kb() * 36;
    b.x.resize((size_t) T * M.s.k_in);
    b.xq.resize((size_t) T * qr);
    for (int t = 0; t < T; ++t) {
        const float sc = xscale * (t % 3 == 2 ? 4.0f : 1.0f);   // some rows past the SwiGLU clamp
        for (int k = 0; k < M.s.k_in; ++k) b.x[(size_t) t * M.s.k_in + k] = (k / 32) % 7 < 2 ? ((k / 32) % 7 ? 0.5f : -0.5f) * sc : r.normal() * sc;
        ref::q81_row(&b.x[(size_t) t * M.s.k_in], M.s.k_in, b.xq.data() + (size_t) t * qr);
    }
    return b;
}

constexpr uint32_t SENTINEL = 0x7fc0deadu;

struct Out {
    std::vector<float> v;   // [parts][MB_ROWS][n_out]
    uint32_t mask = 0;
};

Out reference(const Model& M, const NumaArena& A, const TB& b) {
    Out o;
    const size_t no = (size_t) M.s.n_out;
    o.v.assign((size_t) A.parts() * MB_ROWS * no, 0.0f);
    std::vector<ref::Expert> ex;
    for (size_t i = 0; i < b.ent.size(); ++i) {
        const Src& x = M.of(b.layer, b.slot[i]);
        ex.push_back({M.s.gated ? x.gate.data() : nullptr, x.up.data(), x.down.data()});
    }
    int b0[MB_MAX_PARTS], b1[MB_MAX_PARTS];
    float* out[MB_MAX_PARTS];
    for (int p = 0; p < A.parts(); ++p) {
        b0[p] = A.b0(p);
        b1[p] = A.b1(p);
        out[p] = o.v.data() + (size_t) p * MB_ROWS * no;
    }
    const size_t qr = (size_t) M.s.kb() * 36;
    if (!M.kinds.empty())
        o.mask = ref::batch_of(M.s.n_out, A.parts(), b.ent.data(), (int) b.ent.size(), out, no, [&](int p, int i, int t, float* y) {
            ref::iq_expert_part(M.s, M.kinds[(size_t) b.layer], M.lim, ex[(size_t) i], b.xq.data() + (size_t) t * qr, b0[p], b1[p], kern::iq_tabs(), y);
        });
    else o.mask = ref::batch(M.s, M.lim, A.parts(), b0, b1, b.xq.data(), qr, b.ent.data(), (int) b.ent.size(), ex.data(), out, no);
    return o;
}

Out run_pool(CpuPool& pool, const Model& M, const TB& b, const std::vector<int>& order, bool sum = false) {
    Out o;
    const size_t no = (size_t) M.s.n_out;
    float sv;
    std::memcpy(&sv, &SENTINEL, 4);
    o.v.assign((size_t) pool.parts() * MB_ROWS * no, sv);
    std::vector<MbEnt> ent;
    std::vector<int> slot;
    for (int i : order) {
        ent.push_back(b.ent[(size_t) i]);
        slot.push_back(b.slot[(size_t) i]);
    }
    Batch bt;
    bt.layer = b.layer;
    bt.nrows = b.T;
    bt.xq = b.xq.data();
    bt.xq_row = (size_t) M.s.kb() * 36;
    bt.ent = ent.data();
    bt.slot = slot.data();
    bt.nent = (int) ent.size();
    bt.lim = M.lim;
    for (int p = 0; p < pool.parts(); ++p) bt.out[p] = o.v.data() + (size_t) p * MB_ROWS * no;
    bt.out_stride = no;
    bt.sum = sum;
    o.mask = pool.run(bt);
    return o;
}

// rows in the mask bit for bit; the rest untouched
bool compare(const Out& got, const Out& want, int parts, size_t no, std::string& why) {
    if (got.mask != want.mask) {
        why = "rows mask " + std::to_string(got.mask) + ", want " + std::to_string(want.mask);
        return false;
    }
    for (int p = 0; p < parts; ++p)
        for (int t = 0; t < MB_ROWS; ++t) {
            const float* g = got.v.data() + ((size_t) p * MB_ROWS + t) * no;
            const float* w = want.v.data() + ((size_t) p * MB_ROWS + t) * no;
            size_t at = 0;
            if (want.mask >> t & 1) {
                if (!same_bits(g, w, no, &at)) {
                    char buf[160];
                    std::snprintf(buf, sizeof buf, "part %d row %d value %zu: %.9g, reference %.9g", p, t, at, g[at], w[at]);
                    why = buf;
                    return false;
                }
            } else {
                for (size_t i = 0; i < no; ++i)
                    if (std::memcmp(&g[i], &SENTINEL, 4) != 0) {
                        why = "part " + std::to_string(p) + " row " + std::to_string(t) + " (no entry) was written";
                        return false;
                    }
            }
        }
    return true;
}

std::vector<TB> batches(const Model& M, uint64_t seed) {
    Rng r(seed);
    std::vector<TB> v;
    v.push_back(make_batch(M, r, 0, 1, {1}, "1 row, 1 expert"));
    v.push_back(make_batch(M, r, 1 % M.layers, 2, {2, 1}, "2 rows, 2 experts"));
    v.push_back(make_batch(M, r, 0, 4, {3, 1, 2, 4, 1}, "4 rows, 5 experts"));
    v.push_back(make_batch(M, r, 1 % M.layers, 16, {16, 9, 1, 5, 2, 12}, "16 rows, 6 experts (16 and 9 rows among them)"));
    v.push_back(make_batch(M, r, 0, 6, {1, 1, 1, 1, 1, 1, 1, 1}, "6 rows, 8 one-row experts"));
    return v;
}

void test_batches(const Model& M, NumaArena& A, const std::vector<TB>& bs, const std::vector<Out>& want, const std::vector<int>& thread_counts) {
    const size_t no = (size_t) M.s.n_out;
    const std::string tag = std::string(M.name) + ", " + std::to_string(A.parts()) + " part(s)";
    struct Cfg {
        int threads, gu_split, dn_rows, pf = 512, mix = 0;
    };
    std::vector<Cfg> cfgs;
    for (int th : thread_counts) cfgs.push_back({th, 0, 0});
    const int mid = thread_counts.size() > 2 ? thread_counts[2] : thread_counts.back();
    for (int sp : {1, 2, 4}) cfgs.push_back({mid, sp, 0});
    for (int dr : {8, 40, M.s.n_out}) cfgs.push_back({mid, 0, dr});
    cfgs.push_back({mid, 0, 0, 0, 0}), cfgs.push_back({mid, 0, 0, 3000, 2}), cfgs.push_back({mid, 2, 40, 16384, 3}), cfgs.push_back({mid, 1, 0, 2048, 8});
    for (const Cfg& c : cfgs) {
        PoolOpts po;
        po.threads = c.threads;
        po.gu_split = c.gu_split;
        po.dn_rows = c.dn_rows;
        po.pf = c.pf, po.mix = c.mix;
        po.spin_us = 2000;
        std::unique_ptr<CpuPool> pool;
        try {
            pool = std::make_unique<CpuPool>(A, po);
        } catch (const std::exception& e) {
            fail(tag + ": pool of " + std::to_string(c.threads) + " threads: " + e.what());
            continue;
        }
        int bad = 0, runs = 0;
        for (size_t i = 0; i < bs.size(); ++i) {
            const TB& b = bs[i];
            const int ne = (int) b.ent.size();
            std::vector<std::vector<int>> orders;
            std::vector<int> id((size_t) ne);
            for (int k = 0; k < ne; ++k) id[(size_t) k] = k;
            orders.push_back(id);
            std::vector<int> rev(id.rbegin(), id.rend());
            orders.push_back(rev);
            Rng r(1000 + i);
            std::vector<int> sh = id;
            for (int k = ne - 1; k > 0; --k) std::swap(sh[(size_t) k], sh[(size_t) r.below(k + 1)]);
            orders.push_back(sh);
            for (const auto& ord : orders) {
                const Out got = run_pool(*pool, M, b, ord);
                ++runs;
                std::string why;
                if (!compare(got, want[i], A.parts(), no, why) && bad++ < 3)
                    fail(tag + ", " + std::to_string(c.threads) + " threads, gu_split " + std::to_string(c.gu_split) + ", dn_rows " +
                         std::to_string(c.dn_rows) + ", " + b.what + ": " + why);
            }
        }
        if (!bad)
            ok(tag + ": " + std::to_string(runs) + " runs bit for bit as the reference at " + std::to_string(c.threads) + " threads/part" +
               (c.gu_split ? ", gu_split " + std::to_string(c.gu_split) : "") + (c.dn_rows ? ", dn_rows " + std::to_string(c.dn_rows) : "") +
               (c.mix ? ", " + std::to_string(c.mix) + " entries taking turns, prefetch " + std::to_string(c.pf) : "") + " (entries in 3 orders)");
    }
}

// This is the loader's actual flag parser. Only DS41 make_runtime selects this layout.
void test_pack8_config() {
    using fnx::ds41::pack8_option;
    const char* flag = "FNX_DS41_CPU_PACK8";
    const char* admit = "FNX_TIER_ADMIT";
    const bool had_flag = std::getenv(flag), had_admit = std::getenv(admit);
    const std::string old_flag = had_flag ? std::getenv(flag) : "", old_admit = had_admit ? std::getenv(admit) : "";
    auto refuse = [&](bool full, const char* pf) {
        try { (void) pack8_option(full, pf); }
        catch (const std::runtime_error&) { return; }
        fail("accepted incompatible CPU packing");
    };
    unsetenv(flag);
    unsetenv(admit);
    if (pack8_option(true, nullptr) || AllocOpts{}.pack8) fail("packing on by default");
    setenv(flag, "0", 1);
    if (pack8_option(false, "fast")) fail("packing on when disabled");
    setenv(flag, "1", 1);
    if (!pack8_option(true, nullptr)) fail("packing refused with nothing said about the older admission");
    setenv(admit, "1", 1);
    refuse(true, nullptr);
    refuse(true, "simple");
    setenv(admit, "0", 1);
    refuse(false, nullptr);
    refuse(true, "fast");
    if (!pack8_option(true, nullptr) || !pack8_option(true, "simple")) fail("packing flag ignored");
    for (const char* v : {"", "2", "-1", "0x1"}) {
        setenv(flag, v, 1);
        refuse(true, nullptr);
    }
    if (had_flag) setenv(flag, old_flag.c_str(), 1);
    else unsetenv(flag);
    if (had_admit) setenv(admit, old_admit.c_str(), 1);
    else unsetenv(admit);
    for (int k = 0; k < 256; k += 8) {
        uint8_t b[8];
        float y[8];
        for (int i = 0; i < 8; ++i) b[i] = (uint8_t) (k + i);
        kern::packed_scales(b, y);
        for (int i = 0; i < 8; ++i) {
            const float expected = ref::e8_half(b[i]);
            if (std::memcmp(y + i, &expected, 4)) fail("packed E8M0 scale " + std::to_string(k + i));
        }
    }
    if (!fails) ok("frozen CPU packing flags and all 256 scale bit patterns");
}

// Compare the two actual fills at each original block, including the down transpose.
void test_pack8_layout(const NumaArena& old, const NumaArena& packed) {
    const auto& s = old.shape();
    if (!packed.packed8() || old.packed8()) fail("cold arena layout flag");
    for (int p = 0; p < old.parts(); ++p) {
        if (old.part_bytes(p) != packed.part_bytes(p)) fail("packing changed part size");
        for (int l = 0; l < old.layers(); ++l)
            for (int m = NumaArena::GATE; m <= NumaArena::DOWN; ++m)
                for (int b = 0; b < old.nbp(p); ++b)
                    for (int sl = 0; sl < old.slots(l); ++sl) {
                        const auto* a = old.unit(p, l, m, b, sl);
                        const auto* q = packed.unit(p, l, m, b, sl);
                        const int nr = m == NumaArena::DOWN ? s.n_out : 32;
                        const int nk = m == NumaArena::DOWN ? 1 : s.kb();
                        for (int r = 0; r < nr; ++r)
                            for (int k = 0; k < nk; ++k) {
                                const auto* blk = a + (r * nk + k) * 17;
                                const auto* tile = q + ((r / 8) * nk + k) * 136;
                                const int index[8] = {0, 2, 4, 6, 1, 3, 5, 7};
                                if (tile[r % 8] != blk[0] || std::memcmp(tile + 8 + index[r % 8] * 16, blk + 1, 16)) {
                                    fail("packed codes or scale differ");
                                    return;
                                }
                            }
                    }
    }
    if (!fails) ok("all G/U/D packed blocks match native bytes, same sizes");
}

void test_pack8(int node, const ExpertShape& ds) {
    test_pack8_config();
    auto M = make_model("DS41 packed CPU", ds, 10.f, 2, 8, 51);
    auto bs = batches(M, 52);
    Rng r(53);
    bs.push_back(make_batch(M, r, 1, 16, {7, 6, 14, 15, 8}, "all activation group widths"));
    // Fill all 32 rows in all six picks. Exercises bit 31, the fourth
    // activation group and 192 actual entry rows in both NUMA layouts.
    bs.push_back(make_batch(M, r, 1, 32, {32, 32, 32, 32, 32, 32}, "full wide prompt"));
    bs.push_back(make_batch(M, r, 1, 32, {17, 31, 24, 25, 23, 1}, "partial wide prompt groups"));
    for (int n : {1, 2}) {
        std::vector<int> nodes((size_t) n, node);
        AllocOpts opts;
        opts.hugetlb = false;
        auto plain = make_arena(M, nodes, opts);
        opts.pack8 = true;
        auto packed = make_arena(M, nodes, opts);
        test_pack8_layout(*plain, *packed);
        std::vector<Out> want;
        for (const auto& b : bs) want.push_back(reference(M, *plain, b));
        test_batches(M, *packed, bs, want, {1, 2});
        for (auto* a : {plain.get(), packed.get()}) {
            PoolOpts po;
            po.threads = 2;
            po.pf = 0;
            CpuPool pool(*a, po);
            for (size_t i = 0; i < bs.size(); ++i) {
                std::vector<int> ids;
                for (int j = (int) bs[i].ent.size(); j > 0; --j) ids.push_back(j - 1);
                std::string why;
                if (!compare(run_pool(pool, M, bs[i], ids), want[i], n, ds.n_out, why)) fail("no prefetch: " + why);
            }
        }
    }
}

// back-to-back batches through one pool with more threads than the box has CPUs, its workers sleeping after every
// batch (spin 0) and spinning (spin 20 ms): every handoff from a batch to the next under preemption, a
// worker waking late for a batch already done included; each result bit for bit
void test_back_to_back(const Model& M, NumaArena& A, const std::vector<TB>& bs, const std::vector<Out>& want, int rounds) {
    const size_t no = (size_t) M.s.n_out;
    const std::string tag = std::string(M.name) + ", " + std::to_string(A.parts()) + " part(s), back to back";
    const int pick[4] = {0, 1, 0, 4};   // the small batches: 1 row x 1 expert, 2 x 2, 1 x 1, 6 rows x 8 one-row experts
    for (int spin : {0, 20000}) {
        PoolOpts po;
        po.threads = 18;
        po.spin_us = spin;
        CpuPool pool(A, po);
        int bad = 0, runs = 0;
        for (int k = 0; k < rounds; ++k) {
            const int i = pick[k % 4];
            const TB& b = bs[(size_t) i];
            std::vector<int> id(b.ent.size());
            for (size_t q = 0; q < id.size(); ++q) id[q] = (int) q;
            const Out got = run_pool(pool, M, b, id);
            ++runs;
            std::string why;
            if (!compare(got, want[(size_t) i], A.parts(), no, why) && bad++ < 3)
                fail(tag + ", workers spinning " + std::to_string(spin) + " us, batch " + std::to_string(k) + ": " + why);
        }
        if (!bad)
            ok(tag + ": " + std::to_string(runs) + " batches bit for bit, 18 threads a part, workers spinning " + std::to_string(spin) + " us");
    }
}

// Batch::sum: the first part's rows are the two parts' sums, whichever of them came last to a band; nothing where no row has an entry. Alone, and beside a batch that wants its parts by themselves
void test_sum(const Model& M, NumaArena& A, const std::vector<TB>& bs, const std::vector<Out>& want, int rounds) {
    const size_t no = (size_t) M.s.n_out, half = (size_t) MB_ROWS * no;
    const std::string tag = std::string(M.name) + ", two parts, their sum";
    std::vector<Out> sums = want;
    for (Out& o : sums)
        for (size_t i = 0; i < half; ++i) o.v[i] += o.v[half + i];
    int bad = 0, runs = 0;
    const auto check = [&](const Out& got, const Out& w, int parts, const std::string& what) {
        std::string why;
        ++runs;
        if (!compare(got, w, parts, no, why) && bad++ < 3) fail(tag + ", " + what + ": " + why);
    };
    for (const auto& [threads, bands] : {std::pair<int, int>{1, 0}, {4, 0}, {9, 8}, {18, 0}, {18, M.s.n_out}}) {
        PoolOpts po;
        po.threads = threads, po.dn_rows = bands, po.max_batches = 2;
        CpuPool pool(A, po);
        for (int k = 0; k < rounds; ++k) {
            const size_t i = (size_t) k % bs.size();
            std::vector<int> id(bs[i].ent.size());
            for (size_t q = 0; q < id.size(); ++q) id[q] = (int) q;
            check(run_pool(pool, M, bs[i], id, true), sums[i], 1, std::to_string(threads) + " threads, batch " + std::to_string(k));
        }
        // two batches of a layer in one run, one of them with the sum
        for (const bool first : {true, false}) {
            Out got[2];
            Batch b[2];
            const size_t which[2] = {0, 2};
            float sv;
            std::memcpy(&sv, &SENTINEL, 4);
            for (int q = 0; q < 2; ++q) {
                const TB& t = bs[which[q]];
                got[q].v.assign(2 * half, sv);
                b[q].layer = t.layer, b[q].nrows = t.T, b[q].xq = t.xq.data(), b[q].xq_row = (size_t) M.s.kb() * 36, b[q].ent = t.ent.data(), b[q].slot = t.slot.data(), b[q].nent = (int) t.ent.size(), b[q].lim = M.lim;
                b[q].out[0] = got[q].v.data(), b[q].out[1] = got[q].v.data() + half, b[q].out_stride = no, b[q].sum = first == (q == 0);
            }
            uint32_t masks[2];
            pool.run(b, 2, masks);
            for (int q = 0; q < 2; ++q) got[q].mask = masks[q], check(got[q], b[q].sum ? sums[which[q]] : want[which[q]], b[q].sum ? 1 : 2, "beside another batch");
        }
    }
    if (!bad) ok(tag + ": " + std::to_string(runs) + " batches bit for bit");
}

// CpuPool::warm: guesses, good, bad and out of range, before and between batches change no bit of them; one left alone reads
// every byte of its experts and no more
void test_warm(const Model& M, NumaArena& A, const std::vector<TB>& bs, const std::vector<Out>& want, int rounds) {
    const size_t no = (size_t) M.s.n_out;
    const std::string tag = std::string(M.name) + ", " + std::to_string(A.parts()) + " part(s), guesses";
    PoolOpts po;
    po.threads = 6;
    po.spin_us = 5000000;   // a guess wakes no worker that has gone to sleep
    CpuPool pool(A, po);
    Rng r(77);
    int bad = 0;
    for (int k = 0; k < rounds; ++k) {
        for (uint32_t g = r.u32() % 4; g-- > 0;) {
            int slot[10];
            for (int& s : slot) s = (int) (r.u32() % 12) - 2;   // the layers have eight
            pool.warm((int) (r.u32() % (uint32_t) (A.layers() + 2)) - 1, slot, 1 + (int) (r.u32() % 10));
            if (r.u32() % 2) std::this_thread::sleep_for(std::chrono::microseconds(r.u32() % 300));
        }
        const size_t i = r.u32() % bs.size();
        std::vector<int> id(bs[i].ent.size());
        for (size_t q = 0; q < id.size(); ++q) id[q] = (int) q;
        std::string why;
        if (!compare(run_pool(pool, M, bs[i], id), want[i], A.parts(), no, why) && bad++ < 3) fail(tag + ", batch " + std::to_string(k) + ": " + why);
    }
    if (!bad) ok(tag + ": " + std::to_string(rounds) + " batches bit for bit among them");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));   // the last one's readers are back
    for (int layer = 0; layer < A.layers(); ++layer)
        for (const std::vector<int>& slots : {std::vector<int>{3}, {5, 1, 4}, {-1, 2, 99}}) {
            size_t held = 0, expert = 0;
            for (int s : slots) held += s >= 0 && s < A.slots(layer);
            for (int p = 0; p < A.parts(); ++p)   // (a block of down's scales that two parts share is read in both)
                for (int m = NumaArena::GATE; m <= NumaArena::DBLK; ++m)
                    if (A.has(m)) expert += (size_t) A.units(p, m) * A.unit_bytes(layer, m);
            const uint64_t before = pool.warmed();
            pool.warm(layer, slots.data(), (int) slots.size());
            for (int w = 0; w < 2000 && pool.warmed() - before < held * expert; ++w) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (pool.warmed() - before != held * expert)
                fail(tag + ": " + std::to_string(pool.warmed() - before) + " bytes read for " + std::to_string(held) + " experts of " + std::to_string(expert));
        }
    if (!fails) ok(tag + ": one left alone reads its experts whole");
}

void test_guess() {
    using fnx::ds41::ExpertGuess;
    const auto any = [](int) { return true; };
    const auto is = [&](const char* what, ExpertGuess& g, uint32_t tag, int layer, int most, const std::vector<int>& want, auto cold) {
        int e[8];
        const int n = g.guess(tag, layer, most, e, cold);
        if (std::vector<int>(e, e + n) != want) fail(std::string("expert guesses: ") + what);
    };
    const auto ent = [](int expert, std::vector<int> rows) {
        MbEnt e{};
        e.expert = expert;
        e.n = (int) rows.size();
        for (size_t k = 0; k < rows.size(); ++k) e.row[k] = (uint8_t) rows[k];
        return e;
    };
    const int before = fails;
    ExpertGuess g(3, 16, 100, {1.f, 2.f, 0.1f});   // no two scores below are close
    if (g.fresh()) fail("expert guesses: a window before any");
    is("nothing seen, something named", g, 5, 1, 4, {}, any);
    g.window(5, {7, 8, 7});
    if (g.fresh() != 5 || g.fresh()) fail("expert guesses: a window is new once");
    const std::vector<MbEnt> a{ent(9, {1}), ent(3, {0, 2})};
    g.learn(5, 1, a.data(), 2);
    g.window(6, {7});
    is("the token's own first, then the last window's", g, 6, 1, 4, {3, 9}, any);
    is("no more than asked", g, 6, 1, 1, {3}, any);
    is("one in VRAM", g, 6, 1, 4, {9}, [](int e) { return e != 3; });
    is("another layer", g, 6, 2, 4, {}, any);
    const std::vector<MbEnt> b{ent(12, {0})};
    g.learn(6, 1, b.data(), 1);
    g.window(7, {8});
    is("what a token asked for long ago counts", g, 7, 1, 2, {9, 12}, any);
    g.window(8, {7});
    is("and what it asks for now replaces it", g, 8, 1, 1, {12}, any);
    g.restart();
    is("a window of the Engine before", g, 8, 1, 1, {12}, any);   // from the last request alone
    g.window(8, {8});
    is("a tag used again", g, 8, 1, 2, {9, 12}, any);
    is("layers and tags out of range", g, 0, 3, 4, {}, any);
    if (fails == before) ok("expert guesses: tokens, the last window, heat, VRAM and restarts");
}

// Which cores the parts of a node get, for every small node: all of them, each once, in order; with some spared the last ones of a part, but not its only one; and
// a part without any where there are fewer cores than parts. Then settings that an int cannot hold.
void test_part_cores() {
    const int before = fails;
    for (int nc = 0; nc <= 40; ++nc)
        for (int k = 1; k <= 5; ++k) {
            int next = 0;
            for (int i = 0; i < k; ++i) {
                const auto [a, b] = part_cores(nc, k, i, 0);
                if (a != next || b < a || b > nc || b - a != nc / k + (i < nc % k)) fail("part " + std::to_string(i) + " of " + std::to_string(k) + " on " + std::to_string(nc) + " cores: " + std::to_string(a) + " to " + std::to_string(b));
                next = b;
                for (int spare : {1, 2, 17, std::numeric_limits<int>::max()}) {
                    const auto [c, d] = part_cores(nc, k, i, spare);
                    if (c != a || d != (a == b ? a : std::max((long long) a + 1, (long long) b - spare))) fail("spare " + std::to_string(spare) + ", part " + std::to_string(i) + " of " + std::to_string(k) + " on " + std::to_string(nc) + " cores: to " + std::to_string(d));
                }
            }
            if (next != nc) fail(std::to_string(nc) + " cores in " + std::to_string(k) + " parts: " + std::to_string(next) + " given out");
        }
    for (const char* name : {"FNX_CPU_POOL_THREADS", "FNX_CPU_POOL_SPARE", "FNX_CPU_POOL_SPIN_US", "FNX_CPU_POOL_GU_SPLIT", "FNX_CPU_POOL_DN_ROWS", "FNX_CPU_POOL_PF", "FNX_CPU_POOL_MIX"})
        for (const char* v : {"4294967296", "-4294967296", "2147483648"}) {
            const char* was = std::getenv(name);
            const std::string old = was ? was : "";
            setenv(name, v, 1);
            bool refused = false;
            try { PoolOpts::from_env(); } catch (const std::runtime_error&) { refused = true; }
            was ? setenv(name, old.c_str(), 1) : unsetenv(name);
            if (!refused) fail(std::string(name) + "=" + v + " is taken for another number");
        }
    if (fails == before) ok("the parts' cores, and settings no int can hold");
}

// part p's worker CPUs as CpuPool::describe() lists them ("... 3 threads, workers on CPUs 18 19 20")
std::vector<int> described_cpus(const std::string& desc, int p) {
    const std::string head = "part " + std::to_string(p) + ":", key = "workers on CPUs";
    std::istringstream is(desc);
    for (std::string line; std::getline(is, line);)
        if (line.rfind(head, 0) == 0) {
            const size_t k = line.find(key);
            if (k == std::string::npos) return {};
            std::vector<int> v;
            for (std::istringstream ns(line.substr(k + key.size())); ns.peek() != EOF;) {
                int c;
                ns >> c;
                if (ns.fail()) break;
                v.push_back(c);
            }
            return v;
        }
    return {};
}

// the CPUs the caller hands the pool (PoolOpts::cpus, PoolOpts::caller_cpu), the knobs WP6 uses to keep cores for the
// engine's own threads: one list a part, the caller's CPU taken off part 0's list before its workers are pinned, and
// the wrap when a list holds fewer CPUs than the pool has workers. What they refuse is part of the contract too: a
// count of lists that is not the arena's, a CPU this process may not run on, and a part left with no CPU at all.
// Every pool built this way still computes the batches bit for bit
void test_pool_cpus(const Model& M, NumaArena& A, const std::vector<TB>& bs, const std::vector<Out>& want) {
    const size_t no = (size_t) M.s.n_out;
    const int P = A.parts();
    const std::string tag = std::string(M.name) + ", " + std::to_string(P) + " part(s), the caller's CPUs";
    const Topology topo = topology();
    const int node = A.node(0);
    bool one_node = true;
    for (int p = 1; p < P; ++p) one_node = one_node && A.node(p) == node;
    std::vector<int> cs;   // the part's node's CPUs this process may run on
    if (topo.has_node(node))
        for (const Core& c : topo.node_cores(node))
            for (int cpu : c.cpus) cs.push_back(cpu);
    if (!one_node) {   // (the lists below come from one node: parts on another would read across QPI by design here)
        not_checked(tag + ": its parts sit on " + std::to_string(A.parts()) + " different nodes (one list a part needs one node)");
        return;
    }
    if ((int) cs.size() < 3 * P + 2) {
        not_checked(tag + ": " + std::to_string(cs.size()) + " usable CPU(s) on node " + std::to_string(node));
        return;
    }
    int bad = 0, runs = 0;
    auto check = [&](CpuPool& pool, const std::string& what) {
        for (size_t i = 0; i < bs.size() && i < 2; ++i) {
            std::vector<int> id(bs[i].ent.size());
            for (size_t k = 0; k < id.size(); ++k) id[k] = (int) k;
            const Out got = run_pool(pool, M, bs[i], id);
            ++runs;
            std::string why;
            if (!compare(got, want[i], P, no, why) && bad++ < 3) fail(tag + ", " + what + ", " + bs[i].what + ": " + why);
        }
    };
    auto build = [&](const PoolOpts& po, const std::string& what) {
        try {
            return std::make_unique<CpuPool>(A, po);
        } catch (const std::exception& e) {
            if (bad++ < 3) fail(tag + ", " + what + ": the pool refused its own CPU lists: " + e.what());
            return std::unique_ptr<CpuPool>();
        }
    };
    auto want_cpus = [&](const std::vector<int>& got, const std::vector<int>& exp, const std::string& what) {
        if (got != exp && bad++ < 3)
            fail(tag + ", " + what + ": workers on " + [&] {
                std::string o;
                for (int c : got) o += " " + std::to_string(c);
                return o.empty() ? "(none)" : o;
            }() + ", want" + [&] {
                std::string o;
                for (int c : exp) o += " " + std::to_string(c);
                return o;
            }());
    };
    {   // one list a part, part 0's first CPU shared with the caller: its workers get the rest of the list, in order
        PoolOpts po;
        po.spin_us = 2000;
        const int per = (int) cs.size() / P;
        for (int p = 0; p < P; ++p)
            po.cpus.push_back(std::vector<int>(cs.begin() + (long) (p * per), cs.begin() + (long) (p * per + per)));
        po.caller_cpu = po.cpus[0][0];
        if (auto pool = build(po, "one list a part")) {
            if (pool->threads(0) != per) fail(tag + ", one list a part: " + std::to_string(pool->threads(0)) + " threads, want " + std::to_string(per));
            std::vector<int> exp(po.cpus[0].begin() + 1, po.cpus[0].end());   // the caller's CPU is off the workers'
            for (int p = 0; p < P; ++p) want_cpus(described_cpus(pool->describe(), p), p ? po.cpus[(size_t) p] : exp, "one list a part");
            check(*pool, "one list a part");
        }
    }
    {   // fewer CPUs in the list than workers: they wrap over it (after the caller's CPU is taken off), so a box can run
        // more threads than it has cores for this pool without the constructor inventing CPUs
        PoolOpts po;
        po.spin_us = 2000;
        po.threads = 4;
        po.caller_cpu = cs[0];
        for (int p = 0; p < P; ++p)
            po.cpus.push_back(std::vector<int>{cs[(size_t) p], cs[(size_t) (P + p)], cs[(size_t) (2 * P + p)]});
        if (auto pool = build(po, "a short list")) {
            if (pool->threads(0) != 4) fail(tag + ", a short list: " + std::to_string(pool->threads(0)) + " threads, want 4");
            const std::vector<int> exp{cs[(size_t) P], cs[(size_t) (2 * P)], cs[(size_t) P]};   // 3 workers over 2 CPUs
            want_cpus(described_cpus(pool->describe(), 0), exp, "a short list");
            for (int p = 1; p < P; ++p)
                want_cpus(described_cpus(pool->describe(), p),
                          std::vector<int>{cs[(size_t) p], cs[(size_t) (P + p)], cs[(size_t) (2 * P + p)], cs[(size_t) p]},
                          "a short list, part " + std::to_string(p));
            check(*pool, "a short list");
        }
    }
    {   // a caller CPU no part lists (the engine keeping a core of its own): the caller still counts as one of part 0's
        // threads, so part 0 pins one fewer worker and no CPU of a list is lost to it
        PoolOpts po;
        po.spin_us = 2000;
        po.caller_cpu = cs.back();
        for (int p = 0; p < P; ++p) po.cpus.push_back(std::vector<int>{cs[(size_t) (P + p)], cs[(size_t) (2 * P + p)]});
        if (auto pool = build(po, "a caller CPU off the lists")) {
            const std::vector<int> exp0(po.cpus[0].begin(), po.cpus[0].end() - 1);   // part 0: threads - 1 workers
            want_cpus(described_cpus(pool->describe(), 0), exp0, "a caller CPU off the lists");
            for (int p = 1; p < P; ++p)
                want_cpus(described_cpus(pool->describe(), p), po.cpus[(size_t) p], "a caller CPU off the lists, part " + std::to_string(p));
            check(*pool, "a caller CPU off the lists");
        }
    }
    {   // what they refuse
        int off = -1;   // a CPU this process may not run on
        std::vector<int> all;
        for (const auto& n : topo.cores)
            for (const Core& c : n) all.insert(all.end(), c.cpus.begin(), c.cpus.end());
        for (int i = 0; i < 8192 && off < 0; ++i)
            if (std::find(all.begin(), all.end(), i) == all.end()) off = i;
        const std::vector<int> one{cs[0]};
        struct No {
            const char* what;
            PoolOpts o;
        };
        std::vector<No> no;
        for (size_t n : {(size_t) P + 1, (size_t) P > 1 ? (size_t) P - 1 : (size_t) P + 3}) {
            No x{""};
            x.o.spin_us = 2000;
            x.o.cpus = std::vector<std::vector<int>>(n, one);
            x.what = n < (size_t) P ? "fewer CPU lists than parts" : "more CPU lists than parts";
            no.push_back(x);
        }
        if (off >= 0) {
            No x{"a CPU this process may not run on"};
            x.o.spin_us = 2000;
            x.o.cpus = std::vector<std::vector<int>>((size_t) P, one);
            x.o.cpus[0].push_back(off);
            no.push_back(x);
        } else {
            not_checked(tag + ": a CPU outside this process's affinity (none found below 8192)");
        }
        {
            No x{"part 0 left with no CPU for its workers once the caller's is taken off"};
            x.o.spin_us = 2000;
            x.o.threads = 2;
            x.o.caller_cpu = cs[0];
            x.o.cpus = std::vector<std::vector<int>>((size_t) P, one);   // part 0's only CPU is the caller's
            no.push_back(x);
        }
        int refused = 0;
        for (const No& x : no) {
            try {
                CpuPool pool(A, x.o);
                if (bad++ < 3) fail(tag + ": " + x.what + " was accepted");
            } catch (const std::exception& e) {
                ++refused;
                const std::string m = e.what();
                if (m.find("CPU") == std::string::npos && bad++ < 3)
                    fail(tag + ": " + x.what + ": refused for something else: " + m);
            }
        }
        if (!bad)
            ok(tag + ": " + std::to_string(runs) +
               " batches bit for bit over lists given by hand (one a part, a short list wrapping, a caller CPU no part "
               "lists), " +
               std::to_string(refused) + " bad lists refused");
    }
}

// ---------------------------------------------------------------- the f32 math of the dequantized weights
double act_f64(Act a, double lim, double g, double u) {
    if (a == Act::SWIGLU) {
        if (lim > 0) {
            g = std::min(g, lim);
            u = std::max(std::min(u, lim), -lim);
        }
        return g / (1.0 + std::exp(-g)) * u;
    }
    double r = lim > 0 ? lim * std::tanh(u / lim) : u;
    r = std::max(r, 0.0);
    return r * r;
}

// sum over parts of the pool's partials against the f32 / f64 math, for every row of every batch: x as the device
// had it in f32 (the whole int8 path's error) and x as its q8_1 rows say (the CPU's own: h's int8 and the sums' order)
void test_tolerance(const Model& M, const NumaArena& A, const std::vector<TB>& bs, const std::vector<Out>& got, double bar_x, double bar_q) {
    const ExpertShape& s = M.s;
    const size_t no = (size_t) s.n_out, rb = s.row_bytes_in(), rd = s.row_bytes_ff();
    double worst_x = 0, worst_q = 0, sum_x = 0, sum_q = 0;
    int nrow = 0;
    std::vector<float> wg((size_t) s.ff * s.k_in), wu((size_t) s.ff * s.k_in), wd((size_t) s.n_out * s.ff);
    for (size_t bi = 0; bi < bs.size(); ++bi) {
        const TB& b = bs[bi];
        std::vector<double> rx((size_t) b.T * no, 0.0), rq((size_t) b.T * no, 0.0);
        // x as dequantized from its q8_1 rows
        std::vector<float> xd((size_t) b.T * s.k_in);
        for (int t = 0; t < b.T; ++t)
            for (int k = 0; k < s.kb(); ++k) {
                const uint8_t* blk = b.xq.data() + ((size_t) t * s.kb() + k) * 36;
                uint16_t hd;
                std::memcpy(&hd, blk, 2);
                for (int j = 0; j < 32; ++j) xd[(size_t) t * s.k_in + k * 32 + j] = ref::half_to_float(hd) * (float) (int8_t) blk[4 + j];
            }
        for (size_t i = 0; i < b.ent.size(); ++i) {
            const Src& e = M.of(b.layer, b.slot[i]);
            for (int r = 0; r < s.ff; ++r) {
                if (s.gated) dequantize_row_mxfp4(e.gate.data() + (size_t) r * rb, &wg[(size_t) r * s.k_in], s.k_in);
                dequantize_row_mxfp4(e.up.data() + (size_t) r * rb, &wu[(size_t) r * s.k_in], s.k_in);
            }
            for (int n = 0; n < s.n_out; ++n) dequantize_row_mxfp4(e.down.data() + (size_t) n * rd, &wd[(size_t) n * s.ff], s.ff);
            const MbEnt& en = b.ent[i];
            for (int k = 0; k < en.n; ++k) {
                const int t = en.row[k];
                for (int which = 0; which < 2; ++which) {
                    const float* x = which ? &xd[(size_t) t * s.k_in] : &b.x[(size_t) t * s.k_in];
                    std::vector<double> h((size_t) s.ff);
                    for (int r = 0; r < s.ff; ++r) {
                        double g = 0, u = 0;
                        const float* pu = &wu[(size_t) r * s.k_in];
                        const float* pg = &wg[(size_t) r * s.k_in];
                        for (int c = 0; c < s.k_in; ++c) {
                            u += (double) pu[c] * x[c];
                            if (s.gated) g += (double) pg[c] * x[c];
                        }
                        h[(size_t) r] = act_f64(s.act, M.lim, g, u);
                    }
                    double* out = (which ? rq.data() : rx.data()) + (size_t) t * no;
                    for (int n = 0; n < s.n_out; ++n) {
                        double y = 0;
                        const float* pd = &wd[(size_t) n * s.ff];
                        for (int r = 0; r < s.ff; ++r) y += (double) pd[r] * h[(size_t) r];
                        out[n] += (double) en.w[k] * y;
                    }
                }
            }
        }
        for (int t = 0; t < b.T; ++t) {
            if (!(got[bi].mask >> t & 1)) continue;
            double ex = 0, eq = 0, nx = 0, nq = 0;
            for (size_t n = 0; n < no; ++n) {
                double v = 0;
                for (int p = 0; p < A.parts(); ++p) v += got[bi].v[((size_t) p * MB_ROWS + t) * no + n];
                ex += (v - rx[(size_t) t * no + n]) * (v - rx[(size_t) t * no + n]);
                eq += (v - rq[(size_t) t * no + n]) * (v - rq[(size_t) t * no + n]);
                nx += rx[(size_t) t * no + n] * rx[(size_t) t * no + n];
                nq += rq[(size_t) t * no + n] * rq[(size_t) t * no + n];
            }
            const double rel_x = std::sqrt(ex / nx), rel_q = std::sqrt(eq / nq);
            worst_x = std::max(worst_x, rel_x);
            worst_q = std::max(worst_q, rel_q);
            sum_x += rel_x;
            sum_q += rel_q;
            ++nrow;
        }
    }
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "%s: relative L2 error a row against ggml-dequantized f32 math, %d rows: x as f32 worst %.4f%% mean %.4f%% (bar %.2f%%); "
                  "x as its q8_1 rows worst %.4f%% mean %.4f%% (bar %.2f%%)",
                  M.name, nrow, 100 * worst_x, 100 * sum_x / nrow, 100 * bar_x, 100 * worst_q, 100 * sum_q / nrow, 100 * bar_q);
    if (worst_x > bar_x || worst_q > bar_q) fail(buf);
    else ok(buf);
}

// ---------------------------------------------------------------- the mailbox
struct Mem {
    void* p = nullptr;
    explicit Mem(size_t n) {
        p = std::aligned_alloc(64, (n + 63) / 64 * 64);
        if (!p) throw std::runtime_error("aligned_alloc");
        std::memset(p, 0, (n + 63) / 64 * 64);
    }
    ~Mem() { std::free(p); }
};

// the answer to a published call, checked against the reference (its rows bit for bit, its mask exact)
bool answer_ok(const FakeDevice& dev, uint32_t seq, const Model& M, const NumaArena& A, const TB& b, const Out& want, std::string& why,
               uint64_t timeout_ns = 5000000000ull) {
    uint32_t err = 0;
    const FakeDevice::Wait w = dev.wait(seq, timeout_ns, now_ns, &err);
    if (w != FakeDevice::DONE) {
        why = "seq " + std::to_string(seq) + ": " + (w == FakeDevice::ABORTED ? "aborted, err " + std::to_string(err) : std::string("timed out"));
        return false;
    }
    MbRespHead* a = dev.L.resp(dev.base, dev.L.slot_of(seq));
    if (a->err != 0 || a->parts != (uint32_t) A.parts()) {
        why = "seq " + std::to_string(seq) + ": err " + std::to_string(a->err) + ", parts " + std::to_string(a->parts);
        return false;
    }
    Out got;
    const size_t no = (size_t) M.s.n_out;
    got.mask = a->rows;
    got.v.resize((size_t) A.parts() * MB_ROWS * no);
    for (int p = 0; p < A.parts(); ++p)
        for (int t = 0; t < MB_ROWS; ++t) {
            float* dst = got.v.data() + ((size_t) p * MB_ROWS + t) * no;
            if (got.mask >> t & 1) std::memcpy(dst, dev.L.part(a, p, t), no * 4);
            else   // (a row not in the mask is not the response's: compare only the mask's rows)
                for (size_t i = 0; i < no; ++i) std::memcpy(&dst[i], &SENTINEL, 4);
        }
    return compare(got, want, A.parts(), no, why);
}

// one call through the mailbox: publish, wait, check against the reference
bool call_ok(const FakeDevice& dev, uint32_t seq, const Model& M, const NumaArena& A, const TB& b, const Out& want, std::string& why) {
    dev.publish(seq, b.layer, b.T, b.xq.data(), b.ent.data(), (int) b.ent.size());
    return answer_ok(dev, seq, M, A, b, want, why);
}

struct ReportFixture {
    static constexpr size_t layer_stats = fnx::ds41::NL * fnx::tier::L_N;
    using Counters = std::array<unsigned long long, layer_stats + fnx::tier::S_N>;
    struct Stage {
        bool lead = true;
        std::vector<unsigned long long> last = std::vector<unsigned long long>(layer_stats);
        std::array<unsigned long long, fnx::tier::S_N> last_gpu{};
    };
    std::array<Stage, 2> stage;
    std::array<Counters, 2> counters{};
    SvcOpts so;
    const fnx::tier::Admission* admission = nullptr;
    MbService* service = nullptr;
    bool timing = true;
    fnx::ds41::PhaseStats ticks{}, last_ticks{};
    MbService::Stats last_service{}, last_trace{};
    uint64_t trace_epoch = 0, trace_begin = 0;

    std::string report(int* reads = nullptr, bool fail_read = false, bool delta = true) {
        return fnx::ds41::tier_report(*this, delta, [&](size_t i, unsigned long long* dst, size_t count) {
            if (reads) ++*reads;
            if (i == 1 && fail_read) throw std::runtime_error("stage 1 readback failure");
            std::copy_n(counters[i].begin(), count, dst);
        });
    }

    fnx::ds41::PoolPhaseSnapshot phase(bool fail_read = false) const {
        return fnx::ds41::pool_phase_snapshot(stage.size(), trace_epoch, [&](size_t i, auto& dst) {
            if (i == 1 && fail_read) throw std::runtime_error("phase readback failure");
            std::copy_n(counters[i].begin() + layer_stats, dst.size(), dst.begin());
        }, [&] { return service->trace_cursor(); });
    }
};

// Throw inside the real ostream formatter after both stages and the CPU snapshot have been read.
struct FailReportFormat : std::num_put<char> {
    static constexpr unsigned long tick_count = 3031;
    iter_type do_put(iter_type it, std::ios_base& s, char fill, unsigned long n) const override {
        if (n == tick_count) throw std::runtime_error("tier report formatting failure");
        return std::num_put<char>::do_put(it, s, fill, n);
    }
    iter_type do_put(iter_type it, std::ios_base& s, char fill, unsigned long long n) const override {
        if (n == tick_count) throw std::runtime_error("tier report formatting failure");
        return std::num_put<char>::do_put(it, s, fill, n);
    }
};

void test_report_retry(ReportFixture& t) {
    using namespace fnx::tier;
    for (size_t i = 0; i < t.stage.size(); ++i) {
        auto& v = t.counters[i];
        const size_t layer = i * L_N;
        v[layer + L_CALLS] += 6 + i;
        v[layer + L_COLD] += 3 + i;
        v[layer + L_WAIT_NS] += 1230000 + 1000000 * i;
        v[t.layer_stats + S_CALLS] += 2 + i;
        v[t.layer_stats + S_COLD] += 3 + i;
        v[t.layer_stats + S_WAITS] += 1;
        v[t.layer_stats + S_WAIT_NS] += v[layer + L_WAIT_NS];
    }
    t.ticks[0].ticks += FailReportFormat::tick_count;
    t.ticks[0].wall += 2.5;
    auto control = t;
    const auto expected = control.report();
    if (expected.find("stage=0 calls=2 cold_picks=3 pending=1 poll_ns=1230000") == std::string::npos ||
        expected.find("stage=1 calls=3 cold_picks=4 pending=1 poll_ns=2230000") == std::string::npos ||
        expected.find("cpu_exposed_ms=1.230") == std::string::npos ||
        expected.find("cpu_exposed_ms=2.230") == std::string::npos ||
        expected.find("cpu_service{requests=2") == std::string::npos ||
        expected.find("begin=3 end=5 retained=2 omitted=0 answered=2 aborted=1") == std::string::npos ||
        expected.find("admission_warmup{ticks=3031") == std::string::npos)
        fail("expected tier deltas before failure injection");
    const auto empty = control.report();

    auto check = [&](bool fail_read, const char* error) {
        auto retry = t;
        int reads = 0;
        bool threw = false;
        {
            struct RestoreLocale {
                std::locale before;
                ~RestoreLocale() { std::locale::global(before); }
            } locale;
            if (!fail_read) std::locale::global(std::locale(locale.before, new FailReportFormat));
            try {
                retry.report(&reads, fail_read);
            } catch (const std::runtime_error& ex) {
                threw = std::strcmp(ex.what(), error) == 0;
            }
        }
        if (!threw || reads != 2 || retry.report() != expected || retry.report() != empty)
            fail(error + std::string(": report retry lost or duplicated a delta"));
        else ok(error + std::string(": retry preserved both GPU stages, CPU counters and admission baselines"));
    };
    check(true, "stage 1 readback failure");
    check(false, "tier report formatting failure");
}

void test_phase_report(const ReportFixture& report, const fnx::ds41::PoolPhaseSnapshot& begin,
                       const fnx::ds41::PoolPhaseSnapshot& prefill) {
    using namespace fnx::ds41;
    const auto legacy = report;
    const auto full = [](ReportFixture r) { return r.report(nullptr, false, false); };
    const auto delta = [](ReportFixture r) { return r.report(); };
    const auto format = [&](const PoolPhaseSnapshot& end, bool fail_format = false) {
        std::ostringstream o;
        o.exceptions(std::ios::badbit | std::ios::failbit);
        if (fail_format) o.imbue(std::locale(o.getloc(), new FailReportFormat));
        write_pool_phase(o, "prefill", begin, prefill);
        write_pool_phase(o, "decode", prefill, end);
        return o.str();
    };
    const auto end = report.phase();
    const auto expected = format(end);
    if (expected.find("phase=prefill scope=service_epoch epoch_begin=0 epoch_end=0 status=ok capacity=2 begin=0 end=1"
                      " retained=1 omitted=0 retention=complete answered=1 aborted=0") == std::string::npos ||
        expected.find("phase=prefill scope=engine stage=0 status=ok calls=7") == std::string::npos ||
        expected.find("phase=decode scope=service_epoch epoch_begin=0 epoch_end=0 status=ok capacity=2 begin=1 end=5"
                      " retained=2 omitted=2 retention=overwritten answered=4 aborted=2") == std::string::npos ||
        expected.find("phase=decode scope=engine stage=0 status=ok calls=11") == std::string::npos ||
        expected.find("phase=decode scope=engine stage=1 status=ok calls=3031") == std::string::npos ||
        format(begin).find("phase=decode scope=service_epoch epoch_begin=0 epoch_end=0 status=counter_overflow") == std::string::npos ||
        format(prefill).find("retained=0 omitted=0 retention=zero answered=0 aborted=0") == std::string::npos)
        fail("phase deltas, retention and counter overflow");

    for (bool read_fault : {false, true}) {
        std::string published;
        try {
            published = format(report.phase(read_fault), !read_fault);
        } catch (const std::runtime_error& ex) {
            const char* expected_error = read_fault ? "phase readback failure" : "tier report formatting failure";
            if (std::strcmp(ex.what(), expected_error)) throw;
        }
        if (!published.empty() || format(report.phase()) != expected || full(report) != full(legacy) || delta(report) != delta(legacy))
            fail("phase report fault advanced a baseline or published partial output");
    }
    if (!fails) ok("phase boundaries, ring overwrite, readback and formatting retry, independent full and delta tier reports");
}

// A service that answers in one part (SvcOpts::sum): a request that comes to nothing, by turns one that names no expert and one that is given up while it waits for the pool, and then a good one in the same slot;
// in one part and in two, as the readers' Engines ask for them. The answer says how many there are to add up
void test_sum_after_abort(int node) {
    ExpertShape s;
    s.k_in = 768, s.ff = 1024, s.n_out = 768, s.nexp = 64, s.gated = true, s.act = Act::SWIGLU;
    const Model M = make_model("small, answers in one part", s, 10.0f, 2, 8, 23);
    const auto A = make_arena(M, std::vector<int>(2, node));
    const auto bs = batches(M, 8);
    PoolOpts po;
    po.threads = 3;
    CpuPool pool(*A, po);
    const MbLayout L{s.k_in, s.n_out, 2, 64, 8};
    Mem m(L.bytes());
    std::atomic<bool> sum{true};
    SvcOpts so;
    so.lim = {M.lim}, so.sum = &sum;
    MbService svc(pool, {{m.p, L}}, so);
    const FakeDevice dev{L, m.p};
    const size_t no = (size_t) s.n_out;
    int bad = 0, done = 0;
    uint32_t seq = 5;
    for (int round = 0; round < 24; ++round) {
        const TB& b = bs[(size_t) round % bs.size()];
        if ((int) b.ent.size() > L.max_ent) continue;
        const Out want = reference(M, *A, b);
        const bool one = round % 3 != 2;
        sum.store(one);
        uint32_t err = 0;
        if (round % 2) {
            std::vector<MbEnt> wrong = b.ent;
            wrong[0].expert = s.nexp;
            dev.publish(seq, b.layer, b.T, b.xq.data(), wrong.data(), (int) wrong.size());
        } else {
            const auto held = pool.turn();
            dev.publish(seq, b.layer, b.T, b.xq.data(), b.ent.data(), (int) b.ent.size());
            for (const uint64_t t0 = now_ns(); !pool.waiting(); std::this_thread::yield())
                if (now_ns() - t0 > 60000000000ull) { fail("answers in one part: a request never asked for the pool"), std::fflush(stdout), std::_Exit(1); }
            svc.abort_pending(77);
        }
        const auto refused = dev.wait(seq, 60000000000ull, now_ns, &err);
        if (refused != FakeDevice::ABORTED || err != (round % 2 ? uint32_t(MB_ERR_EXPERT) : 77u)) return fail("answers in one part: a request that comes to nothing was not refused (" + std::to_string(err) + ")");
        seq += (uint32_t) L.slots;   // the same slot
        dev.publish(seq, b.layer, b.T, b.xq.data(), b.ent.data(), (int) b.ent.size());
        if (dev.wait(seq, 60000000000ull, now_ns, &err) != FakeDevice::DONE) return fail("answers in one part: refused behind an abort (" + std::to_string(err) + ")");
        MbRespHead* a = L.resp(m.p, L.slot_of(seq));
        if (a->parts != (one ? 1u : 2u) && bad++ < 3) fail("answers in one part: the answer says " + std::to_string(a->parts) + " parts, round " + std::to_string(round));
        for (int t = 0; t < b.T; ++t) {
            if (!(want.mask >> t & 1)) continue;
            for (size_t j = 0; j < no; ++j)
                for (int p = 0; p < (one ? 1 : 2); ++p) {
                    const float w0 = want.v[(size_t) t * no + j], w1 = want.v[((size_t) MB_ROWS + (size_t) t) * no + j], w = one ? w0 + w1 : p ? w1 : w0;
                    if (std::memcmp(&w, L.part(a, p, t) + j, 4) && bad++ < 3) fail("answers in one part: round " + std::to_string(round) + ", part " + std::to_string(p) + ", row " + std::to_string(t) + ", column " + std::to_string(j));
                }
        }
        if (a->rows != want.mask && bad++ < 3) fail("answers in one part: rows " + std::to_string(a->rows));
        seq += (uint32_t) L.slots, ++done;
    }
    if (!done) fail("answers in one part: no batch fits the mailbox");
    if (!bad && done) ok("answers in one part, and in two: " + std::to_string(done) + " behind a refused or a given up request in the same slot, bit for bit");
}
void test_service_trace(int node) {
    const ExpertShape shape{128, 64, 128, 8, true, Act::SWIGLU};
    const Model model = make_model("service trace", shape, 10.0f, 2, 3, 47);
    const auto arena = make_arena(model, {node});
    PoolOpts po;
    po.threads = 1;
    po.gu_split = 1;
    po.dn_rows = 64;
    CpuPool pool(*arena, po);
    const MbLayout layout{shape.k_in, shape.n_out, 1, 8, 8};
    SvcOpts so;
    so.lim = {model.lim};
    Rng r(49);
    const TB small = make_batch(model, r, 0, 1, {1}, "width 1");
    const TB wide = make_batch(model, r, 0, 6, {6, 2}, "width 6");
    const TB other = make_batch(model, r, 1, 3, {2}, "layer 1");
    const auto dispatch = [&](const FakeDevice& dev, uint32_t seq, const TB& b) {
        std::string why;
        if (!call_ok(dev, seq, model, *arena, b, reference(model, *arena, b), why))
            throw std::runtime_error("service trace " + why);
    };
    {
        Mem m(layout.bytes());
        MbService svc(pool, {{m.p, layout}}, so);
        dispatch({layout, m.p}, 64, small);
        svc.stop();
        const auto off = svc.trace_since(0);
        const auto cursor = svc.trace_cursor();
        if (off.capacity || off.end || !off.calls.empty() || off.stats.requests != 1 ||
            cursor.capacity || cursor.oldest || cursor.end || cursor.stats.requests != 1) fail("service trace default off");
        else ok("service trace default off, mailbox answer bit for bit");
    }
    for (const bool idle : {false, true}) {   // a callback that throws, once the answer is out or between two requests: the card keeps what it got
        Mem m(layout.bytes());
        SvcOpts bad = so;
        std::atomic<int> asked{0};
        const auto thrower = [&] { ++asked, throw std::runtime_error("no memory for a guess (a test)"); };
        if (idle) bad.idle = thrower;
        else bad.after = [&](uint32_t, int, const MbEnt*, int) { thrower(); };
        MbService svc(pool, {{m.p, layout}}, bad);
        const FakeDevice dev{layout, m.p};
        dispatch(dev, 64, small);
        for (int w = 0; w < 2000 && !asked; ++w) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const auto* a = layout.resp(m.p, 0);
        const bool kept = __atomic_load_n(&a->seq, __ATOMIC_ACQUIRE) == 64 && a->err == MB_OK;
        dispatch(dev, 128, wide);
        svc.stop();
        const auto stats = svc.stats();
        if (!kept || asked != 1 || stats.requests != 2 || stats.aborted) fail(std::string("a service whose callback throws ") + (idle ? "between requests" : "after an answer"));
        else ok(std::string("a callback that throws ") + (idle ? "between requests" : "after an answer") + ": the answers stand, the next request is served");
    }
    // A request that waits for the pool while the service is stopped, or the calls in flight are given up, is refused with that reason and not computed. Each
    // step waits until the one before it has happened, not for a time a busy machine could outlast: the service has the request and asks for the pool; then
    // it is told; only then does the pool come free. NEVER ends the wait for what does not come at all.
    constexpr uint64_t NEVER = 60000000000ull;
    const auto comes = [&](auto&& it) {
        for (const uint64_t t0 = now_ns(); !it(); std::this_thread::yield())
            if (now_ns() - t0 > NEVER) return false;
        return true;
    };
    for (const bool stop : {true, false}) {
        Mem m(layout.bytes());
        MbService svc(pool, {{m.p, layout}}, so);
        const FakeDevice dev{layout, m.p};
        const uint32_t reason = stop ? uint32_t(MB_ERR_STOP) : 77;   // (77: none that the service would give by itself)
        std::thread stopper;
        bool asked = false, told = true;
        {
            const auto held = pool.turn();
            dev.publish(64, small.layer, small.T, small.xq.data(), small.ent.data(), (int) small.ent.size());   // (its answer needs the pool: no waiting for it here)
            asked = comes([&] { return pool.waiting() > 0; });
            if (stop) {
                stopper = std::thread([&] { svc.stop(); });
                told = comes([&] { return svc.stopping(); });
            } else svc.abort_pending(reason);
        }   // (whatever came of it, the pool is free before anybody waits for the service: its thread may stand in line for it)
        uint32_t err = 0;
        const auto got = dev.wait(64, NEVER, now_ns, &err);
        const std::string what = std::string("a request that waits for the pool as ") + (stop ? "the service stops" : "the calls in flight are given up");
        if (!asked || !told || got == FakeDevice::TIMEOUT) {   // (a service that does not go on will not end either: nobody waits for its thread)
            fail(what + (!asked ? " never asked for it" : !told ? ": the service was never told" : " was never answered"));
            std::fflush(stdout), std::_Exit(1);
        }
        if (stop) stopper.join();   // (it has answered, and has nothing left to wait for)
        if (got == FakeDevice::ABORTED && err == reason) ok(what + ": refused, with the reason");
        else fail(what + (got == FakeDevice::DONE ? " was computed all the same" : " was refused with reason " + std::to_string(err)));
    }
    test_sum_after_abort(node);
    so.trace_calls = 2;
    Mem m0(layout.bytes()), m1(layout.bytes());
    const FakeDevice d0{layout, m0.p}, d1{layout, m1.p};
    auto svc = std::make_unique<MbService>(pool, std::vector<MbService::Box>{{m0.p, layout}, {m1.p, layout}}, so);
    ReportFixture report;
    report.so.trace_calls = so.trace_calls;
    report.service = svc.get();
    const auto begin = report.phase();
    dispatch(d0, 64, small);
    report.counters[0][report.layer_stats + fnx::tier::S_CALLS] = 7;
    const auto prefill = report.phase();
    const auto first = svc->trace_since(0);   // the mailbox answer already makes its record visible
    if (first.end != 1 || first.calls.size() != 1 || first.calls[0].box != 0 || first.calls[0].seq != 64 ||
        first.calls[0].jobs != 6) fail("service trace first dispatch");
    dispatch(d1, 64, wide);   // same seq and slot, another box
    dispatch(d0, 129, other);
    d0.self_answer(193);
    d1.publish(128, 2, small.T, small.xq.data(), small.ent.data(), 1);   // bad layer, no dispatch
    uint32_t err = 0;
    if (d1.wait(128, 5000000000ull, now_ns, &err) != FakeDevice::ABORTED || err != MB_ERR_LAYER)
        fail("service trace expected layer refusal");
    const auto total = svc->trace_since(0);
    const auto delta = svc->trace_since(first.end);
    if (total.first != 1 || total.end != 3 || total.calls.size() != 2 || total.capacity != 2 || delta.first != 1 ||
        delta.end != 3 || delta.calls.size() != 2 || total.stats.requests != 3 || total.stats.aborted != 1 ||
        total.stats.entries != 4 || total.stats.rows != 11) fail("service trace bounded counts");
    if (total.calls.size() == 2) {
        const auto& a = total.calls[0];
        const auto& b = total.calls[1];
        if (a.box != 1 || a.seq != 64 || a.slot != 0 || a.layer != 0 || a.width != 6 || a.cold_entries != 2 ||
            a.expert_rows != 8 || a.jobs != 15 || b.box != 0 || b.seq != 129 || b.slot != 1 || b.layer != 1 ||
            b.width != 3 || b.cold_entries != 1 || b.expert_rows != 2 || b.jobs != 8)
            fail("service trace copied request identity or job counts");
    }
    for (const auto& c : total.calls)
        if (!std::isfinite(c.dispatch_us) || !std::isfinite(c.mailbox_us) || c.dispatch_us < 0 || c.dispatch_us > c.mailbox_us)
            fail("service trace dispatch duration outside mailbox duration");
    std::puts(total.report(0, 0, {}).c_str());
    std::puts(delta.report(0, first.end, first.stats).c_str());
    if (!fails) ok("service trace two mailboxes, dispatch and refusal counts, duration bounds, ring loss and delta");
    report.report();
    dispatch(d0, 256, wide);
    dispatch(d1, 257, other);
    d0.publish(258, 2, small.T, small.xq.data(), small.ent.data(), 1);
    if (d0.wait(258, 5000000000ull, now_ns, &err) != FakeDevice::ABORTED || err != MB_ERR_LAYER)
        fail("report retry expected layer refusal");
    test_report_retry(report);
    report.counters[0][report.layer_stats + fnx::tier::S_CALLS] = prefill.stage[0][fnx::tier::S_CALLS] + 11;
    report.counters[1][report.layer_stats + fnx::tier::S_CALLS] = prefill.stage[1][fnx::tier::S_CALLS] + FailReportFormat::tick_count;
    test_phase_report(report, begin, prefill);

    // A Model keeps its pool. A fresh Engine attaches fresh GPU counters and a new service epoch.
    const auto old = report.phase();
    svc.reset();
    std::memset(m0.p, 0, layout.bytes());
    std::memset(m1.p, 0, layout.bytes());
    svc = std::make_unique<MbService>(pool, std::vector<MbService::Box>{{m0.p, layout}, {m1.p, layout}}, so);
    report = ReportFixture{};
    report.service = svc.get();
    report.trace_epoch = 1;
    const auto fresh = report.phase();
    dispatch(d0, 64, small);
    report.counters[0][report.layer_stats + fnx::tier::S_CALLS] = 5;
    std::ostringstream arms;
    fnx::ds41::write_pool_phase(arms, "decode", old, fresh);
    fnx::ds41::write_pool_phase(arms, "prefill", fresh, report.phase());
    const auto lines = arms.str();
    if (lines.find("epoch_begin=0 epoch_end=1 status=epoch_changed queue_us=unavailable") == std::string::npos ||
        lines.find("scope=engine stage=0 status=counter_overflow") == std::string::npos ||
        lines.find("epoch_begin=1 epoch_end=1 status=ok capacity=2 begin=0 end=1 retained=1 omitted=0 retention=complete answered=1") ==
            std::string::npos || lines.find("phase=prefill scope=engine stage=0 status=ok calls=5") == std::string::npos)
        fail("phase snapshot carried counters across fresh Engine epochs");
    else ok("fresh Engine phase counters rebase in the same Model pool");
}

void test_mailbox(const Model& M, NumaArena& A, const std::vector<TB>& bs, const std::vector<Out>& want) {
    const std::string tag = std::string("mailbox (") + M.name + ", " + std::to_string(A.parts()) + " parts)";
    PoolOpts po;
    po.threads = 4;
    po.spin_us = 2000;
    CpuPool pool(A, po);
    MbLayout L;
    L.k_in = M.s.k_in;
    L.n_out = M.s.n_out;
    L.parts = A.parts();
    L.max_ent = 64;
    L.slots = 8;
    SvcOpts so;
    so.lim = {M.lim};
    so.idle_us = 20000;
    {   // sequence: two stages' mailboxes, one service; tags and calls over the slots, a quarter of the calls answered
        // by the device itself (no cold expert), both stages' devices at once
        Mem m0(L.bytes()), m1(L.bytes());
        MbService svc(pool, {{m0.p, L}, {m1.p, L}}, so);
        std::vector<std::string> errs(2);
        std::vector<int> done(2, 0), selfs(2, 0);
        auto dev_thread = [&](int stage) {
            const FakeDevice dev{L, stage ? m1.p : m0.p};
            Rng r(77 + stage);
            for (uint32_t tag = 1; tag <= 6 && errs[(size_t) stage].empty(); ++tag)
                for (uint32_t call = 0; call < 12 && errs[(size_t) stage].empty(); ++call) {
                    const uint32_t seq = tag * 64 + call + (uint32_t) stage * 20;
                    if (r.below(4) == 0) {   // a call with no cold expert: the card answers itself
                        dev.self_answer(seq);
                        uint32_t err = 0;
                        if (dev.wait(seq, 1000000000ull, now_ns, &err) != FakeDevice::DONE) errs[(size_t) stage] = "self-answer not seen";
                        ++selfs[(size_t) stage];
                        continue;
                    }
                    const size_t bi = (size_t) r.below((int) bs.size());
                    std::string why;
                    if (!call_ok(dev, seq, M, A, bs[bi], want[bi], why)) errs[(size_t) stage] = why;
                    ++done[(size_t) stage];
                }
        };
        std::thread t0(dev_thread, 0), t1(dev_thread, 1);
        t0.join();
        t1.join();
        for (int st = 0; st < 2; ++st)
            if (!errs[(size_t) st].empty()) fail(tag + ", stage " + std::to_string(st) + ": " + errs[(size_t) st]);
        const MbService::Stats sv = svc.stats();
        if (errs[0].empty() && errs[1].empty())
            ok(tag + ": " + std::to_string(done[0] + done[1]) + " calls over 2 stages x 8 slots x 6 tags bit for bit, " +
               std::to_string(selfs[0] + selfs[1]) + " self-answered; service " + std::to_string(sv.requests) + " requests, mean " +
               std::to_string(sv.requests ? sv.busy_us / (double) sv.requests : 0.0) + " us, max " + std::to_string(sv.max_us) + " us");
        if (sv.requests != (uint64_t) (done[0] + done[1])) fail(tag + ": the service counted " + std::to_string(sv.requests) + " requests");
    }
    {   // refusals: each answered seq ^ MB_ABORT with its reason, and the next good call served
        Mem mm(L.bytes());
        MbService svc(pool, {{mm.p, L}}, so);
        const FakeDevice dev{L, mm.p};
        const TB& g = bs[2];
        uint32_t seq = 64;
        int bad = 0, n = 0;
        // a request written field by field (a count may say more than the slot holds), then its seq
        auto raw = [&](uint32_t sq, int layer, int nrows, int nent, const TB& b) {
            MbReqHead* r = L.req(mm.p, L.slot_of(sq));
            r->layer = (uint16_t) layer;
            r->nrows = (uint16_t) nrows;
            r->nent = (uint16_t) nent;
            r->flags = 0;
            MbEnt* e = L.ent(r);
            for (size_t i = 0; i < b.ent.size() && (int) i < L.max_ent; ++i) e[i] = b.ent[i];
            std::memcpy(L.q8(r), b.xq.data(), (size_t) b.T * L.q8_row());
            __atomic_store_n(&r->seq, sq, __ATOMIC_RELEASE);
        };
        auto expect_abort = [&](const char* what, uint32_t want_err, auto&& mutate) {
            TB b = g;
            int layer = b.layer, nrows = b.T, nent = (int) b.ent.size();
            mutate(b, layer, nrows, nent);
            ++seq;
            raw(seq, layer, nrows, nent, b);
            uint32_t err = 0;
            const FakeDevice::Wait w = dev.wait(seq, 2000000000ull, now_ns, &err);
            ++n;
            if ((w != FakeDevice::ABORTED || err != want_err) && bad++ < 4)
                fail(tag + ": " + what + ": " + (w == FakeDevice::DONE ? "answered" : w == FakeDevice::TIMEOUT ? "timed out" : "aborted with err " + std::to_string(err)) +
                     ", want abort " + std::to_string(want_err));
            ++seq;
            std::string why;
            if (!call_ok(dev, seq, M, A, g, want[2], why) && bad++ < 4) fail(tag + ": the good call after '" + what + "': " + why);
        };
        expect_abort("layer past the arena's", MB_ERR_LAYER, [&](TB&, int& l, int&, int&) { l = A.layers(); });
        expect_abort("0 rows", MB_ERR_ROWS, [&](TB&, int&, int& t, int&) { t = 0; });
        expect_abort("past MB_ROWS", MB_ERR_ROWS, [&](TB&, int&, int& t, int&) { t = MB_ROWS+1; });
        expect_abort("more entries than the slot holds", MB_ERR_NENT, [&](TB&, int&, int&, int& ne) { ne = L.max_ent + 1; });
        expect_abort("expert id past the layer's", MB_ERR_EXPERT, [&](TB& b, int&, int&, int&) { b.ent[0].expert = M.s.nexp; });
        expect_abort("one expert twice", MB_ERR_EXPERT, [&](TB& b, int&, int&, int&) { b.ent[1].expert = b.ent[0].expert; });
        expect_abort("an expert with no RAM copy", MB_ERR_COLD, [&](TB& b, int&, int&, int&) {
            for (int e = 0; e < M.s.nexp; ++e)
                if (A.slot_of(b.layer, e) < 0) {
                    b.ent[0].expert = e;
                    break;
                }
        });
        expect_abort("an entry of 0 rows", MB_ERR_ENTRY, [&](TB& b, int&, int&, int&) { b.ent[0].n = 0; });
        expect_abort("an entry past MB_ENT_ROWS", MB_ERR_ENTRY, [&](TB& b, int&, int&, int&) { b.ent[0].n = MB_ENT_ROWS+1; });
        expect_abort("a row past the window's", MB_ERR_ENTRY, [&](TB& b, int&, int&, int&) { b.ent[0].row[0] = (uint8_t) b.T; });
        expect_abort("a row twice", MB_ERR_ENTRY, [&](TB& b, int&, int&, int&) {
            b.ent[0].n = 2;
            b.ent[0].row[1] = b.ent[0].row[0];
        });
        expect_abort("a NaN weight", MB_ERR_WEIGHT, [&](TB& b, int&, int&, int&) { b.ent[0].w[0] = std::nanf(""); });
        expect_abort("an infinite weight", MB_ERR_WEIGHT, [&](TB& b, int&, int&, int&) { b.ent[0].w[0] = INFINITY; });
        {   // a seq in the wrong slot, and one at MB_SEQ_END: refused in the slot it sits in
            int s = 3;
            for (uint32_t bad_seq : {(uint32_t) (8 * 40 + 5), MB_SEQ_END + 3u}) {
                MbReqHead* r = L.req(mm.p, s);
                r->layer = (uint16_t) g.layer;
                r->nrows = (uint16_t) g.T;
                r->nent = 0;
                __atomic_store_n(&r->seq, bad_seq, __ATOMIC_RELEASE);
                MbRespHead* a = L.resp(mm.p, s);
                const uint64_t t0 = now_ns();
                while (__atomic_load_n(&a->seq, __ATOMIC_ACQUIRE) != (bad_seq ^ MB_ABORT) && now_ns() - t0 < 2000000000ull) std::this_thread::yield();
                ++n;
                if (a->seq != (bad_seq ^ MB_ABORT) || a->err != MB_ERR_SEQ) fail(tag + ": seq " + std::to_string(bad_seq) + " in slot " + std::to_string(s) + " not refused as MB_ERR_SEQ");
                s = (int) (MB_SEQ_END + 3u) % L.slots;
            }
        }
        if (!bad) ok(tag + ": " + std::to_string(n) + " malformed requests refused, each with its reason; good calls served between them");
    }
    {   // the card's limit: no service at all, then a held one (answered late once let go)
        Mem mm(L.bytes());
        const FakeDevice dev{L, mm.p};
        const TB& g = bs[0];
        dev.publish(64, g.layer, g.T, g.xq.data(), g.ent.data(), (int) g.ent.size());
        uint64_t t0 = now_ns();
        FakeDevice::Wait w = dev.wait(64, 30000000ull, now_ns);
        const double ms = (double) (now_ns() - t0) / 1e6;
        if (w != FakeDevice::TIMEOUT || ms < 29.0) fail(tag + ": no service: the wait did not time out at its limit");
        else ok(tag + ": no service: the card's wait timed out at its limit (" + std::to_string(ms) + " ms)");
        Mem m2(L.bytes());
        MbService svc(pool, {{m2.p, L}}, so);
        const FakeDevice d2{L, m2.p};
        svc.hold(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        d2.publish(65, g.layer, g.T, g.xq.data(), g.ent.data(), (int) g.ent.size());
        w = d2.wait(65, 30000000ull, now_ns);
        if (w != FakeDevice::TIMEOUT) fail(tag + ": held service: the call was answered");
        svc.hold(false);
        w = d2.wait(65, 5000000000ull, now_ns);
        if (w != FakeDevice::DONE) fail(tag + ": held service let go: the call was not answered");
        else ok(tag + ": held service: the card timed out, then the late answer came once the service was let go");
    }
    {   // a card that gave up on a call republishes its slot while the service may still be computing the abandoned one:
        // its body is overwritten (16 rows an entry, every one past any window, the q8 bytes 0x7f) and the slot's next
        // call published. The service computes only the copy it made, so the new call comes back bit for bit at every
        // point of the race and the thread goes on serving (what used to read and write out of bounds here)
        Mem mm(L.bytes());
        MbService svc(pool, {{mm.p, L}}, so);
        const FakeDevice dev{L, mm.p};
        const TB& big = bs[3];   // 16 rows, 6 experts: the longest computation a request can ask for
        const TB& nxt = bs[1];
        int bad = 0, served = 0;
        for (int rep = 0; rep < 4 && !bad; ++rep) {
            const uint32_t sa = 96 + 16 * (uint32_t) rep;   // a call and its successor share slot sa % slots
            svc.hold(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            dev.publish(sa, big.layer, big.T, big.xq.data(), big.ent.data(), (int) big.ent.size());
            svc.hold(false);
            std::this_thread::sleep_for(std::chrono::microseconds(300 * rep * rep));   // before, during and after its copy
            MbReqHead* r = L.req(mm.p, L.slot_of(sa));
            MbEnt* E = L.ent(r);
            for (int i = 0; i < L.max_ent; ++i) {
                E[i].expert = i;
                E[i].n = MB_ENT_ROWS;
                for (int k = 0; k < MB_ENT_ROWS; ++k) E[i].row[k] = 255, E[i].w[k] = 3.0f;
            }
            std::memset(L.q8(r), 0x7f, (size_t) MB_ROWS * L.q8_row());
            r->nrows = MB_ROWS;
            r->nent = (uint16_t) L.max_ent;
            const uint32_t sb = sa + 8;
            dev.publish(sb, nxt.layer, nxt.T, nxt.xq.data(), nxt.ent.data(), (int) nxt.ent.size());
            std::string why;
            if (!answer_ok(dev, sb, M, A, nxt, want[1], why)) {
                if (bad++ < 3)
                    fail(tag + ", a slot republished while its call was in flight (try " + std::to_string(rep) + "): " + why);
                continue;
            }
            ++served;
        }
        if (!bad) {
            std::string why;
            if (!call_ok(dev, 96 + 16 * 4 + 8, M, A, bs[2], want[2], why))
                fail(tag + ", the call after a republished slot: " + why);
            else
                ok(tag + ": an abandoned call's slot rewritten with garbage and its next call published, " + std::to_string(served) +
                       " times bit for bit; the service went on serving");
        }
    }
    {   // stopped and aborted with calls pending: the card sees seq ^ MB_ABORT, not its limit
        const TB& g = bs[0];
        Mem mm(L.bytes());
        const FakeDevice dev{L, mm.p};
        {
            MbService svc(pool, {{mm.p, L}}, so);
            svc.hold(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            dev.publish(66, g.layer, g.T, g.xq.data(), g.ent.data(), (int) g.ent.size());
            svc.stop();
        }
        uint32_t err = 0;
        FakeDevice::Wait w = dev.wait(66, 1000000000ull, now_ns, &err);
        if (w != FakeDevice::ABORTED || err != MB_ERR_STOP) fail(tag + ": stop with a call pending: not aborted with MB_ERR_STOP");
        else ok(tag + ": stop with a call pending: aborted (MB_ERR_STOP)");
        Mem m2(L.bytes());
        const FakeDevice d2{L, m2.p};
        MbService svc(pool, {{m2.p, L}}, so);
        svc.hold(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        d2.publish(67, g.layer, g.T, g.xq.data(), g.ent.data(), (int) g.ent.size());
        svc.abort_pending(MB_ERR_STOP);
        w = d2.wait(67, 1000000000ull, now_ns, &err);
        svc.hold(false);
        std::string why;
        const bool next_ok = call_ok(d2, 68, M, A, g, want[0], why);
        if (w != FakeDevice::ABORTED || err != MB_ERR_STOP) fail(tag + ": abort_pending: the pending call was not aborted");
        else if (!next_ok) fail(tag + ": abort_pending: the next call: " + why);
        else ok(tag + ": abort_pending: the pending call aborted, the next one served");
    }
    {   // a call that comes after abort_pending, and before the service has got round to it: the pool is somebody else's until both are there
        const TB& g = bs[0];
        Mem mm(L.bytes());
        const FakeDevice dev{L, mm.p};
        MbService svc(pool, {{mm.p, L}}, so);
        auto turn = pool.turn();
        dev.publish(67, g.layer, g.T, g.xq.data(), g.ent.data(), (int) g.ent.size());
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        svc.abort_pending(MB_ERR_STOP);
        dev.publish(68, g.layer, g.T, g.xq.data(), g.ent.data(), (int) g.ent.size());
        turn.unlock();
        uint32_t err = 0;
        const FakeDevice::Wait w = dev.wait(67, 1000000000ull, now_ns, &err);
        std::string why;
        if (w != FakeDevice::ABORTED || err != MB_ERR_STOP) fail(tag + ": abort_pending with the pool taken: the pending call was not aborted");
        else if (!answer_ok(dev, 68, M, A, g, want[0], why)) fail(tag + ": abort_pending: a call that came behind it: " + why);
        else ok(tag + ": abort_pending: a call that came behind it is served");
    }
}

// MB_ERR_POOL, the one refusal the request itself cannot cause: another thread holds run(). The service answers the
// card with the reason instead of letting it wait, and gives the pool back (a second service over the same pool is the
// way WP6 could reach this by accident; src/cpu_pool.hpp refuses that at the constructor now, so the hog here is a
// caller thread)
// Several windows' batches of one layer as one run: each window's rows against its own batch's
// reference, bit for bit, whatever it is computed with. The same batch many times over gives an expert more rows than the
// kernels take at once.
void test_joint(const Model& M, NumaArena& A, const std::vector<TB>& bs, const std::vector<Out>& want, int rounds) {
    const std::string tag = std::string(M.name) + ", " + std::to_string(A.parts()) + " part(s), windows together";
    constexpr int K = 16;
    const size_t no = (size_t) M.s.n_out, qr = (size_t) M.s.kb() * 36;
    PoolOpts po;
    po.threads = 5;
    po.spin_us = 2000;
    constexpr int LONG = 100;   // the second round's: a chunk of a bulk read's, most without an entry
    po.max_batches = LONG;
    po.max_rows = K * MB_ROWS * 6;
    po.mix = 2, po.pf = 2048;
    CpuPool pool(A, po);
    Rng r(991);
    Out none;   // a window with no cold expert
    none.v.assign((size_t) A.parts() * MB_ROWS * no, 0.0f);
    // the windows of a round: batches of one layer, some of them empty
    const auto draw = [&](int round, int* k) {
        std::vector<int> pick;
        const int layer = bs[(size_t) r.below((int) bs.size())].layer;
        *k = round == 0 ? K : round == 1 ? LONG : 1 + r.below(K);
        while ((int) pick.size() < *k) {
            const int i = r.below((int) bs.size() + 1);
            if (i == (int) bs.size() || (round == 1 && pick.size() % 9)) pick.push_back(-1);
            else if (bs[(size_t) i].layer == layer) pick.push_back(i);
        }
        return std::make_pair(layer, pick);
    };
    int windows = 0, most = 0;
    for (int round = 0; round < rounds; ++round) {
        int k = 0;
        const auto [layer, pick] = draw(round, &k);
        std::vector<Batch> b((size_t) k);
        std::vector<Out> got((size_t) k);
        std::vector<uint32_t> masks((size_t) k);
        std::map<int, int> rows;   // a distinct expert's
        for (int i = 0; i < k; ++i) {
            const TB* t = pick[(size_t) i] < 0 ? nullptr : &bs[(size_t) pick[(size_t) i]];
            got[(size_t) i].v.resize(none.v.size());
            for (float& v : got[(size_t) i].v) std::memcpy(&v, &SENTINEL, 4);
            Batch& w = b[(size_t) i];
            w.layer = layer, w.lim = M.lim, w.nrows = t ? t->T : 3, w.nent = t ? (int) t->ent.size() : 0;
            if (t) w.xq = t->xq.data(), w.ent = t->ent.data(), w.slot = t->slot.data();
            w.xq_row = qr;
            for (int p = 0; p < A.parts(); ++p) w.out[p] = got[(size_t) i].v.data() + (size_t) p * MB_ROWS * no;
            w.out_stride = no;
            if (t) for (const MbEnt& e : t->ent) most = std::max(most, rows[e.expert] += e.n);
        }
        CpuPool::Last last;
        pool.run(b.data(), k, masks.data(), &last);
        for (int i = 0; i < k; ++i) {
            std::string why;
            got[(size_t) i].mask = masks[(size_t) i];
            if (!compare(got[(size_t) i], pick[(size_t) i] < 0 ? none : want[(size_t) pick[(size_t) i]], A.parts(), no, why))
                return fail(tag + ": round " + std::to_string(round) + ", window " + std::to_string(i) + " of " + std::to_string(k) + ": " + why);
        }
        if (last.experts != (int) rows.size()) return fail(tag + ": " + std::to_string(last.experts) + " experts read, " + std::to_string(rows.size()) + " asked for");
        windows += k;
    }
    ok(tag + ": " + std::to_string(windows) + " windows in " + std::to_string(rounds) + " runs bit for bit, up to " + std::to_string(most) + " rows an expert");
}

// Turns on the pool: one that goes first waits for the one who has it and for nobody after, however quickly that one asks again.
void test_turns(NumaArena& A) {
    PoolOpts po;
    po.threads = 1;
    CpuPool pool(A, po);
    std::atomic<bool> stop{false};
    std::atomic<long> taken{0};
    std::thread busy([&] {
        while (!stop) {
            const auto t = pool.turn();
            ++taken;
            std::this_thread::sleep_for(std::chrono::microseconds(300));
        }
    });
    while (!taken) std::this_thread::yield();
    long most = 0;
    for (int i = 0; i < 50; ++i) {
        std::this_thread::sleep_for(std::chrono::microseconds(500));
        const long before = taken;
        const auto t = pool.turn(true);
        most = std::max(most, taken - before);
    }
    const long then = taken;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const bool on = taken > then;
    stop = true;
    busy.join();
    if (most > 1 || !on) return fail("a turn that goes first waited for " + std::to_string(most) + " others" + (on ? "" : ", and the other never had another"));
    ok("turns on the pool: 50 that go first, each after one other at most");
}

void test_pool_busy(const Model& M, NumaArena& A, const std::vector<TB>& bs, const std::vector<Out>& want) {
    const size_t no = (size_t) M.s.n_out;
    const std::string tag = std::string(M.name) + ", the pool held busy";
    PoolOpts po;
    po.threads = 4;
    po.spin_us = 2000;
    CpuPool pool(A, po);
    MbLayout L;
    L.k_in = M.s.k_in;
    L.n_out = M.s.n_out;
    L.parts = A.parts();
    L.max_ent = 64;
    L.slots = 8;
    SvcOpts so;
    so.lim = {M.lim};
    so.idle_us = 20000;
    so.nap_us = 20;
    Mem mm(L.bytes());
    MbService svc(pool, {{mm.p, L}}, so);
    const FakeDevice dev{L, mm.p};
    // the hog: a caller thread holding run() batch after batch, its own buffers reused every time. A batch of eight
    // experts keeps run() held for milliseconds, which is what the card's request then finds
    const TB& hogb = bs[4];
    const TB& req = bs[1];
    Out hout;
    hout.v.assign((size_t) pool.parts() * MB_ROWS * no, 0.0f);
    Batch bt{};
    bt.layer = hogb.layer;
    bt.nrows = hogb.T;
    bt.xq = hogb.xq.data();
    bt.xq_row = (size_t) M.s.kb() * 36;
    bt.ent = hogb.ent.data();
    bt.slot = hogb.slot.data();
    bt.nent = (int) hogb.ent.size();
    bt.lim = M.lim;
    for (int p = 0; p < pool.parts(); ++p) bt.out[p] = hout.v.data() + (size_t) p * MB_ROWS * no;
    bt.out_stride = no;
    std::atomic<bool> stop_hog{false};
    long hogs = 0, tries = 0;
    std::thread hog([&] {
        while (!stop_hog.load(std::memory_order_relaxed))
            try {
                pool.run(bt);
                ++hogs;
            } catch (const std::logic_error&) {   // the service won the pool this time: try again
                ++tries;
            }
    });
    int pool_errs = 0, answered = 0, other = 0;
    for (uint32_t seq = 128; seq < 160; ++seq) {   // slots 0 .. 7, four times over, each answer read before the next
        dev.publish(seq, req.layer, req.T, req.xq.data(), req.ent.data(), (int) req.ent.size());
        uint32_t err = 0;
        const FakeDevice::Wait w = dev.wait(seq, 5000000000ull, now_ns, &err);
        if (w == FakeDevice::ABORTED && err == MB_ERR_POOL) ++pool_errs;
        else if (w == FakeDevice::DONE) ++answered;
        else if (++other <= 3)
            fail(tag + ": seq " + std::to_string(seq) + ": " + (w == FakeDevice::TIMEOUT ? "timed out" : "aborted with err " + std::to_string(err)));
    }
    stop_hog.store(true);
    hog.join();
    tries += hogs;
    if (!pool_errs)
        fail(tag + ": all " + std::to_string(answered) + " calls found the pool free: MB_ERR_POOL never reached the card");
    else {
        std::string why;
        if (!call_ok(dev, 160, M, A, bs[0], want[0], why)) fail(tag + ", the call after the pool came free: " + why);
        else
            ok(tag + ": " + std::to_string(pool_errs) + " of 32 calls answered MB_ERR_POOL while another thread held run() (its " +
               std::to_string(tries) + " batches ran or found the service there); the next call computed bit for bit");
    }
}

// The two refusals that are the pool's own rather than the request's: a second mailbox service over it (its thread would
// only ever find run() busy, so MB_ERR_POOL at random where one message says the same thing), and a request whose
// counts are all legal but whose entry rows go past PoolOpts::max_rows (MB_ERR_LIMIT, so a card can tell "too big for
// this pool" from "more entries than the slot holds")
void test_pool_refuse(const Model& M, NumaArena& A, const std::vector<TB>& bs, const std::vector<Out>& want) {
    const std::string tag = std::string(M.name) + ", the pool's own refusals";
    PoolOpts po;
    po.threads = 4;
    po.spin_us = 2000;
    CpuPool pool(A, po);
    MbLayout L;
    L.k_in = M.s.k_in;
    L.n_out = M.s.n_out;
    L.parts = A.parts();
    L.max_ent = 64;
    L.slots = 8;
    SvcOpts so;
    so.lim = {M.lim};
    so.idle_us = 20000;
    so.nap_us = 20;
    Mem mm(L.bytes());
    MbService svc(pool, {{mm.p, L}}, so);
    const FakeDevice dev{L, mm.p};
    {   // a second service over the same pool is refused, and the first keeps serving
        Mem m2(L.bytes());
        bool threw = false;
        std::string msg;
        try {
            MbService svc2(pool, {{m2.p, L}}, so);
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        if (!threw)
            fail(tag + ": a second service over one pool was accepted (its thread would answer MB_ERR_POOL at random)");
        else if (msg.find("service") == std::string::npos)
            fail(tag + ": the second service was refused for something else: " + msg);
        std::string why;
        if (!call_ok(dev, 64, M, A, bs[0], want[0], why))
            fail(tag + ", the first service after the refusal: " + why);
        else if (threw)
            ok(tag + ": a second service over the same pool is refused (" + msg + "), the first keeps serving");
    }
    {   // entry rows past the pool's own limit: its reason, and the same batch fits a pool with room
        PoolOpts tight;
        tight.threads = 4;
        tight.spin_us = 2000;
        tight.max_rows = 4;
        CpuPool small(A, tight);
        Mem ms(L.bytes());
        MbService s2(small, {{ms.p, L}}, so);
        const FakeDevice d2{L, ms.p};
        const TB& big = bs[3];
        int rows = 0;
        for (const MbEnt& e : big.ent) rows += e.n;
        d2.publish(64, big.layer, big.T, big.xq.data(), big.ent.data(), (int) big.ent.size());
        uint32_t err = 0;
        const FakeDevice::Wait w = d2.wait(64, 5000000000ull, now_ns, &err);
        if (w != FakeDevice::ABORTED || err != MB_ERR_LIMIT)
            fail(tag + ": " + std::to_string(rows) + " entry rows on a pool of max_rows 4: " +
                 (w == FakeDevice::DONE ? "computed anyway" : w == FakeDevice::TIMEOUT ? "timed out" : "err " + std::to_string(err)) +
                 ", want MB_ERR_LIMIT");
        else {
            std::string why;
            if (!call_ok(dev, 72, M, A, big, want[3], why)) fail(tag + ", the same batch on a pool with room: " + why);
            else
                ok(tag + ": " + std::to_string(rows) +
                   " entry rows refused MB_ERR_LIMIT by a pool of max_rows 4, the same batch served bit for bit by one with room");
        }
    }
}

// An expert's rows are computed MB_ENT_ROWS at a time. Two windows ask for one expert with all of theirs and one to three rows: the last pass is then one
// of few rows, which reads another form of them than the first (iqk::FEW). In a new pool each time, where nothing is left of these rows from before
void test_last_rows(const Model& M, const NumaArena& A) {
    const size_t no = (size_t) M.s.n_out;
    Rng r(97);
    int bad = 0;
    for (int l = 0; l < M.layers; ++l) {
        const int more = 1 + (l + A.parts()) % 3;
        TB two[2] = {make_batch(M, r, l, MB_ROWS, {MB_ROWS}, "all rows"), make_batch(M, r, l, more, {more}, "a few")};
        two[1].ent[0].expert = two[0].ent[0].expert, two[1].slot[0] = two[0].slot[0];
        PoolOpts po;
        po.threads = 2, po.max_batches = 2;
        CpuPool pool(A, po);
        Batch b[2];
        Out got[2];
        for (int i = 0; i < 2; ++i) {
            got[i].v.resize((size_t) A.parts() * MB_ROWS * no);
            for (float& v : got[i].v) std::memcpy(&v, &SENTINEL, 4);
            b[i].layer = l, b[i].lim = M.lim, b[i].nrows = two[i].T, b[i].xq = two[i].xq.data(), b[i].xq_row = (size_t) M.s.kb() * 36;
            b[i].ent = two[i].ent.data(), b[i].slot = two[i].slot.data(), b[i].nent = 1, b[i].out_stride = no;
            for (int p = 0; p < A.parts(); ++p) b[i].out[p] = got[i].v.data() + (size_t) p * MB_ROWS * no;
        }
        uint32_t masks[2];
        pool.run(b, 2, masks);
        for (int i = 0; i < 2; ++i) {
            std::string why;
            got[i].mask = masks[i];
            if (!compare(got[i], reference(M, A, two[i]), A.parts(), no, why) && bad++ < 3)
                fail("i-quant layer " + std::to_string(l) + ", an expert of " + std::to_string(MB_ROWS + more) + " rows, window " + std::to_string(i) + ": " + why);
        }
    }
    if (!bad) ok("i-quant layers, " + std::to_string(A.parts()) + " part(s): experts of 33 to 35 rows bit for bit");
}

// Every layer another pair of kinds: what the pool computes with src/cpu_iq.inc's kernels, on the parts' own FF blocks (the cut of two parts
// falls inside a block of down's scales), at every thread count, split and entry order
void test_iq(int node) {
    using K = iq::Kind;
    const std::vector<LayerKinds> kinds{{K::IQ2_XXS, K::IQ3_XXS}, {K::IQ2_XS, K::MXFP4}, {K::IQ2_XXS, K::IQ2_XXS}, {K::IQ2_S, K::MXFP4},
                                        {K::IQ2_S, K::IQ3_S},     {K::IQ3_XXS, K::IQ3_S}, {K::IQ3_XXS, K::IQ3_XXS}, {K::MXFP4, K::MXFP4}};
    ExpertShape s;
    s.k_in = 512, s.ff = 768, s.n_out = 256, s.nexp = 64;
    const Model M = make_model("i-quants 512-768-256", s, 10.0f, (int) kinds.size(), 8, 61, kinds);
    Rng r(62);
    std::vector<TB> bs;
    for (int l = 0; l < M.layers; ++l) {
        const std::string tag = std::string(iq::name(kinds[(size_t) l].gu)) + " / " + iq::name(kinds[(size_t) l].dn) + ", ";
        bs.push_back(make_batch(M, r, l, 1, {1}, tag + "1 row, 1 expert"));
        bs.push_back(make_batch(M, r, l, 4, {3, 1, 2, 4, 1}, tag + "4 rows, 5 experts"));
        bs.push_back(make_batch(M, r, l, 32, {32, 9, 17, 1}, tag + "32 rows, 4 experts"));
    }
    for (int parts : {1, 2}) {
        AllocOpts opts;
        opts.hugetlb = false, opts.pack8 = true;
        auto A = make_arena(M, std::vector<int>((size_t) parts, node), opts);
        std::vector<Out> want(bs.size());
        std::vector<std::thread> th;   // (the reference takes its time: a thread for each of four)
        for (size_t k = 0; k < 4; ++k)
            th.emplace_back([&, k] {
                for (size_t i = k; i < bs.size(); i += 4) want[i] = reference(M, *A, bs[i]);
            });
        for (auto& t : th) t.join();
        // the rows' values are of a size that the activation bends and does not flatten
        size_t some = 0, all = 0;
        for (const Out& o : want)
            for (float v : o.v) all += v != 0, some += std::isfinite(v) && v != 0;
        if (some != all || all < 1000) fail("i-quant layers: the reference has values that are not finite, or next to none");
        test_batches(M, *A, bs, want, parts == 1 ? std::vector<int>{1, 2, 4, 9} : std::vector<int>{1, 3, 5});
        test_last_rows(M, *A);
        if (parts == 2) test_back_to_back(M, *A, bs, want, 400);   // (what a call left behind must not count for the next: iqk::READY)
        test_joint(M, *A, bs, want, 60);
        test_warm(M, *A, bs, want, 200);
        CalibOpts co;
        co.rows = {1, 4}, co.experts = {1, 2}, co.reps = 3, co.warm_ms = 5;
        PoolOpts po;
        po.threads = 2;
        CpuPool pool(*A, po);
        for (int l = 0; l < M.layers; ++l)
            if (const Calib c = calibrate(pool, l, M.lim, co); !(c.gbps > 0) || !std::isfinite(c.expert_us[1]) || c.expert_us[1] <= 0) fail("calibration of layer " + std::to_string(l) + ": " + c.report());
    }
}

void test_calibration(NumaArena& A, float lim) {
    PoolOpts po;
    po.threads = 4;
    po.spin_us = 2000;
    CpuPool pool(A, po);
    CalibOpts co;
    co.rows = {1, 4};
    co.experts = {1, 2};
    co.reps = 3;
    co.warm_ms = 5;
    const Calib c = calibrate(pool, 0, lim, co);
    bool good = std::isfinite(c.call_us) && c.call_us >= 0 && c.gbps > 0 && c.points.size() == 4;
    for (int r = 1; r <= MB_ENT_ROWS; ++r) good = good && std::isfinite(c.expert_us[r]) && c.expert_us[r] > 0;
    if (!good) fail("calibration: " + c.report());
    else ok("calibration runs (numbers from a busy shared box, not a measurement): " + c.report());
}

}  // namespace

int main(int argc, char** argv) {
    // a hang (a lost wake, a job never claimed) fails the test rather than holding the shared build lock: the whole
    // test takes about a minute on a busy box
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(900));
        std::printf("FAIL: cpu_pool_test still running after 900 s (a hang?)\n");
        std::fflush(stdout);
        std::_Exit(2);
    }).detach();
    try {
        const Topology topo = topology();
        std::printf("cpu_pool_test: CPUs on nodes");
        for (size_t i = 0; i < topo.nodes.size(); ++i) std::printf(" %d (%zu cores)", topo.nodes[i], topo.cores[i].size());
        std::printf(", memory from nodes");
        for (int m : topo.mems) std::printf(" %d", m);
        std::printf("\n");
        const int node = topo.nodes[0];
        if (!topo.mem_ok(node)) throw std::runtime_error("the process may not take memory from its CPUs' node");
        test_part_cores();
        if (argc == 2 && std::strcmp(argv[1], "--service-trace") == 0) {
            test_service_trace(node);
            return fails ? 1 : 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--pack8") == 0) {
            test_pack8(node, ExpertShape{5120, 2304, 5120, 384});
            return fails ? 1 : 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--warm") == 0) {
            test_guess();
            const Model m = make_model("DeepSeek 5120-2304-5120", ExpertShape{5120, 2304, 5120, 384}, 10.0f, 2, 8, 11);
            const auto bs = batches(m, 21);
            const auto A = make_arena(m, std::vector<int>(2, node));
            std::vector<Out> want;
            for (const TB& b : bs) want.push_back(reference(m, *A, b));
            test_warm(m, *A, bs, want, 150);
            test_sum(m, *A, bs, want, 60);
            test_joint(m, *A, bs, want, 40);
            return fails ? 1 : 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--iq") == 0) {
            test_iq(node);
            return fails ? 1 : 0;
        }
        test_paced_touch(node);
        if (argc == 2 && std::strcmp(argv[1], "--paced-touch") == 0) return fails ? 1 : 0;
        test_kernels();

        ExpertShape ds;
        ds.k_in = 5120;
        ds.ff = 2304;
        ds.n_out = 5120;
        ds.nexp = 384;
        ds.gated = true;
        ds.act = Act::SWIGLU;
        test_pack8(node, ds);
        test_iq(node);
        ExpertShape nano;
        nano.k_in = 768;
        nano.ff = 4096;
        nano.n_out = 768;
        nano.nexp = 512;
        nano.gated = false;
        nano.act = Act::RELU2;
        const Model mds = make_model("DeepSeek 5120-2304-5120", ds, 10.0f, 2, 8, 11);
        const Model mnano = make_model("Nano 768-4096-768", nano, 16.0f, 2, 12, 12);

        for (const Model* M : {&mds, &mnano}) {
            const std::vector<TB> bs = batches(*M, M == &mds ? 21 : 22);
            for (int parts : {1, 2}) {
                // (two parts on one node when the box has one: the parts' code, not their placement)
                std::vector<int> nodes((size_t) parts, node);
                auto A = make_arena(*M, nodes);
                std::printf("%s arena:\n%s", M->name, A->describe().c_str());
                test_arena(*M, *A);
                test_placement(*A, M->name);
                if (M == &mds && parts == 1) test_slots(*A);
                std::vector<Out> want;
                for (const TB& b : bs) want.push_back(reference(*M, *A, b));
                const std::vector<int> th = parts == 1 ? std::vector<int>{1, 2, 4, 8, 18} : std::vector<int>{1, 2, 4, 9};
                test_batches(*M, *A, bs, want, th);
                test_pool_cpus(*M, *A, bs, want);   // PoolOpts::cpus and caller_cpu, the knobs WP6 pins by hand
                if (parts == 2)   // DeepSeek's too: its job counts are ~10x Nano's, so a far wider stall for the handoff race
                    test_back_to_back(*M, *A, bs, want, M == &mds ? 200 : 600);
                if (parts == 2) test_warm(*M, *A, bs, want, M == &mds ? 100 : 300), test_sum(*M, *A, bs, want, M == &mds ? 60 : 300);
                test_joint(*M, *A, bs, want, M == &mds ? 20 : 100);
                if (M == &mds) test_turns(*A);
                if (parts == 2) {
                    std::vector<Out> got;
                    {
                        PoolOpts po;
                        po.spin_us = 2000;
                        CpuPool pool(*A, po);
                        for (const TB& b : bs) {
                            std::vector<int> id(b.ent.size());
                            for (size_t k = 0; k < id.size(); ++k) id[k] = (int) k;
                            got.push_back(run_pool(pool, *M, b, id));
                        }
                    }
                    test_tolerance(*M, *A, bs, got, 0.03, 0.02);
                    test_mailbox(*M, *A, bs, want);
                    test_pool_busy(*M, *A, bs, want);   // MB_ERR_POOL and the pool's claim coming back
                    test_pool_refuse(*M, *A, bs, want);   // a second service over one pool; entry rows past max_rows
                }
                if (M == &mnano && parts == 1) test_calibration(*A, M->lim);
            }
        }
        // two nodes' placement, where the box gives two
        if (topo.mems.size() >= 2) {
            ExpertShape small = nano;
            const Model m2 = make_model("Nano (two nodes)", small, 16.0f, 1, 2, 13);
            auto A = make_arena(m2, {topo.mems[0], topo.mems[1]});
            test_placement(*A, "two-node arena");
        } else {
            not_checked("two-node placement: this process may take memory from node " + std::to_string(topo.mems.empty() ? 0 : topo.mems[0]) +
                        " only (the two-node check runs in a test window)");
        }
    } catch (const std::exception& e) {
        fail(std::string("exception: ") + e.what());
    }
    std::printf("cpu_pool_test: %s\n", fails ? (std::to_string(fails) + " FAILED").c_str() : "all passed");
    return fails ? 1 : 0;
}
