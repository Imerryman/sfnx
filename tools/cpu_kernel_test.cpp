// The CPU pool's kernels (src/cpu_mx.inc) one by one against src/cpu_mx_ref.hpp, bit for bit, with what whole batches cannot
// show: every operand at the very end, and at the very start, of mapped memory (a byte too far is a fault); all 256 weight
// scales and all 65,536 input scales; inputs of -128; every prefetch distance with a `next` that is nowhere; another thread's
// flush-to-zero setting.
//   g++-14 -O2 -std=c++17 -mavx2 -mfma -mf16c -ffp-contract=off -o bin/cpu_kernel_test tools/cpu_kernel_test.cpp
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/cpu_mx_ref.hpp"

namespace fnx::cpu {
#include "../src/cpu_mx.inc"
}

using namespace fnx::cpu;

namespace {

int fails = 0;
void fail(const std::string& m) {
    if (++fails <= 20) std::printf("FAIL: %s\n", m.c_str());
}

uint64_t rs = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
    return (uint32_t) (rs >> 32);
}

// `n` bytes with nothing mapped right behind them, or right before
struct Edge {
    uint8_t* base;
    size_t map;
    uint8_t* p;
    size_t n;
    Edge(size_t n_, bool end) : n(n_) {
        const size_t pg = (size_t) sysconf(_SC_PAGESIZE), in = (n + pg - 1) / pg * pg;
        map = in + 2 * pg;
        base = (uint8_t*) mmap(nullptr, map, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED || mprotect(base + pg, in, PROT_READ | PROT_WRITE)) throw std::runtime_error("mmap");
        p = end ? base + pg + in - n : base + pg;
    }
    ~Edge() { munmap(base, map); }
    Edge(const Edge&) = delete;
    template <class T> T* as() { return (T*) p; }
};

enum Kind { SANE, EXTREME, WILD };
const char* const kinds[] = {"sane", "extreme", "any bits"};

// weights: rows x blocks in the GGUF's order; and as the arena packs them, tile by tile
void put_block(uint8_t* b, Kind k) {
    b[0] = (uint8_t) (k == SANE ? 118 + rnd() % 6 : k == EXTREME ? (rnd() % 2 ? rnd() % 4 : 252 + rnd() % 4) : rnd());
    const uint8_t all = rnd() % 2 ? 0x77 : 0xff;
    for (int j = 1; j < 17; ++j) b[j] = k == EXTREME && rnd() % 8 ? all : (uint8_t) rnd();
}
void pack_tile(uint8_t* tile, const uint8_t* const* row) {
    for (int r = 0; r < 8; ++r) {
        tile[r] = row[r][0];
        std::memcpy(tile + 8 + (r % 4) * 32 + (r / 4) * 16, row[r] + 1, 16);
    }
}
void put_values(int8_t* q, Kind k) {
    const int8_t all = rnd() % 2 ? -128 : 127;
    for (int j = 0; j < 32; ++j) q[j] = k == EXTREME && rnd() % 8 ? all : (int8_t) rnd();
}

bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

const int pfs[] = {0, 1, 63, 136, 512, 2720, 3000, 16384};

void test_gate_up() {
    long n = 0;
    for (int kb : {1, 2, 3, 4, 7, 24, 160})
        for (int nt = 1; nt <= 8; ++nt)
            for (int round = 0; round < (kb == 160 ? 6 : 12); ++round) {
                const Kind kind = (Kind) (round % 3);
                const bool packed = round / 3 % 2, end = round / 6 % 2 || kb == 160 ? rnd() % 2 : true;
                const int t0 = (int) (rnd() % 3) * 8, pf = pfs[rnd() % 8];
                const size_t rb = (size_t) kb * 17;
                std::vector<uint8_t> plain(8 * rb);
                for (int b = 0; b < 8 * kb; ++b) put_block(&plain[(size_t) b * 17], kind);
                Edge w(8 * rb, end);
                if (packed)
                    for (int k = 0; k < kb; ++k) {
                        const uint8_t* row[8];
                        for (int r = 0; r < 8; ++r) row[r] = &plain[(size_t) r * rb + (size_t) k * 17];
                        pack_tile(w.p + (size_t) k * 136, row);
                    }
                else std::memcpy(w.p, plain.data(), 8 * rb);
                std::vector<std::unique_ptr<Edge>> keep;
                mx::Rows x;
                x.qs = 36;
                std::vector<const uint8_t*> in;
                std::vector<float*> y;
                for (int t = 0; t < nt; ++t) {
                    keep.push_back(std::make_unique<Edge>((size_t) kb * 36, end));
                    uint8_t* q = keep.back()->p;
                    for (int k = 0; k < kb; ++k) {
                        const uint16_t d = kind == WILD ? (uint16_t) rnd() : kind == EXTREME ? (uint16_t) (rnd() % 1024) : ref::float_to_half(0.1f * (float) (rnd() % 1000) / 1000.0f);
                        const uint16_t junk = (uint16_t) rnd();   // the f16 sum: nothing may read it
                        std::memcpy(q + k * 36, &d, 2), std::memcpy(q + k * 36 + 2, &junk, 2);
                        put_values((int8_t*) q + k * 36 + 4, kind);
                    }
                    in.push_back(q);
                    keep.push_back(std::make_unique<Edge>((size_t) kb * 4, end));
                    float* d = keep.back()->as<float>();
                    keep.push_back(std::make_unique<Edge>((size_t) kb * sizeof(mx::Aux), end));
                    mx::Aux* a = keep.back()->as<mx::Aux>();
                    mx::prep_row(q, kb, d, a);
                    x.q[t0 + t] = (const int8_t*) q + 4, x.d[t0 + t] = d, x.a[t0 + t] = a;
                    keep.push_back(std::make_unique<Edge>(32, end));
                    y.push_back(keep.back()->as<float>());
                    for (int i = 0; i < 8; ++i) y.back()[i] = std::nanf("7");
                }
                const uint8_t* const nexts[] = {nullptr, w.p, (const uint8_t*) 1, (const uint8_t*) ~0ull, w.p + 8 * rb};
                mx::gate_up8(nt, packed, w.p, packed ? 1 : rb, kb, x, t0, y.data(), pf, nexts[rnd() % 5]);
                for (int t = 0; t < nt; ++t)
                    for (int i = 0; i < 8; ++i, ++n) {
                        const float want = ref::row_q81(&plain[(size_t) i * rb], in[(size_t) t], kb);
                        if (!same(y[(size_t) t][i], want))
                            fail(std::string("gate_up8, ") + kinds[kind] + (packed ? ", packed" : ", plain") + ", kb " + std::to_string(kb) + ", row " + std::to_string(t) + " of " +
                                 std::to_string(nt) + ", weight row " + std::to_string(i) + ": " + std::to_string(y[(size_t) t][i]) + ", want " + std::to_string(want));
                    }
            }
    if (!fails) std::printf("ok: gate_up8 = the reference on %ld sums\n", n);
}

void test_down() {
    long n = 0;
    for (int nb : {1, 2, 5, 36})
        for (int ng : {1, 2, 5, 20})
            for (int nt = 1; nt <= 8; ++nt)
                for (int round = 0; round < 12; ++round) {
                    const Kind kind = (Kind) (round % 3);
                    const bool packed = round / 3 % 2, end = round / 6 % 2;
                    const int t0 = (int) (rnd() % 3) * 8, pf = pfs[rnd() % 8];
                    const size_t run = (size_t) ng * 136;
                    std::vector<std::unique_ptr<Edge>> keep;
                    // each block's rows with nothing mapped behind them; the first block's fix the stride
                    const size_t pg = (size_t) sysconf(_SC_PAGESIZE), bs = (run + pg - 1) / pg * pg + pg;
                    Edge area((size_t) nb * bs - pg, false);
                    for (int b = 0; b + 1 < nb; ++b)
                        if (mprotect(area.p + (size_t) (b + 1) * bs - pg, pg, PROT_NONE)) throw std::runtime_error("mprotect");
                    uint8_t* const w0 = area.p + (end ? bs - pg - run : 0);
                    std::vector<uint8_t> plain((size_t) nb * run);
                    for (size_t b = 0; b < plain.size(); b += 17) put_block(&plain[b], kind);
                    for (int b = 0; b < nb; ++b)
                        for (int g = 0; g < ng; ++g) {
                            const uint8_t* from = &plain[(size_t) b * run + (size_t) g * 136];
                            uint8_t* to = w0 + (size_t) b * bs + (size_t) g * 136;
                            const uint8_t* row[8];
                            for (int r = 0; r < 8; ++r) row[r] = from + r * 17;
                            if (packed) pack_tile(to, row);
                            else std::memcpy(to, from, 136);
                        }
                    mx::Rows x;
                    x.qs = 32;
                    std::vector<float*> out;
                    for (int t = 0; t < nt; ++t) {
                        keep.push_back(std::make_unique<Edge>((size_t) nb * 32, end));
                        int8_t* q = keep.back()->as<int8_t>();
                        keep.push_back(std::make_unique<Edge>((size_t) nb * 4, end));
                        float* d = keep.back()->as<float>();
                        keep.push_back(std::make_unique<Edge>((size_t) nb * sizeof(mx::Aux), end));
                        mx::Aux* a = keep.back()->as<mx::Aux>();
                        for (int b = 0; b < nb; ++b) {
                            if (kind == SANE) {   // through quant32, as in a run
                                float h[32];
                                for (float& v : h) v = (float) (int32_t) rnd() * 1e-9f;
                                mx::quant32(h, q + b * 32, d + b, a + b);
                            } else {
                                uint8_t blk[36] = {};
                                put_values((int8_t*) blk + 4, kind);
                                mx::prep_row(blk, 1, d + b, a + b);
                                std::memcpy(q + b * 32, blk + 4, 32);
                                uint32_t bits = rnd();
                                if (kind == EXTREME) bits &= 0x80ffffffu;   // denormal, or next to it
                                std::memcpy(d + b, &bits, 4);
                            }
                        }
                        x.q[t0 + t] = q, x.d[t0 + t] = d, x.a[t0 + t] = a;
                        keep.push_back(std::make_unique<Edge>((size_t) ng * 32, end));
                        out.push_back(keep.back()->as<float>());
                        for (int i = 0; i < ng * 8; ++i) out.back()[i] = std::nanf("7");
                    }
                    mx::down8(nt, packed, w0, bs, nb, ng, x, t0, out.data(), pf);
                    for (int t = 0; t < nt; ++t)
                        for (int i = 0; i < ng * 8; ++i, ++n) {
                            float want = 0.0f;
                            for (int b = 0; b < nb; ++b) {
                                const uint8_t* wb = &plain[(size_t) b * run + (size_t) i * 17];
                                want = std::fma((float) ref::block_tot(wb, x.q[t0 + t] + b * 32), ref::e8_half(wb[0]) * x.d[t0 + t][b], want);
                            }
                            if (!same(out[(size_t) t][i], want))
                                fail(std::string("down8, ") + kinds[kind] + (packed ? ", packed" : ", plain") + ", nb " + std::to_string(nb) + ", ng " + std::to_string(ng) + ", row " +
                                     std::to_string(t) + " of " + std::to_string(nt) + ", output " + std::to_string(i));
                        }
                }
    if (!fails) std::printf("ok: down8 = the reference on %ld sums\n", n);
}

void test_quant() {
    long n = 0;
    Edge h0(128, true), h1(128, false), q0(32, true), q1(32, false);
    const auto one = [&](const float* v, const char* what) {
        int8_t want[32];
        float dw;
        ref::quant_h(v, want, &dw);
        for (int k = 0; k < 4; ++k, ++n) {
            Edge &h = k & 1 ? h0 : h1, &q = k & 1 ? q0 : q1;
            std::memcpy(h.p, v, 128);
            float d = -1.0f;
            mx::Aux a{77};
            const unsigned csr = _mm_getcsr();
            if (k & 2) _mm_setcsr(csr | 0x8040);   // flush to zero, denormals are zero
            const unsigned set = _mm_getcsr();
            mx::quant32(h.as<float>(), q.as<int8_t>(), &d, &a);
            const bool kept = ((_mm_getcsr() ^ set) & ~0x3fu) == 0;
            _mm_setcsr(csr);
            const mx::Aux aw = mx::aux_of(_mm256_loadu_si256((const __m256i*) want));
            if (std::memcmp(q.p, want, 32) || !same(d, dw) || std::memcmp(&a, &aw, sizeof a) || !kept)
                fail(std::string("quant32, ") + what + (k & 2 ? ", flushing to zero" : "") + (kept ? "" : ": the thread's setting is changed"));
        }
    };
    float v[32];
    for (int k = 0; k < 20000; ++k) {
        for (float& f : v) {
            const uint32_t b = rnd();
            std::memcpy(&f, &b, 4);
        }
        one(v, "any bits");
    }
    for (int e = -149; e <= 127; ++e)   // every size of block, where values fall on both sides of the denormals
        for (int k = 0; k < 40; ++k) {
            const float top = std::ldexp(1.0f + (float) (rnd() % 1024) / 1024.0f, e);
            for (float& f : v) f = top * ((float) (rnd() >> 8) / 8388608.0f - 1.0f);
            v[rnd() % 32] = top;
            one(v, "one size of block after another");
        }
    for (int e = -120; e <= 100; ++e)   // scales that are powers of two: exact halves, and their neighbours on both sides
        for (int k = 0; k < 8; ++k) {
            v[0] = std::ldexp(127.0f, e);
            for (int j = 1; j < 32; ++j) {
                float f = (float) ((int) (rnd() % 254) - 127) + 0.5f;
                if (j < 9) f = j % 2 ? 0.5f : -0.5f;
                if (j % 3) f = std::nextafter(f, j % 3 == 1 ? 1e9f : -1e9f);
                v[j] = std::ldexp(f, e);
            }
            one(v, "halves");
        }
    if (!fails) std::printf("ok: quant32 = the reference on %ld blocks, whatever the flush-to-zero setting\n", n);
}

void test_prep() {
    for (int kb : {1, 160, 65536}) {
        Edge x((size_t) kb * 36, true), d((size_t) kb * 4, true), a((size_t) kb * sizeof(mx::Aux), true);
        for (size_t i = 0; i < x.n; ++i) x.p[i] = (uint8_t) rnd();
        for (int k = 0; k < kb; ++k) {
            const uint16_t h = (uint16_t) k;
            std::memcpy(x.p + k * 36, &h, 2);
        }
        mx::prep_row(x.p, kb, d.as<float>(), a.as<mx::Aux>());
        for (int k = 0; k < kb; ++k) {
            int s[2] = {0, 0};
            for (int j = 0; j < 32; ++j) s[j % 4 >= 2] -= 12 * (int8_t) x.p[k * 36 + 4 + j];
            if (!same(d.as<float>()[k], ref::half_to_float((uint16_t) k))) fail("prep_row: scale " + std::to_string(k));
            if ((int16_t) a.as<mx::Aux>()[k].off != s[0] || a.as<mx::Aux>()[k].off >> 16 != s[1]) fail("prep_row: Aux of block " + std::to_string(k));
        }
    }
    if (!fails) std::printf("ok: prep_row, every f16 scale\n");
}

// Which of two NaNs a sum keeps, the accumulator's or the scale's, is the instruction's rule, by the operands' places. So: NaNs that
// differ in every scale of a row, quiet and signalling, of both signs, first met at each block; and the NaN that infinity makes with 0
void test_nans() {
    const int fails0 = fails, kb = 6;
    long n = 0, different = 0;
    std::vector<uint8_t> plain(8 * (size_t) kb * 17), packed(plain.size());
    for (int round = 0; round < 4000; ++round) {
        for (int b = 0; b < 8 * kb; ++b) {
            put_block(&plain[(size_t) b * 17], SANE);
            if (rnd() % 4 == 0) std::memset(&plain[(size_t) b * 17 + 1], 0, 16);   // a sum of 0
        }
        for (int k = 0; k < kb; ++k) {
            const uint8_t* row[8];
            for (int r = 0; r < 8; ++r) row[r] = &plain[(size_t) (r * kb + k) * 17];
            pack_tile(&packed[(size_t) k * 136], row);
        }
        const int nt = 1 + round % 8, first = (int) (rnd() % kb);
        std::vector<std::vector<uint8_t>> in((size_t) nt, std::vector<uint8_t>((size_t) kb * 36));
        std::vector<std::vector<int8_t>> q((size_t) nt, std::vector<int8_t>((size_t) kb * 32));
        std::vector<std::vector<float>> d((size_t) nt, std::vector<float>((size_t) kb)), dn = d;
        std::vector<std::vector<mx::Aux>> a((size_t) nt, std::vector<mx::Aux>((size_t) kb));
        alignas(32) float y[2][8][8], z[2][8][8];
        float *yo[2][8], *zo[2][8];
        mx::Rows x, h;
        x.qs = 36, h.qs = 32;
        for (int t = 0; t < nt; ++t) {
            for (int k = 0; k < kb; ++k) {
                uint8_t* blk = &in[(size_t) t][(size_t) k * 36];
                const bool odd = k >= first && rnd() % 4;
                const uint16_t f16 = !odd ? 0x2e00 : rnd() % 4 ? (uint16_t) ((rnd() & 0x8000) | 0x7c00 | (1 + rnd() % 1023)) : (uint16_t) ((rnd() & 0x8000) | 0x7c00);
                std::memcpy(blk, &f16, 2);
                put_values((int8_t*) blk + 4, WILD);
                std::memcpy(&q[(size_t) t][(size_t) k * 32], blk + 4, 32);
                const uint32_t f32 = !odd ? 0x3dc00000u : rnd() % 4 ? (rnd() & 0x80000000u) | 0x7f800000u | (1 + rnd() % 0x7fffff) : (rnd() & 0x80000000u) | 0x7f800000u;
                std::memcpy(&dn[(size_t) t][(size_t) k], &f32, 4);
            }
            mx::prep_row(in[(size_t) t].data(), kb, d[(size_t) t].data(), a[(size_t) t].data());
            x.q[t] = (const int8_t*) in[(size_t) t].data() + 4, x.d[t] = d[(size_t) t].data(), x.a[t] = a[(size_t) t].data();
            h.q[t] = q[(size_t) t].data(), h.d[t] = dn[(size_t) t].data(), h.a[t] = a[(size_t) t].data();
            for (int l = 0; l < 2; ++l) yo[l][t] = y[l][t], zo[l][t] = z[l][t];
        }
        // (down's blocks are kb strips of eight rows: the same weights, a tile a block)
        std::vector<uint8_t> strips(plain.size());
        for (int r = 0; r < 8; ++r)
            for (int k = 0; k < kb; ++k) std::memcpy(&strips[(size_t) (k * 8 + r) * 17], &plain[(size_t) (r * kb + k) * 17], 17);
        for (int l = 0; l < 2; ++l) {
            mx::gate_up8(nt, l, l ? packed.data() : plain.data(), (size_t) kb * 17, kb, x, 0, yo[l], 0, nullptr);
            mx::down8(nt, l, l ? packed.data() : strips.data(), 136, kb, 1, h, 0, zo[l], 0);
        }
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < 8; ++r) {
                const float up = ref::row_q81(&plain[(size_t) (r * kb) * 17], in[(size_t) t].data(), kb);
                float down = 0.0f;
                uint32_t was = 0;
                for (int k = 0; k < kb; ++k) {
                    const uint8_t* wb = &plain[(size_t) (r * kb + k) * 17];
                    const float s = ref::e8_half(wb[0]) * dn[(size_t) t][(size_t) k];
                    uint32_t bits;
                    std::memcpy(&bits, &s, 4);
                    if (down != down && s != s && bits != was) ++different;
                    down = std::fma((float) ref::block_tot(wb, &q[(size_t) t][(size_t) k * 32]), s, down);
                    std::memcpy(&was, &down, 4);
                }
                for (int l = 0; l < 2; ++l, n += 2) {
                    if (!same(y[l][t][r], up)) fail("gate_up8: another NaN than the reference's");
                    if (!same(z[l][t][r], down)) fail("down8: another NaN than the reference's");
                }
            }
    }
    if (fails == fails0) std::printf("ok: NaNs, the reference's bits on %ld sums; %ld times one NaN met another\n", n, different);
}

}  // namespace

int main() {
    _mm_setcsr(0x1f80);
    test_prep();
    test_quant();
    test_gate_up();
    test_down();
    test_nans();
    std::printf("cpu_kernel_test: %s\n", fails ? (std::to_string(fails) + " FAILED").c_str() : "all passed");
    return fails ? 1 : 0;
}
