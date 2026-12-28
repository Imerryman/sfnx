// VTQ T2.5 on the AVX2 pool, with official blocks and scalar original-coordinate terms.
#include <immintrin.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "../src/cpu_iq_ref.hpp"
#include "../src/cpu_pool.hpp"
#include "../src/cpu_vtq_ref.hpp"
#include "../src/tier_dev.hpp"

namespace fnx::cpu {
#include "../src/cpu_vtq.inc"
}

namespace {

using namespace fnx;
using namespace fnx::cpu;

using Block = std::array<uint8_t, vtq::BLOCK_BYTES>;
constexpr int MAX_ROWS = 8;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

std::vector<Block> samples() {
    std::vector<Block> blocks(64);
    std::ifstream f("data/ds41-layout/official-VTQ-T2P5-samples.bin", std::ios::binary);
    require(bool(f.read(reinterpret_cast<char*>(blocks.data()), blocks.size() * sizeof(Block))), "read official samples");
    require(f.peek() == EOF, "official sample count");
    return blocks;
}

void check_dots(const std::vector<Block>& samples) {
    constexpr int GROUPS = 4 * vtq::FF_PER_BLOCK;
    constexpr size_t tile_stride = vtq::TILE_BYTES + 32;
    std::mt19937 rng(0x741);
    for (int family = 0; family < 4; ++family) {
        std::array<uint8_t, 4 * tile_stride> tiles{};
        for (int b = 0; b < 4; ++b) {
            Block raw[vtq::ROWS];
            for (int r = 0; r < vtq::ROWS; ++r) {
                raw[r] = samples[(32 * family + vtq::ROWS * b + r) % samples.size()];
                if (family >= 2) {
                    for (auto& byte : raw[r]) byte = uint8_t(rng());
                    constexpr uint16_t edges[] = {0, 0x8000, 1, 0x83ff, 0x0400, 0x3c00, 0x7bff, 0xfbff};
                    const uint16_t scale = edges[(r + b + family) % vtq::ROWS];
                    raw[r][0] = uint8_t(scale);
                    raw[r][1] = uint8_t(scale >> 8);
                }
            }
            vtq::pack_tile(raw[0].data(), sizeof(Block), tiles.data() + b * tile_stride);
        }
        for (const size_t stride : {32, 36}) {
            constexpr int MANY = MB_ENT_ROWS + MAX_ROWS;
            int8_t q[MANY][GROUPS * 36] = {};
            std::array<int16_t, MANY * GROUPS * 32> rotated;
            std::array<float, MANY * GROUPS> d;
            for (int t = 0; t < MANY; ++t)
                for (int u = 0; u < GROUPS; ++u) {
                    for (int j = 0; j < vtq::VALUES; ++j)
                        q[t][u * stride + j] = t == 0 ? -128 : t == 1 ? 127 : int(rng() % 256) - 128;
                    const int at = t * GROUPS + u;
                    d[at] = std::ldexp(float(rng() % 255 + 1), -8 - (u % 7));
                    vtqk::rotate_group(q[t] + u * stride, u % vtq::FF_PER_BLOCK, rotated.data() + at * 32);
                }
            for (int start = 0; start < GROUPS; ++start) {
                const auto* tile = tiles.data() + vtq::dn_first(start) * tile_stride;
                const int first = start % vtq::FF_PER_BLOCK;
                for (int width = 1; width <= GROUPS - start; ++width) {
                    float got[MANY][vtq::ROWS];
                    const vtqk::Rows x{rotated.data() + start * 32, d.data() + start, GROUPS, nullptr, got[0], vtq::ROWS};
                    for (int n = 1; n <= MANY; n = n == MAX_ROWS ? MANY : n + 1) {
                        vtqk::project(tile, tile_stride, first, width, x, n);
                        for (int t = 0; t < n; ++t)
                            for (int r = 0; r < vtq::ROWS; ++r) {
                                const float want = vtq_ref::project(tile, tile_stride, r, first, width,
                                                                    q[t] + start * stride, stride, d.data() + t * GROUPS + start);
                                require(std::memcmp(&want, &got[t][r], sizeof(float)) == 0, "projection bits at a 32-column slice");
                            }
                    }
                }
            }
        }
    }
}

void check_dot_extremes() {
    constexpr int weight = 256, activation = 4096;
    const auto w = _mm256_setr_epi16(weight, weight, weight, weight, -weight, -weight, -weight, -weight,
                                     weight, weight, weight, weight, -weight, -weight, -weight, -weight);
    vtqk::WeightGroup weights;
    for (auto& chunk : weights.chunk) chunk = {w, w};
    for (const int sign : {-1, 1}) {
        int16_t x[vtq::VALUES];
        int32_t got[vtq::ROWS];
        std::fill_n(x, vtq::VALUES, int16_t(sign * activation));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(got), vtqk::dot_group(weights, x));
        for (int r = 0; r < vtq::ROWS; ++r)
            require(got[r] == ((r & 1) ? -sign : sign) * vtq::VALUES * weight * activation, "dot_group extreme pairs");
    }
}

void check_codewords() {
    constexpr int row_of_lane[] = {0, 1, 4, 5, 2, 3, 6, 7};
    const auto put16 = [](uint8_t* dst, unsigned v) {
        dst[0] = uint8_t(v);
        dst[1] = uint8_t(v >> 8);
    };
    const auto& tables = vtqk::tables();
    for (unsigned first = 0; first < (1u << 20); first += vtq::ROWS) {
        uint8_t tile[vtq::TILE_BYTES] = {};
        // One stream per incoming state. Step zero always starts in state zero,
        // so place the codeword in steps 1 through 3 and set the preceding word.
        const int step = 1 + (first / vtq::ROWS) % 3;
        for (unsigned state = 0; state < 4; ++state)
            for (int r = 0; r < vtq::ROWS; ++r) {
                const unsigned codeword = first + r;
                auto* base = tile + vtq::base_offset(state, r);
                put16(base + 2 * (step - 1), ((state & 1) << 1) | ((state & 2) << 2));
                put16(base + 2 * step, codeword);
                put16(tile + vtq::high_offset(state, r), (codeword >> 16) << (4 * step));
            }
        int16_t want[vtq::ROWS][vtq::BLOCK];
        for (int r = 0; r < vtq::ROWS; ++r) vtq::decode_rotated(tile, r, want[r]);
        for (bool pairs : {false, true}) {
            vtqk::Lattice got;
            if (pairs) vtqk::decode_tile<true>(tile, tables, got);
            else vtqk::decode_tile(tile, tables, got);
            for (int q = 0; q < 4; ++q)
                for (int j = 0; j < 4; ++j) {
                    const int at = 16 * q + 64 * (j / 2) + 8 * (j % 2);
                    int8_t broad[32], narrow[32];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(broad), got.stream[q][j].broad);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(narrow), got.stream[q][j].narrow);
                    for (int lane = 0; lane < vtq::ROWS; ++lane)
                        for (int c = 0; c < 4; ++c) {
                            const auto* row = want[row_of_lane[lane]] + at;
                            if (broad[4 * lane + c] != row[c] || narrow[4 * lane + c] != row[c + 4])
                                throw std::runtime_error("decode_tile codeword " + std::to_string(first + row_of_lane[lane]) +
                                                         ", stream " + std::to_string(q) + ", step " + std::to_string(j) +
                                                         (pairs ? ", pair table" : ", broad table"));
                        }
                }
        }
    }
    std::puts("decode_tile: all 2^20 codewords in four incoming states, both tables");
}

struct Expert {
    std::vector<Block> gate, up, down;
};

std::vector<Block> matrix(const std::vector<Block>& samples, int rows, int cols, size_t offset) {
    std::vector<Block> m(size_t(rows) * (cols / vtq::BLOCK));
    for (size_t i = 0; i < m.size(); ++i) m[i] = samples[(offset + i) % samples.size()];
    return m;
}

float canonical_row(const Block* row, int from, int to, const int8_t* q, size_t stride, const float* d) {
    float acc = 0;
    int16_t w[vtq::BLOCK];
    for (int u = from; u < to; ++u) {
        const Block& block = row[vtq::dn_first(u)];
        if (u == from || u % vtq::FF_PER_BLOCK == 0) {
            vtq::decode_rotated(block.data(), w);
            vtq::inverse_half(w);
            vtq::inverse_half(w + 64);
        }
        const int sum = vtq::sum(w + (u % vtq::FF_PER_BLOCK) * vtq::VALUES, q + (u - from) * stride);
        acc += float(sum) * (vtq::unit_scale(vtq::read16(block.data())) * d[u - from]);
    }
    return acc;
}

std::vector<float> expert_partial(const ExpertShape& s, const Expert& e, const uint8_t* x,
                                  int b0, int b1, float lim) {
    float d[8];
    for (int b = 0; b < s.kb(); ++b) d[b] = xs_h2f(vtq::read16(x + 36 * b));
    const auto* q = reinterpret_cast<const int8_t*>(x + 4);
    std::vector<int8_t> hq((b1 - b0) * 32);
    std::vector<float> hd(b1 - b0);
    for (int b = b0; b < b1; ++b) {
        float h[32];
        for (int i = 0; i < 32; ++i) {
            const int at = (b * 32 + i) * (s.k_in / vtq::BLOCK);
            const float g = canonical_row(e.gate.data() + at, 0, s.kb(), q, 36, d);
            const float u = canonical_row(e.up.data() + at, 0, s.kb(), q, 36, d);
            h[i] = ref::act(s.act, lim, g, u);
        }
        ref::quant_h(h, hq.data() + (b - b0) * 32, &hd[b - b0]);
    }
    std::vector<float> y(s.n_out);
    for (int r = 0; r < s.n_out; ++r)
        y[r] = canonical_row(e.down.data() + r * (s.ff / vtq::BLOCK), b0, b1, hq.data(), 32, hd.data());
    return y;
}

void check_pool(const std::vector<Block>& blocks, const std::vector<int>& nodes, int split) {
    const ExpertShape s{256, 384, 16, 5};
    constexpr int T = 9, K = 3;
    constexpr float lim = 10;
    AllocOpts alloc;
    alloc.pack8 = true;
    LayerKinds kinds;
    kinds.t2p5 = true;
    NumaArena arena(s, nodes, {2}, alloc, {kinds});
    Expert experts[2];
    for (int e = 0; e < 2; ++e) {
        experts[e] = {matrix(blocks, s.ff, s.k_in, 11 + 17 * e), matrix(blocks, s.ff, s.k_in, 41 + 11 * e),
                      matrix(blocks, s.n_out, s.ff, 3 + 13 * e)};
        arena.fill(0, e, experts[e].gate.data(), experts[e].up.data(), experts[e].down.data());
        arena.set_slot(0, e, e);
    }
    if (nodes.size() == 2) {
        require(arena.b1(0) == arena.b0(1) && arena.b0(1) % vtq::FF_PER_BLOCK == 2, "two parts share a split block");
        require(arena.vtq_down_first(1) == arena.vtq_down_count(0) - 1, "both parts have the boundary block");
    }
    MbLayout layout{s.k_in, s.n_out, arena.parts(), 2, 4};
    std::unique_ptr<void, decltype(&std::free)> mem(std::aligned_alloc(64, layout.bytes()), &std::free);
    require(bool(mem), "mailbox memory");
    std::memset(mem.get(), 0, layout.bytes());
    const tier::FakeCard card{layout, mem.get(), K};
    const Topology topo = topology();
    PoolOpts po;
    po.threads = 2;
    po.caller_cpu = topo.node_cores(nodes[0])[0].cpus[0];
    po.gu_split = split;
    po.dn_rows = 8;
    if (nodes.size() == 2) po.vtq = {true, true, true};
    CpuPool pool(arena, po);
    SvcOpts opts;
    opts.cpu = po.caller_cpu;
    opts.lim = {lim};
    std::atomic<bool> sum{false};
    opts.sum = &sum;
    MbService service(pool, {{mem.get(), layout}}, opts);
    constexpr int qrow = 8 * 36;
    std::vector<uint8_t> x(T * qrow);
    std::mt19937 rng(75);
    for (int t = 0; t < T; ++t) {
        std::vector<float> f(s.k_in);
        for (float& v : f) v = std::ldexp(float(int(rng() % 255) - 127), -6);
        ref::q81_row(f.data(), s.k_in, x.data() + t * qrow);
    }
    // Row zero is hot-only. Other rows mix one hot expert and two cold ones, listed in reverse id order.
    int picks[T * K] = {2, 3, 4};
    float weights[T * K] = {};
    for (int t = 1; t < T; ++t) {
        picks[t * K + 0] = 2;
        picks[t * K + 1] = 1;
        picks[t * K + 2] = 0;
        weights[t * K + 1] = 0.4f - t * 0.025f;
        weights[t * K + 2] = 0.1f + t * 0.075f;
    }
    const auto now_ns = [] {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    };
    using Window = std::array<std::vector<float>, T>;
    std::vector<Window> expected(nodes.size());
    for (int p = 0; p < arena.parts(); ++p)
        for (int t = 1; t < T; ++t) {
            auto a = expert_partial(s, experts[0], x.data() + t * qrow, arena.b0(p), arena.b1(p), lim);
            auto b = expert_partial(s, experts[1], x.data() + t * qrow, arena.b0(p), arena.b1(p), lim);
            for (int r = 0; r < s.n_out; ++r) a[r] = std::fma(weights[t * K + 1], b[r], std::fma(weights[t * K + 2], a[r], 0.0f));
            expected[p][t] = std::move(a);
        }
    for (int joined = 0; joined < arena.parts(); ++joined) {
        sum.store(joined != 0, std::memory_order_relaxed);
        const uint32_t seq = tier::call_seq(1 + joined, 0);
        auto* response = layout.resp(mem.get(), layout.slot_of(seq));
        *layout.part(response, 0, 0) = -17.0f;
        require(card.publish(seq, 0, T, picks, weights, [&](int e) { return arena.slot_of(0, e) >= 0; }, x.data()) == 2,
                "only the cold experts were published");
        require(card.wait(seq, 3000000000ull, now_ns) == tier::W_DONE, "mixed mailbox answer");
        require(response->rows == 0x1fe && response->parts == uint32_t(joined ? 1 : arena.parts()) &&
                    *layout.part(response, 0, 0) == -17.0f,
                "hot-only row is excluded");
        for (unsigned p = 0; p < response->parts; ++p)
            for (int t = 1; t < T; ++t)
                for (int r = 0; r < s.n_out; ++r) {
                    const float want = joined ? expected[0][t][r] + expected[1][t][r] : expected[p][t][r];
                    require(std::memcmp(&want, layout.part(response, p, t) + r, sizeof(float)) == 0, "mixed mailbox partial bits");
                }
    }
    std::printf("pool: %d part(s), nodes %d%s, gate/up split %d, mixed hot and cold picks\n",
                arena.parts(), nodes[0], nodes.size() == 1 ? "" : ("," + std::to_string(nodes[1])).c_str(), split);
}

void inverse(const int16_t* lattice, __m256i (&w)[8]) {
    for (int v = 0; v < 8; ++v)
        w[v] = vtqk::hadamard16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lattice + 16 * v)));
    for (int v = 0; v < 8; v += 2) vtqk::butterfly(w[v], w[v + 1]);
    for (int v : {0, 1, 4, 5}) vtqk::butterfly(w[v], w[v + 2]);
    for (int v = 0; v < 8; ++v) w[v] = _mm256_sign_epi16(w[v], vtqk::diagonal(v));
}

vtqk::Q32 combine(const int16_t* lattice, int group) {
    const int16_t* p = lattice + group / 2 * 64;
    auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
    auto lo2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
    auto hi2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 48));
    return group % 2 ? vtqk::Q32{_mm256_sub_epi16(lo, lo2), _mm256_sub_epi16(hi, hi2)}
                     : vtqk::Q32{_mm256_add_epi16(lo, lo2), _mm256_add_epi16(hi, hi2)};
}

void check_batches(const std::vector<Block>& blocks, const std::vector<int>& nodes) {
    using Kind = iq::Kind;
    const ExpertShape s{256, 768, 128, 1};
    const std::vector<LayerKinds> kinds{{Kind::MXFP4, Kind::MXFP4, true}, {}, {Kind::IQ3_XXS, Kind::IQ3_XXS}};
    AllocOpts alloc;
    alloc.pack8 = true;
    NumaArena arena(s, nodes, {1, 1, 1}, alloc, kinds);
    const Expert vtq_expert{matrix(blocks, s.ff, s.k_in, 9), matrix(blocks, s.ff, s.k_in, 29), matrix(blocks, s.n_out, s.ff, 3)};
    arena.fill(0, 0, vtq_expert.gate.data(), vtq_expert.up.data(), vtq_expert.down.data());

    std::mt19937 rng(41);
    const auto legacy_matrix = [&](Kind kind, int rows, int cols) {
        const int width = kind == Kind::MXFP4 ? 32 : iq::BLOCK;
        const size_t bytes = kind == Kind::MXFP4 ? 17 : iq::block_bytes(kind);
        std::vector<uint8_t> w(size_t(rows) * (cols / width) * bytes);
        for (auto& v : w) v = uint8_t(rng());
        for (size_t at = 0; at < w.size(); at += bytes) {
            if (kind == Kind::MXFP4) w[at] = 120 + rng() % 4;
            else w[at] = uint8_t(rng()), w[at + 1] = 0x20;
        }
        return w;
    };
    std::array<std::array<std::vector<uint8_t>, 3>, 2> legacy;
    for (int l = 1; l <= 2; ++l) {
        auto& w = legacy[l - 1];
        w = {legacy_matrix(kinds[l].gu, s.ff, s.k_in), legacy_matrix(kinds[l].gu, s.ff, s.k_in),
             legacy_matrix(kinds[l].dn, s.n_out, s.ff)};
        arena.fill(l, 0, w[0].data(), w[1].data(), w[2].data());
    }
    constexpr int T = 21, qrow = 8 * 36;
    constexpr float lim = 10;
    std::vector<uint8_t> x(2 * T * qrow);
    for (int t = 0; t < 2 * T; ++t) {
        float f[256];
        for (float& v : f) v = std::ldexp(float(int(rng() % 255) - 127), -6);
        ref::q81_row(f, s.k_in, x.data() + t * qrow);
    }
    std::vector<std::vector<float>> out(nodes.size(), std::vector<float>(2 * T * s.n_out));
    Batch b[2] = {};
    MbEnt entry[2] = {};
    int slot = 0;
    for (int i = 0; i < 2; ++i) {
        entry[i].n = T;
        for (int t = 0; t < T; ++t) entry[i].row[t] = (i ? T - t - 1 : t), entry[i].w[t] = 0.5f;
        b[i].nrows = T;
        b[i].xq = x.data() + i * T * qrow;
        b[i].xq_row = qrow;
        b[i].ent = &entry[i];
        b[i].slot = &slot;
        b[i].nent = 1;
        b[i].lim = lim;
        b[i].out_stride = s.n_out;
        for (int p = 0; p < arena.parts(); ++p) b[i].out[p] = out[p].data() + i * T * s.n_out;
    }
    const Topology topo = topology();
    for (const int split : {0, 2}) {
        PoolOpts opts;
        opts.threads = 2;
        opts.caller_cpu = topo.node_cores(nodes[0])[0].cpus[0];
        opts.max_batches = 2;
        opts.gu_split = split;
        opts.dn_rows = 0;
        if (split == 2) opts.vtq = {true, true, true};
        CpuPool pool(arena, opts);
        for (const int l : {0, 1, 2, 0}) {
            for (auto& batch : b) batch.layer = l;
            uint32_t masks[2];
            CpuPool::Last dispatch;
            pool.run(b, 2, masks, &dispatch);
            require(masks[0] == (1u << T) - 1 && masks[1] == masks[0] && dispatch.experts == 1 &&
                        dispatch.gu_split == 2 && dispatch.dn_rows == 64, "two-batch dispatch");
            for (int p = 0; p < arena.parts(); ++p)
                for (int t = 0; t < 2 * T; ++t) {
                    std::vector<float> want(s.n_out);
                    const uint8_t* input = x.data() + t * qrow;
                    const int from = arena.b0(p), to = arena.b1(p);
                    if (l == 0) want = expert_partial(s, vtq_expert, input, from, to, lim);
                    else {
                        const auto& w = legacy[l - 1];
                        const ref::Expert expert{w[0].data(), w[1].data(), w[2].data()};
                        if (l == 1) ref::expert_part(s, lim, expert, input, from, to, want.data());
                        else ref::iq_expert_part(s, kinds[l], lim, expert, input, from, to, kern::iq_tabs(), want.data());
                    }
                    for (float& v : want) v = std::fma(0.5f, v, 0.0f);
                    require(std::memcmp(want.data(), out[p].data() + t * s.n_out, s.n_out * sizeof(float)) == 0,
                            "two-batch mixed layer bits");
                }
        }
    }
    std::puts("pool: 42 rows in two batches, 128 outputs, splits 0 and 2, VTQ/MXFP4/IQ3_XXS layers");
}

template <class Work>
double cycles(Work work) {
    constexpr int iters = 32768;
    double trials[9];
    for (double& trial : trials) {
        _mm_lfence();
        const uint64_t begin = __rdtsc();
        _mm_lfence();
        for (int i = 0; i < iters; ++i) work();
        _mm_lfence();
        trial = double(__rdtsc() - begin) / iters;
    }
    std::sort(std::begin(trials), std::end(trials));
    return trials[4];
}

void transform_cycles(const std::vector<Block>& samples, int cpu) {
    require(pin_self(cpu), "pin the transform measurement");
    alignas(32) int16_t lattice[vtq::BLOCK];
    alignas(32) int8_t q[vtq::BLOCK];
    vtq::decode_rotated(samples.front().data(), lattice);
    for (int i = 0; i < vtq::BLOCK; ++i) q[i] = int8_t(lattice[i]);

    const auto inverse_ticks = cycles([&] {
        __m256i w[8];
        inverse(lattice, w);
        asm volatile("" : : "x"(w[0]), "x"(w[1]), "x"(w[2]), "x"(w[3]), "x"(w[4]), "x"(w[5]), "x"(w[6]), "x"(w[7]) : "memory");
    });
    const auto forward = cycles([&] {
        vtqk::Q32 x[4];
        for (int u = 0; u < 4; ++u) x[u] = vtqk::forward(vtqk::widen(q + u * 32), u);
        asm volatile("" : : "x"(x[0].lo), "x"(x[0].hi), "x"(x[1].lo), "x"(x[1].hi),
                            "x"(x[2].lo), "x"(x[2].hi), "x"(x[3].lo), "x"(x[3].hi) : "memory");
    });
    const auto combine_ticks = cycles([&] {
        vtqk::Q32 w[4];
        for (int u = 0; u < 4; ++u) w[u] = combine(lattice, u);
        asm volatile("" : : "x"(w[0].lo), "x"(w[0].hi), "x"(w[1].lo), "x"(w[1].hi),
                            "x"(w[2].lo), "x"(w[2].hi), "x"(w[3].lo), "x"(w[3].hi) : "memory");
    });
    std::printf("Hadamard per 128 values, hot inputs, median TSC ticks: weight inverse %.1f, activation forward %.1f, paired weights %.1f\n",
                inverse_ticks, forward, combine_ticks);

    // Use real blocks with different states in each of the tile's eight rows.
    std::array<Block, vtq::ROWS> raw;
    for (int r = 0; r < vtq::ROWS; ++r) raw[r] = samples[r + 5];
    std::array<uint8_t, vtq::TILE_BYTES> tile;
    vtq::pack_tile(raw[0].data(), sizeof(Block), tile.data());
    const auto& tab = vtqk::tables();
    vtqk::Lattice codes;
    vtqk::decode_tile(tile.data(), tab, codes);
    const auto scalar = cycles([&] {
        int16_t v[vtq::ROWS][vtq::BLOCK];
        for (int r = 0; r < vtq::ROWS; ++r) vtq::decode_rotated(tile.data(), r, v[r]);
        asm volatile("" : : "m"(v) : "memory");
    });
    const auto avx = cycles([&] {
        vtqk::Lattice v;
        vtqk::decode_tile(tile.data(), tab, v);
        asm volatile("" : : "m"(v) : "memory");
    });
    const auto pairs = cycles([&] {
        vtqk::Lattice v;
        vtqk::decode_tile<true>(tile.data(), tab, v);
        asm volatile("" : : "m"(v) : "memory");
    });
    vtqk::WeightGroup wg[4];
    for (int u = 0; u < 4; ++u) vtqk::prepare_group(codes, u, wg[u]);
    const auto prepare = cycles([&] {
        vtqk::WeightGroup w[4];
        for (int u = 0; u < 4; ++u) vtqk::prepare_group(codes, u, w[u]);
        asm volatile("" : : "m"(w) : "memory");
    });
    alignas(32) int16_t x[vtq::BLOCK];
    for (int u = 0; u < 4; ++u) vtqk::rotate_group(q + u * 32, u, x + u * 32);
    const auto dot = cycles([&] {
        const auto a = vtqk::dot_group(wg[0], x);
        const auto b = vtqk::dot_group(wg[1], x + 32);
        const auto c = vtqk::dot_group(wg[2], x + 64);
        const auto d = vtqk::dot_group(wg[3], x + 96);
        asm volatile("" : : "x"(a), "x"(b), "x"(c), "x"(d) : "memory");
    });
    std::printf("TSC ticks/128 weight values, eight-row tile: trellis scalar %.1f, broad-table AVX2 %.1f, pair-table AVX2 %.1f, pair and pack %.1f, integer dot for one input %.1f\n",
                scalar / 8, avx / 8, pairs / 8, prepare / 8, dot / 8);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool measure = argc == 2 && std::strcmp(argv[1], "--cycles") == 0;
        require(argc == 1 || measure, "usage: bin/cpu_vtq_test [--cycles]");
        const auto blocks = samples();
        check_dots(blocks);
        check_dot_extremes();
        check_codewords();
        const Topology topo = topology();
        std::vector<int> nodes;
        for (int n : topo.nodes)
            if (topo.mem_ok(n)) nodes.push_back(n);
        require(!nodes.empty(), "a NUMA node with CPUs and memory is required");
        const int n0 = nodes.front(), n1 = nodes.size() > 1 ? nodes[1] : n0;
        check_pool(blocks, {n0}, 1);
        check_pool(blocks, {n0, n1}, 4);
        check_batches(blocks, {n0, n1});
        if (measure) transform_cycles(blocks, topo.node_cores(n0)[0].cpus[0]);
        std::puts("cpu_vtq_test: OK");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cpu_vtq_test: %s\n", e.what());
        return 1;
    }
}
