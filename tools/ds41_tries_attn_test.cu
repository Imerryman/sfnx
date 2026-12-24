// FNX_DS41_TILE_BY_KEY, _GRID_CARRY and _QUERY_ONCE (src/ds41_tries.hpp) against the kernels they stand in for, on one card and without a model: every byte (check), then times by turns (time).
// The kernels' own source is part of this program, so that each can be launched alone, compiled as the engine's object is (no fast math: the grids' division is one that rounds right).
#include "../src/ds41_attn.cu"
#include "ds41_tries_test.hpp"

using namespace tries;
namespace da = fnx::ds41_attn;
namespace {
// ---- the exponent of a scale from every number that can be a group's largest, by the way it is and by the carry; and the step that divides by the scale, for one value a number
template <da::Grid G>
__global__ void k_every(unsigned from, unsigned long long* wrong) {
    constexpr bool fp8 = G == da::Grid::WindowFP8;
    unsigned long long n = 0;
    for (unsigned long long i = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x + from; i <= 0x7f800000ull; i += (unsigned long long) gridDim.x * blockDim.x) {
        const unsigned bits = unsigned(i);
        const float a = __uint_as_float(bits);
        const int was = da::scale_exp(ldexpf(1.f, da::log2_ceil(a / (fp8 ? 448 : 6))));
        const int now = bits >= 0x7f800000u ? 128 : fp8 ? int((bits + 0x001fffffu) >> 23) - 135 : int((bits + 0x003fffffu) >> 23) - 129;
        // a value of that group: the same exponent or one far below, other mantissa bits
        const float v = __uint_as_float(bits - min(bits, (bits * 2654435761u >> 28) << 23 | (bits * 40503u & 0x7fffffu)));
        const float s0 = ldexpf(1.f, was), s1 = __uint_as_float(unsigned(now + 127) << 23), u0 = v / s0, u1 = v * __uint_as_float(unsigned(max(127 - now, 0)) << 23);
        n += was != now || __float_as_uint(s0) != __float_as_uint(s1) || __float_as_uint(u0) != __float_as_uint(u1);
    }
    if (n) atomicAdd(wrong, n);
}
void every(cudaStream_t st) {
    Buf<unsigned long long> wrong(2);
    const float low8 = 1e-4f, low4 = 6 * 0x1p-126f;
    unsigned f8, f4;
    std::memcpy(&f8, &low8, 4), std::memcpy(&f4, &low4, 4);
    k_every<da::Grid::WindowFP8><<<640, 256, 0, st>>>(f8, wrong.p), k_every<da::Grid::IndexFP4><<<640, 256, 0, st>>>(f4, wrong.p + 1);
    ck(cudaGetLastError()), ck(cudaStreamSynchronize(st));
    const auto w = wrong.get();
    ++checks;
    std::printf("  every number from the floor to infinity: %u for FP8, %u for FP4; other exponents, scales or quotients: %llu, %llu\n", 0x7f800001u - f8, 0x7f800001u - f4, w[0], w[1]);
    if (w[0] || w[1]) throw std::runtime_error("the carry's exponent is another");
}
// rows of 32-value groups that try the grids: their largest at the thresholds and beside them, at every exponent, both signs; zeros of both signs, numbers below the floors, infinities, NaN
std::vector<float> groups(size_t n, bool wild) {
    std::vector<float> v = normals(n);
    const auto of = [](unsigned b) { float f; std::memcpy(&f, &b, 4); return f; };
    for (size_t g = 0; g < n / 32; ++g) {
        float* p = v.data() + g * 32;
        const unsigned kind = unsigned(g % 8), e = 1 + unsigned(rng() % 253), at = unsigned(rng() % 32), sign = unsigned(rng() & 1) << 31;
        if (kind == 0) continue;
        if (kind < 4) {   // the largest one short of, at and one past 1.5, 1.75 or a power of two times 2^e, the others below it
            const unsigned m[] = {0x400000u, 0x600000u, 0u}, top = (e << 23 | m[rng() % 3]) + (rng() % 3) - 1;
            for (int i = 0; i < 32; ++i) p[i] = of((rng() % top) | (unsigned(rng() & 1) << 31));
            if (rng() & 1) for (int i = 0; i < 32; ++i) p[i] = std::ldexp(of(top), -int(rng() % 8)) * (float(rng() % 1025) / 1024.f) * (rng() & 1 ? 1.f : -1.f);
            p[at] = of(top | sign);
        } else if (kind == 4) for (int i = 0; i < 32; ++i) p[i] = rng() & 1 ? 0.f : -0.f;
        else if (kind == 5) for (int i = 0; i < 32; ++i) p[i] = of((rng() % 0x01400000u) | (unsigned(rng() & 1) << 31));   // around FP4's floor, many below the normal numbers
        else if (kind == 6) for (int i = 0; i < 32; ++i) p[i] *= 1e-5f;                                               // around FP8's
        else if (wild) p[at] = g % 16 == 7 ? of(0x7f800000u | sign) : of(0x7fc00000u | sign);
        else for (int i = 0; i < 32; ++i) p[i] = float(int(rng() % 13) - 6) * (rng() & 1 ? 1.f : .5f);   // ties, and values that are the grid's own
    }
    return v;
}
// rows for the kernels that normalize first: groups of other sizes, 2^-20 to 2^20, and some of zeros
std::vector<float> uneven(size_t n) {
    std::vector<float> v = normals(n);
    for (size_t g = 0; g < n / 32; ++g) {
        const float by = rng() % 9 ? std::ldexp(1.f, int(rng() % 41) - 20) : 0.f;
        for (int i = 0; i < 32; ++i) v[g * 32 + size_t(i)] *= by;
    }
    return v;
}
constexpr int SLOTS = 256, ROWS = 16, HEADS = 16, PAGES = 640, KEYS = PAGES * da::PAGE, STRIDE = 65536;
struct Caches {
    Buf<da::Window> ring{size_t(SLOTS)};
    Buf<da::Compressed> packed{size_t(24) * da::PAGE};
    Buf<da::IndexKey> keys{size_t(KEYS)};
    Buf<da::Compressed*> packed_pages{size_t(PAGES)};
    Buf<da::IndexKey*> key_pages{size_t(PAGES)};
    Buf<float> raw_a{size_t(SLOTS) * 512}, raw_g{size_t(SLOTS) * 512};
    Buf<da::Row> rows{size_t(ROWS)};
    explicit Caches(bool full) {
        std::vector<da::Compressed*> pp;
        std::vector<da::IndexKey*> kp;
        for (int i = 0; i < PAGES; ++i) pp.push_back(packed.p + size_t(i % 24) * da::PAGE), kp.push_back(keys.p + size_t(i) * da::PAGE);
        packed_pages.put(pp), key_pages.put(kp);
        if (!full) return;
        auto w = any_bytes<da::Window>(ring.n);
        for (auto& x : w) for (auto& e : x.scale) e = int16_t(int(rng() % 9) - 8);
        ring.put(w), packed.put(any_bytes<da::Compressed>(packed.n));
        auto k = any_bytes<da::IndexKey>(keys.n);
        for (auto& x : k) for (auto& e : x.scale) e = uint8_t(122 + rng() % 6);
        for (size_t i = 1; i < k.size(); i += 7) k[i] = k[i - 1];   // ties
        keys.put(k), raw_a.put(normals(raw_a.n)), raw_g.put(normals(raw_g.n));
    }
    void at(int pos, int T) {
        std::vector<da::Row> r;
        for (int t = 0; t < T; ++t) r.push_back({pos + t, ring.p, raw_a.p, raw_g.p, packed_pages.p, key_pages.p});
        rows.put(r);
    }
};
std::vector<int> some_picks(int pos, int T, int ratio, bool holes) {
    std::vector<int> p(size_t(ROWS) * 512, -1);
    for (int t = 0; t < T; ++t) {
        const int n = (pos + t + 1) / ratio, m = std::min(n, 512);
        for (int j = 0; j < m; ++j) {
            int id = int((long long) (j + 1) * n / m) - 1;
            if (holes && rng() % 9 == 0) id = rng() & 1 ? -1 : n + int(rng() % 3);   // no pick, or a row that is not to be seen yet
            p[size_t(t) * 512 + j] = id;
        }
    }
    return p;
}
template <bool TURN, bool SMALL, bool BY_KEY>
void tiles(const Buf<float>& q, const Caches& c, int ratio, const Buf<int>& picks, Buf<float>& part, int T, cudaStream_t st) {
    const int w = da::af_window(0), splits = w + (ratio ? da::AF_PICKS : 0);
    da::k_attn_tiles<true, TURN, SMALL, BY_KEY><<<dim3(T, HEADS / da::BA_HEADS, splits), da::BA_THREADS, da::BA_SMEM, st>>>(q.p, c.rows.p, SLOTS, ratio, ratio ? picks.p : nullptr, nullptr, part.p, HEADS, w);
}
void tile_bytes(cudaStream_t st) {
    Caches c(true);
    Buf<float> q(normals(size_t(ROWS) * HEADS * 512, .3f)), part0(da::part_floats(ROWS, HEADS / 8)), part1(part0.n), out0(size_t(ROWS) * HEADS * 512), out1(out0.n), sinks(normals(HEADS));
    Buf<int> picks(size_t(ROWS) * 512);
    for (const int ratio : {0, 1, 2})
        for (const int pos : {0, 5, 30, 31, 120, 126, 127, 200, 255, 300, 511, 1023, 5900})   // short windows, whole ones, the ring's wrap at every place of a tile
            for (const int T : {1, 2, 4, 7, 12, 16}) {
                c.at(pos, T);
                if (ratio) picks.put(some_picks(pos, T, ratio, pos % 2));
                const std::string at = "ratio " + std::to_string(ratio) + " from " + std::to_string(pos) + ", T=" + std::to_string(T);
                part0.zero(), part1.zero();
                tiles<true, true, false>(q, c, ratio, picks, part0, T, st), tiles<true, true, true>(q, c, ratio, picks, part1, T, st);
                same(part0, part1, at + ": the lean tiles");
                part0.zero(), part1.zero();
                tiles<true, false, false>(q, c, ratio, picks, part0, T, st), tiles<true, false, true>(q, c, ratio, picks, part1, T, st);
                same(part0, part1, at + ": the tiles");
                out0.zero(), out1.zero();
                fnx::ds41::set_tries(0), da::attention_many(q.p, sinks.p, c.rows.p, SLOTS, ratio, ratio ? picks.p : nullptr, out0.p, HEADS, T, st);
                fnx::ds41::set_tries(fnx::ds41::TRY_TILE_BY_KEY), da::attention_many(q.p, sinks.p, c.rows.p, SLOTS, ratio, ratio ? picks.p : nullptr, out1.p, HEADS, T, st);
                same(out0, out1, at + ": a bulk read's attention");
            }
    fnx::ds41::set_tries(0);
}
template <class F> void carry_both(F run) {
    using namespace fnx::ds41;
    set_tries(0), run(0), set_tries(TRY_GRID_CARRY), run(1), set_tries(0);
}
void grid_bytes(cudaStream_t st) {
    const auto both = [&](auto run) { carry_both(run); };
    for (int again = 0; again < 12; ++again) {
        const int T = 16, n = 16384;
        const auto v = groups(size_t(T) * n, again % 2);
        for (const auto g : {da::Grid::WindowFP8, da::Grid::IndexFP4}) {
            Buf<float> a(v), b(v);
            both([&](int i) { da::round(i ? b.p : a.p, n, T, g, st); });
            same(a, b, "round, grid " + std::to_string(int(g)) + ", draw " + std::to_string(again));
        }
    }
}
void row_bytes(cudaStream_t st) {
    const auto both = [&](auto run) { carry_both(run); };
    const Buf<float> ones(std::vector<float>(1280, 1.f)), sinks(normals(HEADS));
    for (int again = 0; again < 6; ++again)
        for (const int T : {1, 2, 5, 8, 12, 16}) {
            const std::string at = " at T=" + std::to_string(T) + ", draw " + std::to_string(again);
            Caches a(false), b(false);
            {   // (the same raw rows and keys to begin with)
                const auto ra = normals(a.raw_a.n), rg = normals(a.raw_g.n);
                a.raw_a.put(ra), b.raw_a.put(ra), a.raw_g.put(rg), b.raw_g.put(rg);
            }
            const int pos = again * 251 + 1, ratio = 1 + again % 2;
            a.at(pos, T), b.at(pos, T);
            Caches* c[] = {&a, &b};
            const float loud = again % 3 == 2 ? 1e-20f : 1.f;
            Buf<float> qr(normals(size_t(ROWS) * 1280)), kv(uneven(size_t(ROWS) * 512)), ca(normals(size_t(ROWS) * 512)), cg(normals(size_t(ROWS) * 512)), key(uneven(size_t(ROWS) * 128));
            Buf<int8_t> qq0(size_t(ROWS) * 1280), qq1(qq0.n), lq0(size_t(ROWS) * 512), lq1(lq0.n), aq0(size_t(ROWS) * HEADS * 512), aq1(aq0.n);
            Buf<float> qd0(size_t(ROWS) * 40), qd1(qd0.n), ld0(size_t(ROWS) * 16), ld1(ld0.n), ad0(size_t(ROWS) * HEADS * 16), ad1(ad0.n), kn(normals(512, loud));
            both([&](int i) {
                da::Norms m;
                m.qr = qr.p, m.qr_norm = ones.p, m.qr_q = i ? qq1.p : qq0.p, m.qr_d = i ? qd1.p : qd0.p, m.kv = kv.p, m.kv_norm = kn.p, m.rows = c[i]->rows.p;
                m.ratio = ratio, m.ca = ca.p, m.cg = ratio == 2 ? cg.p : nullptr, m.latent_norm = ones.p, m.latent_q = i ? lq1.p : lq0.p, m.latent_d = i ? ld1.p : ld0.p;
                da::norms(m, SLOTS, T, again % 2, 1e-5f, st);
                da::key_rows(key.p, kn.p, c[i]->rows.p, ratio, T, 1e-5f, st);
            });
            same(a.ring, b.ring, "the window's ring" + at), same(a.packed, b.packed, "compressed rows" + at), same(a.keys, b.keys, "index keys" + at);
            same(qq0, qq1, "the queries' split row" + at), same(lq0, lq1, "the latent's" + at);
            // an output of parts that are drawn, with places that give zeros, tiny and large values
            auto parts = uneven(da::part_floats(ROWS, HEADS / 8) / 32 * 32);
            parts.resize(da::part_floats(ROWS, HEADS / 8));
            for (size_t i = 0; i < parts.size(); ++i) {
                const size_t j = i % (512 + 2);
                if (j >= 512) parts[i] = j == 512 ? float(rng() % 64) / 8 : 1.f + float(rng() % 64);
            }
            Buf<float> part(parts);
            for (const bool lean : {true, false}) {
                both([&](int i) {
                    const dim3 grid(T, HEADS);
                    if (i && lean) da::k_attn_out<true, true><<<grid, 512, 0, st>>>(part.p, sinks.p, a.rows.p, HEADS, 10, again % 2, aq1.p, ad1.p);
                    else if (i) da::k_attn_out<false, true><<<grid, 512, 0, st>>>(part.p, sinks.p, a.rows.p, HEADS, 10, again % 2, aq1.p, ad1.p);
                    else if (lean) da::k_attn_out<true><<<grid, 512, 0, st>>>(part.p, sinks.p, a.rows.p, HEADS, 10, again % 2, aq0.p, ad0.p);
                    else da::k_attn_out<false><<<grid, 512, 0, st>>>(part.p, sinks.p, a.rows.p, HEADS, 10, again % 2, aq0.p, ad0.p);
                });
                same(aq0, aq1, "the attention's split row" + at), same(ad0, ad1, "its scales" + at);
                aq0.zero(), aq1.zero(), ad0.zero(), ad1.zero();
            }
        }
}
// scores of queries as projected, over all keys and over candidates, and the picks among them, ties too: by the carry, or (once) from queries that are made once, by either way. Every buffer is cleared
// before a kernel writes to it: what one leaves alone, the other has to leave alone too
void score_bytes(cudaStream_t st, bool once) {
    using namespace fnx::ds41;
    Caches c(true);
    const int ids = STRIDE / 4;
    std::vector<int> entries(size_t(ROWS) * ids, -1), seen(ROWS);
    Buf<int> E(entries.size()), N(std::vector<int>(ROWS, ids)), S(ROWS), p0(size_t(ROWS) * 512), p1(p0.n);
    Buf<float> s0(size_t(ROWS) * STRIDE), s1(s0.n);
    Buf<int4> room(size_t(ROWS) * da::INDEX_QUERY_BYTES / 16);
    size_t kept = 0, scored = 0;
    for (int again = 0; again < 6; ++again)
        for (const int T : {1, 4, 12, 16})
            for (const int pos : {0, 300, 9000, 40000}) {
                const int ratio = 1 + again % 2;
                c.at(pos, T);
                for (int t = 0; t < T; ++t) {
                    seen[size_t(t)] = (pos + t + 1) / ratio;
                    for (int j = 0, id = 0; j < ids; ++j, id += 1 + int(rng() % 4)) entries[size_t(t) * ids + j] = j % 11 == 3 ? -1 : id;
                }
                E.put(entries), S.put(seen);
                Buf<float> iq(again < 2 ? uneven(size_t(ROWS) * 4096) : groups(size_t(ROWS) * 4096, false)), iw(normals(size_t(ROWS) * 32));
                const auto run = [&](unsigned way, bool made, bool among, Buf<float>& s, Buf<int>& p) {
                    const int stride = among ? ids : STRIDE;
                    s.zero(), p.zero(), set_tries(way);
                    if (made) da::index_query(iq.p, c.rows.p, room.p, T, st);
                    da::index_scores_raw(made ? reinterpret_cast<const float*>(room.p) : iq.p, iw.p, c.rows.p, ratio, among ? E.p : nullptr, among ? N.p : nullptr, s.p, stride, T, st, made);
                    set_tries(0), da::top(s.p, among ? E.p : nullptr, among ? N.p : S.p, stride, 512, p.p, T, st);
                };
                for (const bool among : {false, true}) {
                    const std::string at = std::string(among ? " of candidates" : "") + " from " + std::to_string(pos) + " at T=" + std::to_string(T) + ", draw " + std::to_string(again);
                    run(0, false, among, s0, p0);
                    for (const unsigned way : {0u, unsigned(TRY_GRID_CARRY)}) {
                        if (!once && !way) continue;
                        run(way, once, among, s1, p1);
                        same(s0, s1, "scores" + at), same(p0, p1, "picks" + at);
                    }
                    if (again < 2) for (const float x : s0.get()) kept += x != 0.f && std::isfinite(x), scored += x != 0.f;
                }
            }
    std::printf("  scores that are finite and not zero, in the draws with ordinary queries: %zu (%zu with those that see nothing)\n", kept, scored);
    if (kept < 1000000) throw std::runtime_error("next to no scores to compare: this part shows nothing");
}
void times(cudaStream_t st) {
    using namespace fnx::ds41;
    Other other;
    Caches c(true);
    Buf<float> q(normals(size_t(ROWS) * HEADS * 512, .3f)), part(da::part_floats(ROWS, HEADS / 8)), sinks(normals(HEADS)), out(size_t(ROWS) * HEADS * 512);
    Buf<int> picks(size_t(ROWS) * 512);
    std::puts("FNX_DS41_TILE_BY_KEY");
    for (const int T : {1, 2, 4, 6, 8, 12}) {
        c.at(5000, T), picks.put(some_picks(5000, T, 1, false));
        Pair all;   // (two layers have the window alone, 38 its picks too)
        const Pair alone = compare(st, other, "tiles, window alone", T, [&](bool fresh) { fresh ? tiles<true, true, true>(q, c, 0, picks, part, T, st) : tiles<true, true, false>(q, c, 0, picks, part, T, st); });
        const Pair both = compare(st, other, "tiles, window and picks", T, [&](bool fresh) { fresh ? tiles<true, true, true>(q, c, 1, picks, part, T, st) : tiles<true, true, false>(q, c, 1, picks, part, T, st); });
        all.add(alone, 2), all.add(both, 38), a_check("TILE_BY_KEY", T, all);
    }
    {   // a bulk read: a card's half of the heads for many rows, all from a few descriptors over and over
        constexpr int MANY = 512;
        std::vector<da::Row> r;
        for (int t = 0; t < MANY; ++t) r.push_back({5000 + t % 100, c.ring.p, c.raw_a.p, c.raw_g.p, c.packed_pages.p, c.key_pages.p});
        std::vector<int> p;
        const auto one = some_picks(5000, 1, 1, false);
        for (int t = 0; t < MANY; ++t) p.insert(p.end(), one.begin(), one.begin() + 512);
        Buf<da::Row> rows(r);
        Buf<int> many(p);
        Buf<float> qs(normals(size_t(MANY) * HEADS * 512, .3f)), o(size_t(MANY) * HEADS * 512);
        for (const int ratio : {0, 1})
            compare(st, other, ratio ? "a read's 512 rows, with picks" : "a read's 512 rows, window alone", MANY, [&](bool fresh) {
                set_tries(fresh ? unsigned(TRY_TILE_BY_KEY) : 0u), da::attention_many(qs.p, sinks.p, rows.p, SLOTS, ratio, ratio ? many.p : nullptr, o.p, HEADS, MANY, st), set_tries(0);
            });
    }
    std::puts("FNX_DS41_GRID_CARRY");
    Buf<float> qr(normals(size_t(ROWS) * 1280)), kv(normals(size_t(ROWS) * 512)), ca(normals(size_t(ROWS) * 512)), key(normals(size_t(ROWS) * 128)), ones(std::vector<float>(1280, 1.f));
    Buf<int8_t> qq(size_t(ROWS) * 1280), lq(size_t(ROWS) * 512), aq(size_t(ROWS) * HEADS * 512);
    Buf<float> qd(size_t(ROWS) * 40), ld(size_t(ROWS) * 16), ad(size_t(ROWS) * HEADS * 16), iq(normals(size_t(ROWS) * 4096)), iw(normals(size_t(ROWS) * 32)), scores(size_t(ROWS) * STRIDE);
    Buf<int4> room(size_t(ROWS) * da::INDEX_QUERY_BYTES / 16);
    const auto carry = [&](const char* name, int T, auto run) { return compare(st, other, name, T, [&](bool fresh) { set_tries(fresh ? unsigned(TRY_GRID_CARRY) : 0u), run(), set_tries(0); }); };
    const auto norms = [&](int T, int ratio) {
        da::Norms m;
        m.qr = qr.p, m.qr_norm = ones.p, m.qr_q = qq.p, m.qr_d = qd.p, m.kv = kv.p, m.kv_norm = ones.p, m.rows = c.rows.p;
        if (ratio) m.ratio = ratio, m.ca = ca.p, m.latent_norm = ones.p, m.latent_q = lq.p, m.latent_d = ld.p;
        da::norms(m, SLOTS, T, false, 1e-5f, st);
    };
    for (const int T : {1, 2, 4, 8, 12}) {
        c.at(5000, T), picks.put(some_picks(5000, T, 1, false));
        tiles<true, true, false>(q, c, 1, picks, part, T, st);
        Pair all, once_all, once_carry, two;   // (four source layers with an index key each)
        all.add(carry("norms and the window's store", T, [&] { norms(T, 0); }), 36);
        all.add(carry("  ... of a source layer", T, [&] { norms(T, 1); }), 4);
        all.add(carry("an index key's row", T, [&] { da::key_rows(key.p, ones.p, c.rows.p, 1, T, 1e-5f, st); }), 4);
        for (const int splits : {2, 10})
            all.add(compare(st, other, splits == 2 ? "attention's output, window alone" : "attention's output", T, [&](bool fresh) {
                if (fresh) da::k_attn_out<true, true><<<dim3(T, HEADS), 512, 0, st>>>(part.p, sinks.p, c.rows.p, HEADS, splits, true, aq.p, ad.p);
                else da::k_attn_out<true><<<dim3(T, HEADS), 512, 0, st>>>(part.p, sinks.p, c.rows.p, HEADS, splits, true, aq.p, ad.p);
            }), splits == 2 ? 2 : 38);
        // a card's quarter of the keys that 144,000 rows leave: 18,000 where two rows make a key, 36,000 where each does, and 4,096 of the candidates' 16,384
        const Pair rest = all;   // (all but the scores)
        for (const int n : {4096, 18000, 36000}) {
            const int times = n == 4096 ? 4 : n == 18000 ? 3 : 1;   // (the lists of 24, 28, 32 and 36; the keys of 2, 8 and 14; layer 20's)
            c.at(n - T, T);
            all.add(carry(("scores of " + std::to_string(n) + " keys").c_str(), T, [&] { da::index_scores_raw(iq.p, iw.p, c.rows.p, 1, nullptr, nullptr, scores.p, (n + 255) / 256 * 256, T, st); }), times);
            const auto once = [&](const char* name, unsigned was, unsigned now) {
                return compare(st, other, name, T, [&](bool fresh) {
                    const int stride = (n + 255) / 256 * 256;
                    set_tries(fresh ? now : was);
                    if (fresh) da::index_query(iq.p, c.rows.p, room.p, T, st), da::index_scores_raw(reinterpret_cast<const float*>(room.p), iw.p, c.rows.p, 1, nullptr, nullptr, scores.p, stride, T, st, true);
                    else da::index_scores_raw(iq.p, iw.p, c.rows.p, 1, nullptr, nullptr, scores.p, stride, T, st);
                    set_tries(0);
                });
            };
            two.add(once("  both against today", 0, TRY_GRID_CARRY), times);
            once_all.add(once("  QUERY_ONCE against today", 0, 0), times), once_carry.add(once("  QUERY_ONCE behind GRID_CARRY", TRY_GRID_CARRY, TRY_GRID_CARRY), times);
        }
        two.add(rest, 1), a_check("BOTH", T, two);
        a_check("GRID_CARRY", T, all), a_check("QUERY_ONCE", T, once_all), a_check("  after CARRY", T, once_carry);
    }
}
}  // namespace
int main(int argc, char** argv) {
    try {
        const std::string what = argc > 1 ? argv[1] : "check";
        if (argc > 2 || (what != "check" && what != "time")) throw std::runtime_error("usage: ds41_tries_attn_test [check|time]");
        da::init(), da::set_fast(true), da::set_mma(true), da::set_pick(true);
        ck(cudaFuncSetAttribute((da::k_attn_tiles<true, true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, int(da::BA_SMEM)));
        ck(cudaFuncSetAttribute((da::k_attn_tiles<true, true, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, int(da::BA_SMEM)));   // (a window's tiles by key: no engine has them)
        cudaStream_t st;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        Parts part;
        if (what == "check") {
            part("every exponent", [&] { every(st); });
            part("tiles by key", [&] { tile_bytes(st); });
            part("grids by a carry", [&] { grid_bytes(st); });
            part("grids by a carry: rows and outputs", [&] { row_bytes(st); });
            part("grids by a carry: scores", [&] { score_bytes(st, false); });
            part("queries made once: scores", [&] { score_bytes(st, true); });
        } else part("times", [&] { times(st); });
        ck(cudaStreamDestroy(st));
        std::printf("ds41_tries_attn_test %s: %s\n", what.c_str(), part.failed ? "FAILED" : "PASS");
        return part.failed;
    } catch (const std::exception& e) {
        std::printf("ds41_tries_attn_test: FAILED: %s\n", e.what());
        return 2;
    }
}
