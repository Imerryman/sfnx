#include "ds41_attn_test_util.hpp"
#include <cstring>
// Compare every element, including empty splits and their -infinity maxima.
static void same_bits(const Buf<float>& a, const Buf<float>& b, const char* what) {
    const auto x = a.get(), y = b.get();
    require(x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size()*sizeof(float)), what);
}
// The splits themselves, up to the SPLIT a head that k_attn writes. The fast kernels lay their part out by PARTS and
// leave the window-only splits' room alone: there the merged output is what is held.
static void same_splits(const Buf<float>& a, const Buf<float>& b, int T, int heads, const char* what) {
    if (da::fast()) return;
    const auto x = a.get(), y = b.get();
    const size_t n = size_t(T) * heads * da::SPLIT * (da::HD + 2);
    require(n <= x.size() && x.size() == y.size() && !std::memcmp(x.data(), y.data(), n * sizeof(float)), what);
}

void grids() {
    auto x = randoms(4096, 12);
    std::fill(x.begin() + 32, x.begin() + 64, 0.f);
    for (int i = 64; i < 96; ++i)
        x[i] = std::ldexp(float(i - 80), -126);
    const float ties[] = {0, .25, .75, 1.25, 1.75, 2.5, 3.5, 5, 6};
    for (int i = 0; i < 9; ++i)
        x[i] = ties[i];
    for (auto kind : {da::Grid::WindowFP8, da::Grid::CompressedFP4, da::Grid::IndexFP4}) {
        auto want = x;
        dr::round_activation(want.data(), int(want.size()), static_cast<dr::Round>(kind));
        Buf<float> dx(x);
        da::round(dx.p, 4096, 1, kind, 0);
        close(dx.get(), want, 0, 0, "activation grid exact");
    }
}
// Each grid's scale is a power of two set by amax/448 or amax/6, so an amax of exactly
// den*2^k sits on the step: ceil(log2) must keep 2^k there and take 2^(k+1) above it. That step
// is not one float wide: a F32 log2 rounds back to exactly k for p up to 33 floats above 2^k
// (empty for |k| <= 4), while kernel.py:22-27's exponent-field rule steps at the first float, so
// the sweep crosses den*2^k from both sides at 1 and 34 ulps and again mid-octave. The grids' own
// floors (1e-4, 6*2^-9, 6*2^-126) fall inside it.
static float uplus(float x, int n) {
    while (n-- > 0)
        x = std::nextafter(x, INFINITY);
    return x;
}
void grids_boundaries() {
    struct Kind {
        da::Grid g;
        dr::Round r;
        float den;
        int block, low, high;
    };
    for (Kind k : {Kind{da::Grid::WindowFP8, dr::Round::WindowFP8, 448.f, 32, -23, 4},
                   Kind{da::Grid::CompressedFP4, dr::Round::CompressedFP4, 6.f, 16, -11, 4},
                   Kind{da::Grid::IndexFP4, dr::Round::IndexFP4, 6.f, 32, -127, 4}}) {
        std::vector<float> x;
        for (int e = k.low; e <= k.high; ++e) {
            float top = std::ldexp(k.den, e);
            for (float amax : {std::nextafter(top, 0.f), top, uplus(top, 1), uplus(top, 34), 1.5f * top})
                for (int sgn : {-1, 1}) // amax comes from |x|, and the sign must not matter
                    for (int i = 0; i < k.block; ++i)
                        x.push_back(i ? sgn * amax * float(i) / float(2 * k.block) : sgn * amax);
        }
        auto want = x;
        dr::round_activation(want.data(), int(want.size()), k.r);
        Buf<float> dx(x);
        da::round(dx.p, int(x.size()), 1, k.g, 0);
        close(dx.get(), want, 0, 0, "grid scale on and beside powers of two");
    }
}
void projections() {
    constexpr int T = 3, in = 37, rank = 1280, heads = 8;
    auto x = randoms(T * in, .1), a = randoms(rank * in, .1), b = randoms(heads * 512 * rank, .1);
    std::vector<float> norm(rank, 1);
    std::vector<da::Row> rows(T);
    for (int t = 0; t < T; ++t)
        rows[t].pos = 127 + t;
    Buf<float> xx(x), aa(a), bb(b), nn(norm), qr(T * rank), q(T * heads * 512);
    Buf<da::Row> rr(rows);
    cudaStream_t st;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreate(&st));
    check(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    da::q_lora(xx.p, aa.p, nn.p, bb.p, qr.p, q.p, rr.p, in, rank, 1, T, true, st);
    check(cudaStreamEndCapture(st, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, st));
    check(cudaStreamSynchronize(st));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(st));
    std::vector<float> want;
    for (int t = 0; t < T; ++t) {
        dr::Vec input(x.begin() + t * in, x.begin() + (t + 1) * in);
        auto y = dr::q_lora(input, a.data(), norm.data(), b.data(), rank, heads);
        for (int h = 0; h < heads; ++h)
            dr::rope(y.data() + h * 512 + 448, rows[t].pos, true);
        want.insert(want.end(), y.begin(), y.end());
    }
    close(q.get(), want, 2e-5, 2e-5, "q LoRA and YaRN");
    auto source = randoms(T * heads * 512);
    q.put(source);
    da::output_input(q.p, rr.p, 1, T, true, 0);
    want = source;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h)
            dr::rope(want.data() + (t * heads + h) * 512 + 448, rows[t].pos, true, true);
        dr::round_activation(want.data() + t * heads * 512, heads * 512, dr::Round::WindowFP8);
    }
    close(q.get(), want, 0, 0, "inverse rope grouped FP8 input");
    // Plain and long YaRN angles, using F32 positions/frequencies as the model does.
    for (bool yarn : {false, true}) {
        rows[0].pos = 0;
        rows[1].pos = 65536;
        rows[2].pos = 1048575;
        rr.put(rows);
        q.put(source);
        da::rope(q.p, rr.p, 512, heads, T, yarn, false, 0);
        want = source;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < heads; ++h)
                dr::rope(want.data() + (t * heads + h) * 512 + 448, rows[t].pos, yarn);
        close(q.get(), want, 3e-7, 1e-6, "long rope F32 frequency tolerance");
    }
}
void caches_and_attention(int ratio) {
    constexpr int L = 6, P = 514, SLOTS = 1024, NP = 3, N = L * P;
    Buf<da::Window> ring(L * SLOTS);
    Buf<float> raw_a(L * SLOTS * 512), raw_g(L * SLOTS * 512);
    Buf<da::Compressed> c(L * NP * 256);
    Buf<da::IndexKey> key(L * NP * 256);
    std::vector<da::Compressed*> cp(L * NP);
    std::vector<da::IndexKey*> kp(L * NP);
    for (int j = 0; j < L * NP; ++j) {
        cp[j] = c.p + j * 256;
        kp[j] = key.p + j * 256;
    }
    Buf<da::Compressed*> dc(cp);
    Buf<da::IndexKey*> dk(kp);
    std::vector<da::Row> rows(N);
    for (int l = 0; l < L; ++l)
        for (int p = 0; p < P; ++p)
            rows[l * P + p] = {p,
                               ring.p + l * SLOTS,
                               raw_a.p + l * SLOTS * 512,
                               raw_g.p + l * SLOTS * 512,
                               dc.p + l * NP,
                               dk.p + l * NP};
    Buf<da::Row> rr(rows);
    auto a = randoms(N * 512), g = randoms(N * 512, 3), win = randoms(N * 512), keys = randoms(N * 128);
    std::vector<float> norm(512, 1), latent(N * 512);
    for (int l = 0; l < L; ++l) {
        dr::Compressor compressor(ratio);
        for (int p = 0; p < P; ++p) {
            auto v = compressor.append(p, a.data() + (l * P + p) * 512, g.data() + (l * P + p) * 512, norm.data());
            if (!v.empty())
                std::copy(v.begin(), v.end(), latent.begin() + (l * P + p) * 512);
        }
    }
    Buf<float> aa(a), gg(g), nn(norm), lat(N * 512), ww(win), kk(keys);
    cudaStream_t st;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreate(&st));
    check(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    da::compress(aa.p, gg.p, nn.p, lat.p, rr.p, SLOTS, ratio, N, st);
    da::compressed_store(lat.p, rr.p, ratio, N, st);
    da::key_store(kk.p, rr.p, ratio, N, st);
    da::window_store(ww.p, rr.p, SLOTS, N, true, st);
    check(cudaStreamEndCapture(st, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, st));
    check(cudaStreamSynchronize(st));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(st));
    close(lat.get(), latent, 2e-6, 2e-6, "compressor F32 oracle");
    // Keep the quantizer comparison independent of reduction-order noise.
    lat.put(latent);
    ww.put(win);
    da::compressed_store(lat.p, rr.p, ratio, N, 0);
    da::key_store(kk.p, rr.p, ratio, N, 0);
    da::window_store(ww.p, rr.p, SLOTS, N, true, 0);
    auto gotc = c.get();
    auto gotk = key.get();
    auto gotw = ring.get();
    std::vector<float> wc, ec, wk, ek, wv, ev;
    for (int l = 0; l < L; ++l)
        for (int p = 0; p < P; ++p) {
            int t = l * P + p;
            std::vector<float> v(win.begin() + t * 512, win.begin() + (t + 1) * 512);
            dr::rope(v.data() + 448, p, true);
            dr::round_activation(v.data(), 512, dr::Round::WindowFP8);
            for (int d = 0; d < 512; ++d) {
                wv.push_back(unpack(gotw[l * SLOTS + p], d));
                ev.push_back(v[d]);
            }
            if ((p + 1) % ratio)
                continue;
            int j = p / ratio;
            v.assign(latent.begin() + t * 512, latent.begin() + (t + 1) * 512);
            dr::rope(v.data() + 448, j * ratio, true);
            dr::round_activation(v.data(), 512, dr::Round::CompressedFP4);
            for (int d = 0; d < 512; ++d) {
                wc.push_back(unpack(gotc[(l * NP + j / 256) * 256 + j % 256], d));
                ec.push_back(v[d]);
            }
            v.assign(keys.begin() + t * 128, keys.begin() + (t + 1) * 128);
            dr::rope(v.data() + 64, j * ratio, true);
            dr::round_activation(v.data(), 128, dr::Round::IndexFP4);
            for (int d = 0; d < 128; ++d) {
                wk.push_back(unpack(gotk[(l * NP + j / 256) * 256 + j % 256], d));
                ek.push_back(v[d]);
            }
        }
    close(wv, ev, 0, 0, "packed window grid");
    close(wc, ec, 0, 0, "packed compressed grid");
    close(wk, ek, 0, 0, "packed index grid");
    // Scoring uses global candidate ids and masks per-query future rows.
    constexpr int IT = 3, STRIDE = 601;  // three inactive warps at the end of each row
    std::vector<da::Row> ir = {rows[127], rows[P + 129], rows[513]};
    Buf<da::Row> irr(ir);
    auto iq = randoms(IT * 32 * 128), iw = randoms(IT * 32, .1);
    dr::round_activation(iq.data(), int(iq.size()), dr::Round::IndexFP4);
    Buf<float> diq(iq), diw(iw), scores(IT * STRIDE);
    Buf<int> picks(IT * 512);
    std::vector<int> counts(IT, STRIDE);
    Buf<int> dn(counts);
    auto warp_check = [&](const int* ids, const int* limits, const std::vector<float>& reference) {
        Buf<float> alt(std::vector<float>(IT * STRIDE + 1, 123456.f));
        da::index_scores(diq.p, diw.p, irr.p, ratio, ids, limits, alt.p, STRIDE, IT, 0, true);
        auto got = alt.get();
        require(got.back() == 123456.f && !std::memcmp(got.data(), reference.data(), reference.size() * sizeof(float)),
                "warp scores and masks match CTA bitwise");
        Buf<float> grid(std::vector<float>(IT * STRIDE + 1, 123456.f));
        da::index_scores(diq.p, diw.p, irr.p, ratio, ids, limits, grid.p, STRIDE, IT, 0, false, true);
        const auto bounded = grid.get();
        require(bounded.back() == 123456.f && !std::memcmp(bounded.data(), reference.data(), reference.size() * sizeof(float)),
                "bounded grid scores and masks match CTA bitwise");
    };
    for (bool mapped : {false, true}) {
        std::vector<int> ids(IT * STRIDE);
        for (int t = 0; t < IT; ++t)
            for (int j = 0; j < STRIDE; ++j)
                ids[t * STRIDE + j] = STRIDE - 1 - j;
        Buf<int> did(ids);
        da::index_scores(diq.p, diw.p, irr.p, ratio, mapped ? did.p : nullptr, nullptr, scores.p, STRIDE, IT, 0);
        auto gs = scores.get();
        warp_check(mapped ? did.p : nullptr, nullptr, gs);
        for (int t = 0; t < IT; ++t) {
            int l = t == 1 ? 1 : 0, n = (ir[t].pos + 1) / ratio;
            std::vector<float> dense(n * 128);
            for (int j = 0; j < n; ++j)
                for (int d = 0; d < 128; ++d)
                    dense[j * 128 + d] = unpack(gotk[(l * NP + j / 256) * 256 + j % 256], d);
            auto expected = dr::indexer_score(iq.data() + t * 32 * 128, iw.data() + t * 32, dense.data(), n);
            std::vector<float> finite_g, finite_e;
            for (int j = 0; j < STRIDE; ++j) {
                int id = mapped ? ids[t * STRIDE + j] : j;
                if (id < n) {
                    finite_g.push_back(gs[t * STRIDE + j]);
                    finite_e.push_back(expected[id]);
                } else
                    require(gs[t * STRIDE + j] == -INFINITY, "score causal masking");
            }
            close(finite_g, finite_e, 1e-4, 2e-5, "index scores");
        }
        da::top(scores.p, mapped ? did.p : nullptr, dn.p, STRIDE, 512, picks.p, IT, 0);
        auto pp = picks.get();
        for (int t = 0; t < IT; ++t) {
            int n = (ir[t].pos + 1) / ratio;
            dr::Vec global(n);
            for (int j = 0; j < STRIDE; ++j) {
                int id = mapped ? ids[t * STRIDE + j] : j;
                if (id < n)
                    global[id] = gs[t * STRIDE + j];
            }
            auto expect = dr::indexer_topk(global);
            expect.resize(512, -1);
            require(std::equal(expect.begin(), expect.end(), pp.begin() + t * 512), "score to selection");
        }
    }
    // A non-null counts[] is how a tiled caller bounds its own candidate list: columns at
    // or past counts[t] score -inf, the rest match an unbounded call bit for bit.
    da::index_scores(diq.p, diw.p, irr.p, ratio, nullptr, nullptr, scores.p, STRIDE, IT, 0);
    auto full = scores.get();
    std::vector<int> lim = {0, 25, STRIDE - 3}; // one empty lane, one cut short, one past visibility
    Buf<int> dlim(lim);
    da::index_scores(diq.p, diw.p, irr.p, ratio, nullptr, dlim.p, scores.p, STRIDE, IT, 0);
    auto cut = scores.get();
    warp_check(nullptr, dlim.p, cut);
    std::vector<int> sparse(IT * STRIDE);
    for (int i = 0; i < IT * STRIDE; ++i) sparse[i] = i % 5 == 0 ? -1 : i % 257;
    Buf<int> dsparse(sparse);
    da::index_scores(diq.p, diw.p, irr.p, ratio, dsparse.p, dlim.p, scores.p, STRIDE, IT, 0);
    warp_check(dsparse.p, dlim.p, scores.get());
    int bounded = 0;
    for (int t = 0; t < IT; ++t)
        for (int j = 0; j < STRIDE; ++j) {
            float got = cut[size_t(t) * STRIDE + j], all = full[size_t(t) * STRIDE + j];
            require(j < lim[t] ? got == all : got == -INFINITY, "index scores bounded by counts");
            bounded += j >= lim[t] && all > -INFINITY;
        }
    require(bounded > 0, "counts bound must cut scored columns");
    std::cout << "index scores bounded by counts (" << bounded << " columns dropped) PASS\n";
    // Decode, a mixed six-row window, and a prompt tile share the same descriptor API.
    for (int T : {1, 3, 6, 129}) {
        int groups = T == 1 ? 4 : (T == 6 ? 2 : 1), heads = groups * 8;
        std::vector<da::Row> query(T);
        std::vector<int> lane(T), pos(T);
        const int boundary[] = {127, 128, 129, 255, 256, 513};
        for (int t = 0; t < T; ++t) {
            lane[t] = t % L;
            pos[t] = T == 129 ? 385 + t : (T == 3 ? t : boundary[t % 6]);
            query[t] = rows[lane[t] * P + pos[t]];
        }
        Buf<da::Row> rq(query);
        auto q = randoms(T * heads * 512, .2);
        std::vector<float> sink(heads);
        for (int h = 0; h < heads; ++h)
            sink[h] = h == 0 ? 100.f : float(h - 4);
        std::vector<int> select(T * 512, -1);
        for (int t = 0; t < T; ++t) {
            int n = (pos[t] + 1) / ratio;
            for (int j = 0; j < std::min(n, 512); ++j)
                select[t * 512 + j] = j;
            if (n > 512)
                select[t * 512 + 511] = n - 1;
        }
        Buf<float> dq(q), ds(sink), part(da::part_floats(T, groups)), out(T * heads * 512);
        Buf<int> se(select);
        Buf<float> fast_part(part.n), fast_out(out.n);
        // Capture both paths. Use disjoint buffers initialized differently.
        check(cudaMemset(fast_part.p, 0xa5, fast_part.n * sizeof(float)));
        check(cudaMemset(fast_out.p, 0xa5, fast_out.n * sizeof(float)));
        cudaStream_t stream;
        check(cudaStreamCreate(&stream));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        da::attention(dq.p, ds.p, rq.p, SLOTS, ratio, se.p, part.p, out.p, groups, T, stream);
        da::attention(dq.p, ds.p, rq.p, SLOTS, ratio, se.p, fast_part.p, fast_out.p, groups, T, stream, true);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        same_splits(part, fast_part, T, heads, "attention tree split graph");
        same_bits(out, fast_out, "attention tree merge graph");
        auto got = out.get();
        std::vector<float> expect;
        bool dense_all = true;
        for (int t = 0; t < T; ++t) {
            int l = lane[t], p = pos[t];
            std::vector<dr::Vec> storage;
            for (int j = std::max(0, p - 127); j <= p; ++j) {
                storage.emplace_back(512);
                for (int d = 0; d < 512; ++d)
                    storage.back()[d] = unpack(gotw[l * SLOTS + j], d);
            }
            int n = (p + 1) / ratio;
            dense_all &= n <= 512;
            for (int j = 0; j < 512; ++j) {
                int id = select[t * 512 + j];
                if (id < 0)
                    continue;
                storage.emplace_back(512);
                for (int d = 0; d < 512; ++d)
                    storage.back()[d] = unpack(gotc[(l * NP + id / 256) * 256 + id % 256], d);
            }
            std::vector<const float*> ptr;
            for (auto& v : storage)
                ptr.push_back(v.data());
            for (int h = 0; h < heads; ++h) {
                auto o = dr::sparse_attn(q.data() + (t * heads + h) * 512, ptr, sink[h]);
                expect.insert(expect.end(), o.begin(), o.end());
            }
        }
        close(got, expect, 3e-6, 2e-5, T == 129 ? "prompt sparse attention" : "decode/batched sparse attention");
        if (dense_all) {
            std::vector<float> dense_expect;
            for (int t = 0; t < T; ++t) {
                int l = lane[t], p = pos[t], n = (p + 1) / ratio;
                std::vector<dr::Vec> all;
                for (int j = std::max(0, p - 127); j <= p; ++j) {
                    all.emplace_back(512);
                    for (int d = 0; d < 512; ++d)
                        all.back()[d] = unpack(gotw[l * SLOTS + j], d);
                }
                for (int j = 0; j < n; ++j) {
                    all.emplace_back(512);
                    for (int d = 0; d < 512; ++d)
                        all.back()[d] = unpack(gotc[(l * NP + j / 256) * 256 + j % 256], d);
                }
                std::vector<const float*> ptr;
                for (auto& v : all)
                    ptr.push_back(v.data());
                for (int h = 0; h < heads; ++h) {
                    auto o = dr::sparse_attn(q.data() + (t * heads + h) * 512, ptr, sink[h]);
                    dense_expect.insert(dense_expect.end(), o.begin(), o.end());
                }
            }
            close(got, dense_expect, 3e-6, 2e-5, "independent dense oracle");
        }
        // Reuse the captured graph with changed query values.
        dq.put(randoms(q.size(), .67f));
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        same_splits(part, fast_part, T, heads, "attention tree split replay");
        same_bits(out, fast_out, "attention tree merge replay");
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        check(cudaStreamDestroy(stream));
    }
}
// A selection shipped between layers can name a compressed row the query may not see: a
// shorter lane's visibility, or a half-group that has not completed. Every record under
// 300 here holds a real row, so an id at or past (pos+1)/ratio must change nothing; with
// the guard read as > the kernel would attend a later row and the answer would move.
void stale_selection(int ratio) {
    constexpr int P = 300, SLOTS = 512, NP = 2, TQ = 3, heads = 8;
    Buf<da::Window> ring(SLOTS);
    Buf<float> raw_a(SLOTS * 512), raw_g(SLOTS * 512);
    Buf<da::Compressed> c(NP * 256);
    Buf<da::IndexKey> key(NP * 256);
    std::vector<da::Compressed*> cp(NP);
    std::vector<da::IndexKey*> kp(NP);
    for (int j = 0; j < NP; ++j) {
        cp[j] = c.p + j * 256;
        kp[j] = key.p + j * 256;
    }
    Buf<da::Compressed*> dc(cp);
    Buf<da::IndexKey*> dk(kp);
    std::vector<da::Row> rows(P);
    for (int p = 0; p < P; ++p)
        rows[p] = {p, ring.p, raw_a.p, raw_g.p, dc.p, dk.p};
    Buf<da::Row> rr(rows);
    auto a = randoms(P * 512), g = randoms(P * 512, 3), win = randoms(P * 512);
    std::vector<float> norm(512, 1), latent(P * 512);
    dr::Compressor cpu(ratio);
    for (int p = 0; p < P; ++p) {
        auto v = cpu.append(p, a.data() + p * 512, g.data() + p * 512, norm.data());
        if (!v.empty())
            std::copy(v.begin(), v.end(), latent.begin() + p * 512);
    }
    Buf<float> aa(a), gg(g), nn(norm), lat(latent), ww(win);
    // P < SLOTS: one launch writes each ring slot and each record once, so every row of
    // the lane exists while a query at an earlier position sees only part of it.
    da::compress(aa.p, gg.p, nn.p, lat.p, rr.p, SLOTS, ratio, P, 0);
    da::compressed_store(lat.p, rr.p, ratio, P, 0);
    da::window_store(ww.p, rr.p, SLOTS, P, true, 0);
    const int qp[TQ] = {127, 200, 299};
    std::vector<da::Row> query(TQ);
    std::vector<int> select(TQ * 512, -1);
    for (int t = 0; t < TQ; ++t) {
        int n = (qp[t] + 1) / ratio, w = 0;
        query[t] = rows[qp[t]];
        for (int j = 0; j < std::min(n, 40); ++j)
            select[t * 512 + w++] = j;
        select[t * 512 + w++] = n - 1; // the newest visible record stays in
        select[t * 512 + w++] = n;      // the first invisible one: >= must skip it
        select[t * 512 + w++] = n + 7;  // a real later row this query may not read
        select[t * 512 + w] = 500;      // an untouched page slot inside the pages
    }
    Buf<da::Row> rq(query);
    Buf<int> se(select);
    auto q = randoms(TQ * heads * 512, .2);
    std::vector<float> sink(heads);
    for (int h = 0; h < heads; ++h)
        sink[h] = h == 0 ? 2.f : float(h - 4); // near the row scores, so rows still carry weight
    Buf<float> dq(q), ds(sink), part(da::part_floats(TQ, 1)), out(TQ * heads * 512);
    da::attention(dq.p, ds.p, rq.p, SLOTS, ratio, se.p, part.p, out.p, 1, TQ, 0);
    Buf<float> fast_part(part.n), fast_out(out.n);
    da::attention(dq.p, ds.p, rq.p, SLOTS, ratio, se.p, fast_part.p, fast_out.p, 1, TQ, 0, true);
    same_splits(part, fast_part, TQ, heads, "stale selection split tree");
    same_bits(out, fast_out, "stale selection merged tree");
    auto got = out.get();
    auto hist = ring.get();
    auto gc = c.get();
    auto oracle = [&](bool mask) {
        std::vector<float> want;
        for (int t = 0; t < TQ; ++t) {
            int p = qp[t], n = (p + 1) / ratio;
            std::vector<dr::Vec> storage;
            for (int j = std::max(0, p - 127); j <= p; ++j) {
                storage.emplace_back(512);
                for (int d = 0; d < 512; ++d)
                    storage.back()[d] = unpack(hist[j], d);
            }
            for (int j = 0; j < 512; ++j) {
                int id = select[t * 512 + j];
                if (id < 0 || (mask && id >= n))
                    continue;
                storage.emplace_back(512);
                for (int d = 0; d < 512; ++d)
                    storage.back()[d] = unpack(gc[id], d);
            }
            std::vector<const float*> ptr;
            for (auto& v : storage)
                ptr.push_back(v.data());
            for (int h = 0; h < heads; ++h) {
                auto o = dr::sparse_attn(q.data() + (t * heads + h) * 512, ptr, sink[h]);
                want.insert(want.end(), o.begin(), o.end());
            }
        }
        return want;
    };
    close(got, oracle(true), 3e-6, 2e-5, "selected rows past visibility ignored");
    // Teeth: reading those same ids unmasked has to move the answer, or the check is empty.
    auto loose = oracle(false);
    float mx = 0;
    for (size_t i = 0; i < got.size(); ++i)
        mx = std::max(mx, std::abs(got[i] - loose[i]));
    require(mx > 1e-5f, "stale rows must change the answer once read");
    std::cout << "reading stale selections would move output by " << mx << " (ratio " << ratio << ")\n";
}
void wrap_and_replay() {
    constexpr int P = 260, S = 256;
    auto a = randoms(P * 512), g = randoms(P * 512, 2), w = randoms(P * 512);
    Buf<da::Window> ring(S);
    Buf<float> ra(S * 512), rg(S * 512), aa(a), gg(g), ww(w), latent(P * 512);
    std::vector<float> norm(512, 1);
    Buf<float> nn(norm);
    std::vector<da::Row> rows(P);
    for (int p = 0; p < P; ++p)
        rows[p] = {p, ring.p, ra.p, rg.p, nullptr, nullptr};
    Buf<da::Row> rr(rows);
    std::vector<float> expected(P * 512);
    dr::Compressor cpu(2);
    for (int p = 0; p < P; ++p) {
        auto c = cpu.append(p, a.data() + p * 512, g.data() + p * 512, norm.data());
        if (!c.empty())
            std::copy(c.begin(), c.end(), expected.begin() + p * 512);
    }
    // End the first chunk on the incomplete half-group at 128.
    for (auto span : {std::pair<int, int>{0, 129}, {129, 127}, {256, 4}}) {
        int p = span.first, n = span.second;
        da::compress(aa.p + p * 512, gg.p + p * 512, nn.p, latent.p + p * 512, rr.p + p, S, 2, n, 0);
        da::window_store(ww.p + p * 512, rr.p + p, S, n, true, 0);
    }
    close(latent.get(), expected, 2e-6, 2e-6, "split chunks and physical raw ring wrap");
    auto hist = ring.get();
    auto q = randoms(4096, .2);
    std::vector<float> sinks(8, 0);
    Buf<float> dq(q), ds(sinks), part(da::part_floats(1, 1)), out(4096);
    da::attention(dq.p, ds.p, rr.p + 259, S, 0, nullptr, part.p, out.p, 1, 1, 0);
    Buf<float> fast_part(part.n), fast_out(out.n);
    da::attention(dq.p, ds.p, rr.p + 259, S, 0, nullptr, fast_part.p, fast_out.p, 1, 1, 0, true);
    same_splits(part, fast_part, 1, 8, "window only split tree");
    same_bits(out, fast_out, "window only merged tree");
    std::vector<dr::Vec> all;
    for (int p = 132; p <= 259; ++p) {
        all.emplace_back(w.begin() + p * 512, w.begin() + (p + 1) * 512);
        dr::rope(all.back().data() + 448, p, true);
        dr::round_activation(all.back().data(), 512, dr::Round::WindowFP8);
        for (int d = 0; d < 512; ++d)
            require(unpack(hist[p % S], d) == all.back()[d], "physical window ring wrap");
    }
    std::vector<const float*> ptr;
    for (auto& v : all)
        ptr.push_back(v.data());
    std::vector<float> want;
    for (int h = 0; h < 8; ++h) {
        auto v = dr::sparse_attn(q.data() + h * 512, ptr, 0);
        want.insert(want.end(), v.begin(), v.end());
    }
    close(out.get(), want, 3e-6, 2e-5, "wrapped window-only attention");
    // Reject the old 258/259 pair, rewrite 258, then complete its half-group.
    auto replacement = randoms(1024, 3);
    Buf<float> repl(replacement);
    da::compress(repl.p, gg.p + 258 * 512, nn.p, latent.p, rr.p + 258, S, 2, 1, 0);
    da::compress(repl.p + 512, gg.p + 259 * 512, nn.p, latent.p + 512, rr.p + 259, S, 2, 1, 0);
    dr::Compressor replay(2);
    replay.next = 258;
    replay.append(258, replacement.data(), g.data() + 258 * 512, norm.data());
    auto last = replay.append(259, replacement.data() + 512, g.data() + 259 * 512, norm.data());
    auto got = latent.get();
    close(std::vector<float>(got.begin() + 512, got.begin() + 1024), last, 2e-6, 2e-6, "rejected half-group replay");
}
// DSpark's window: rows ahead of each query's position in the ring, seen by all; and a row's bits alone and in a window
int tile_checks = 0, tile_failures = 0;
void rows_ahead(bool tiles) {
    constexpr int P = 400, S = 256, A = 5, G = 8, H = G * 8;
    auto w = randoms(P * 512);
    Buf<da::Window> ring(S);
    std::vector<da::Row> rows(P);
    for (int p = 0; p < P; ++p) rows[p] = {p, ring.p, nullptr, nullptr, nullptr, nullptr};
    Buf<da::Row> rr(rows);
    for (int last : {4, 90, 254, 399}) {
        Buf<float> ww(w);
        for (int p = 0; p <= last; p += 100) da::window_store(ww.p + p * 512, rr.p + p, S, std::min(100, last + 1 - p), false, 0);
        const auto hist = ring.get();
        const int pos = last - A;
        std::vector<da::Row> query(A, rows[std::max(pos, 0)]);
        if (pos < 0) for (auto& r : query) r.pos = -1;   // an empty lane: the block's rows alone
        Buf<da::Row> rq(query);
        auto q = randoms(A * H * 512, .2);
        std::vector<float> sinks(H);
        for (int h = 0; h < H; ++h) sinks[h] = float(h % 9 - 4);
        Buf<float> dq(q), ds(sinks), part(da::part_floats(A, G)), out(A * H * 512), one(H * 512);
        da::attention_window(dq.p, ds.p, rq.p, S, A, part.p, out.p, G, A, 0);
        const auto got = out.get();
        std::vector<dr::Vec> all;
        for (int p = std::max(0, pos - 127); p <= std::max(pos, -1) + A && p <= last; ++p) {
            all.emplace_back(512);
            for (int d = 0; d < 512; ++d) all.back()[d] = unpack(hist[p % S], d);
        }
        std::vector<const float*> ptr;
        for (auto& v : all) ptr.push_back(v.data());
        std::vector<float> want;
        for (int t = 0; t < A; ++t)
            for (int h = 0; h < H; ++h) {
                auto v = dr::sparse_attn(q.data() + (size_t(t) * H + h) * 512, ptr, sinks[h]);
                want.insert(want.end(), v.begin(), v.end());
            }
        close(got, want, 3e-6, 2e-5, "window and the rows ahead of it");
        da::attention_window(dq.p + 3 * H * 512, ds.p, rq.p + 3, S, A, part.p, one.p, G, 1, 0);
        const auto alone = one.get();
        require(!std::memcmp(alone.data(), got.data() + 3 * H * 512, alone.size() * 4), "a row alone and in a window");
        if (!tiles) continue;   // the same on the tensor cores (FNX_DS41_DRAFT_TILES): half precision in the products, so held to the reference as the bulk reader's is
        da::attention_window(dq.p, ds.p, rq.p, S, A, part.p, out.p, G, A, 0, true);
        const auto half = out.get();
        double off = 0, all_of_it = 0;
        for (size_t i = 0; i < want.size(); ++i) off += (double(half[i]) - want[i]) * (double(half[i]) - want[i]), all_of_it += double(want[i]) * want[i];
        std::printf("the window and the rows ahead of it on the tensor cores: %.2g apart\n", std::sqrt(off / all_of_it));
        ++tile_checks, tile_failures += !(std::sqrt(off / all_of_it) < 3e-3);
    }
}
template <class F> double graph_us(F body) {
    cudaStream_t st;
    cudaGraph_t g;
    cudaGraphExec_t x;
    cudaEvent_t a, b;
    constexpr int REPS = 30;
    check(cudaStreamCreate(&st));
    check(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body(st);
    check(cudaStreamEndCapture(st, &g));
    check(cudaGraphInstantiate(&x, g, 0));
    check(cudaGraphLaunch(x, st));
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    check(cudaEventRecord(a, st));
    for (int i = 0; i < REPS; ++i) check(cudaGraphLaunch(x, st));
    check(cudaEventRecord(b, st));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a), cudaEventDestroy(b), cudaGraphExecDestroy(x), cudaGraphDestroy(g), cudaStreamDestroy(st);
    return 1000. * ms / REPS;
}
// Each launch at a window's shapes, on caches of random codes (printed, not checked)
void speed() {
    constexpr int CTX = 4096, NP = CTX / 256, STRIDE = 16384, ROWS = 32;
    std::mt19937 rng(5);
    std::vector<da::Window> w(256);
    std::vector<da::Compressed> c(CTX);
    std::vector<da::IndexKey> k(CTX);
    for (auto& x : w) { for (auto& v : x.code) v = rng() & 0xf7; for (auto& v : x.scale) v = -int(rng() % 6); }
    for (auto& x : c) { for (auto& v : x.code) v = rng(); for (auto& v : x.scale) v = 40 + rng() % 16; }
    for (auto& x : k) { for (auto& v : x.code) v = rng(); for (auto& v : x.scale) v = 124 + rng() % 4; }
    Buf<da::Window> ring(w);
    Buf<da::Compressed> cc(c);
    Buf<da::IndexKey> kk(k);
    std::vector<da::Compressed*> cp(NP);
    std::vector<da::IndexKey*> kp(NP);
    for (int j = 0; j < NP; ++j) cp[j] = cc.p + j * 256, kp[j] = kk.p + j * 256;
    Buf<da::Compressed*> dc(cp);
    Buf<da::IndexKey*> dk(kp);
    for (int pos : {150, 2100, 3900})
        for (int T : {1, 6, ROWS}) {
            std::vector<da::Row> rows(T);
            std::vector<int> sel(T * 512, -1), n(T);
            for (int t = 0; t < T; ++t) {
                rows[t] = {pos + t, ring.p, nullptr, nullptr, dc.p, dk.p};
                n[t] = pos + t + 1;
                const int m = std::min(512, pos + t + 1);
                for (int j = 0; j < m; ++j) sel[t * 512 + j] = int((long long) j * (pos + t + 1) / m);
            }
            Buf<da::Row> rr(rows);
            Buf<int> se(sel), nn(n), picks(T * 512);
            auto iq = randoms(size_t(T) * 4096), iw = randoms(size_t(T) * 32, .1);
            dr::round_activation(iq.data(), int(iq.size()), dr::Round::IndexFP4);
            Buf<float> diq(iq), diw(iw), scores(size_t(T) * STRIDE), store(randoms(size_t(T) * 512));
            std::string line = "  pos " + std::to_string(pos) + " T=" + std::to_string(T) + ":";
            char buf[200];
            for (int groups : {2, 4}) {
                Buf<float> q(randoms(size_t(T) * groups * 4096, .2)), s(std::vector<float>(groups * 8, 0.f)), part(da::part_floats(T, groups)), out(size_t(T) * groups * 4096);
                const double at = graph_us([&](cudaStream_t st) { da::attention(q.p, s.p, rr.p, 256, 1, se.p, part.p, out.p, groups, T, st); });
                const double oi = graph_us([&](cudaStream_t st) { da::output_input(out.p, rr.p, groups, T, true, st); });
                std::snprintf(buf, sizeof buf, " %d heads attention %.0f us, its output's grid %.0f;", groups * 8, at, oi);
                line += buf;
            }
            const double ws = graph_us([&](cudaStream_t st) { da::window_store(store.p, rr.p, 256, T, true, st); });
            const double sc = graph_us([&](cudaStream_t st) { da::index_scores(diq.p, diw.p, rr.p, 1, nullptr, nullptr, scores.p, STRIDE, T, st); });
            const double tp = graph_us([&](cudaStream_t st) { da::top(scores.p, nullptr, nn.p, STRIDE, 512, picks.p, T, st, true); });
            std::snprintf(buf, sizeof buf, " store %.0f; scores %.0f; top %.0f", ws, sc, tp);
            std::cout << line << buf << "\n";
        }
}
// What a window's index costs as the context grows: scores and picks of a source layer, 1 and 6 rows (printed, not checked)
void depth() {
    constexpr int CTX = 262144, PAGES = CTX / 256;
    std::mt19937 rng(6);
    std::vector<da::IndexKey> k(CTX);
    for (auto& x : k) { for (auto& v : x.code) v = rng(); for (auto& v : x.scale) v = 124 + rng() % 4; }
    Buf<da::IndexKey> kk(k);
    std::vector<da::IndexKey*> kp(PAGES);
    for (int j = 0; j < PAGES; ++j) kp[j] = kk.p + j * 256;
    Buf<da::IndexKey*> dk(kp);
    for (const int pos : {2100, 16000, 66000, 133000, 262000})
        for (const int T : {1, 6}) {
            std::vector<da::Row> rows(T);
            std::vector<int> n(T);
            for (int t = 0; t < T; ++t) rows[t] = {pos + t, nullptr, nullptr, nullptr, nullptr, dk.p}, n[t] = pos + t + 1;
            Buf<da::Row> rr(rows);
            Buf<int> nn(n), picks(T * 512);
            Buf<char> scratch(size_t(T) * da::PICK_SCRATCH);
            auto iq = randoms(size_t(T) * 4096), iw = randoms(size_t(T) * 32, .1);
            dr::round_activation(iq.data(), int(iq.size()), dr::Round::IndexFP4);
            Buf<float> diq(iq), diw(iw), scores(size_t(T) * CTX);
            const double sc = graph_us([&](cudaStream_t st) { da::index_scores(diq.p, diw.p, rr.p, 1, nullptr, nullptr, scores.p, CTX, T, st); });
            da::set_pick(false);
            const double tp = graph_us([&](cudaStream_t st) { da::top(scores.p, nullptr, nn.p, CTX, 512, picks.p, T, st, true); });
            const auto first = picks.get();
            da::set_pick(true);
            const double tf = graph_us([&](cudaStream_t st) { da::top(scores.p, nullptr, nn.p, CTX, 512, picks.p, T, st, true, scratch.p); });
            require(first == picks.get(), "the two ways to pick");
            da::set_pick(false);
            char buf[200];
            std::snprintf(buf, sizeof buf, "  %6d rows seen, T=%d: scores %.0f us, picks %.0f, with FNX_DS41_TOP_FAST %.0f\n", pos, T, sc, tp, tf);
            std::cout << buf;
        }
}
int main() {
    try {
        bool rejected = false;
        try {
            da::rope(nullptr, nullptr, 512, 8, 1, true, false, 0);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "uninitialized frequency table must fail before launch");
        da::init();
        for (bool fast : {false, true}) {
            da::set_fast(fast);
            std::cout << (fast ? "== the fast kernels\n" : "== the first kernels\n");
            grids();
            grids_boundaries();
            projections();
            wrap_and_replay();
            rows_ahead(fast);
            if (fast && (tile_failures || !tile_checks)) throw std::runtime_error("the window and the rows ahead of it on the tensor cores: too far from the reference");
            caches_and_attention(1);
            caches_and_attention(2);
            stale_selection(1);
            stale_selection(2);
            speed();
        }
        depth();
        check(cudaDeviceSynchronize());
        std::cout << "ds41_attn_test: PASS (" << required << " checks)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
