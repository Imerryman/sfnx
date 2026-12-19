#include "ds41_attn_test_util.hpp"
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
    constexpr int IT = 3, STRIDE = 600;
    std::vector<da::Row> ir = {rows[127], rows[P + 129], rows[513]};
    Buf<da::Row> irr(ir);
    auto iq = randoms(IT * 32 * 128), iw = randoms(IT * 32, .1);
    dr::round_activation(iq.data(), int(iq.size()), dr::Round::IndexFP4);
    Buf<float> diq(iq), diw(iw), scores(IT * STRIDE);
    Buf<int> picks(IT * 512);
    std::vector<int> counts(IT, STRIDE);
    Buf<int> dn(counts);
    for (bool mapped : {false, true}) {
        std::vector<int> ids(IT * STRIDE);
        for (int t = 0; t < IT; ++t)
            for (int j = 0; j < STRIDE; ++j)
                ids[t * STRIDE + j] = STRIDE - 1 - j;
        Buf<int> did(ids);
        da::index_scores(diq.p, diw.p, irr.p, ratio, mapped ? did.p : nullptr, nullptr, scores.p, STRIDE, IT, 0);
        auto gs = scores.get();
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
        // Capture the attention split/merge with device-resident lane descriptors.
        cudaStream_t stream;
        check(cudaStreamCreate(&stream));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        da::attention(dq.p, ds.p, rq.p, SLOTS, ratio, se.p, part.p, out.p, groups, T, stream);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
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
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        check(cudaStreamDestroy(stream));
    }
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
        grids();
        projections();
        wrap_and_replay();
        caches_and_attention(1);
        caches_and_attention(2);
        check(cudaDeviceSynchronize());
        std::cout << "ds41_attn_test: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
