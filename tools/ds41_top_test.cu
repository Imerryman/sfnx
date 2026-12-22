#include "ds41_attn_test_util.hpp"
void test_top() {
    constexpr int N = 20009, T = 6;
    auto s = randoms(N * T);
    std::vector<int> n = {0, 1, 511, 512, 8193, N}, ids(N * T);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < N; ++j) {
            ids[t * N + j] = 2 * (N - 1 - j);
            if (t == 2 || t == 4)
                s[t * N + j] = 1;
        }
    s[5 * N + 7] = INFINITY;
    s[5 * N + 8] = -INFINITY;
    s[5 * N + 9] = -0.f;
    s[5 * N + 10] = 0.f;
    Buf<float> ds(s);
    Buf<int> dn(n), di(ids), out(T * 512);
    for (bool mapped : {false, true}) {
        da::top(ds.p, mapped ? di.p : nullptr, dn.p, N, 512, out.p, T, 0);
        auto got = out.get();
        for (int t = 0; t < T; ++t) {
            std::vector<int> order(n[t]);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                float x = s[t * N + a], y = s[t * N + b];
                return x > y || (x == y && (mapped ? ids[t * N + a] < ids[t * N + b] : a < b));
            });
            std::vector<int> want;
            for (int j : order)
                if (s[t * N + j] > -INFINITY && want.size() < 512)
                    want.push_back(mapped ? ids[t * N + j] : j);
            std::sort(want.begin(), want.end());
            want.resize(512, -1);
            require(std::equal(want.begin(), want.end(), got.begin() + t * 512), "top sort comparison");
        }
    }
    std::cout << "top-512: empty, short, ties, infinities, mapped ids, >8192 PASS\n";
}
// Exercise both branches within one grid, with full candidate capacity, holes,
// permutations, trailing masks and valid entries across the shared cache boundary.
void test_masked_prefix() {
    constexpr int N = 16384, T = 11;
    const int valid[T] = {0,1,255,511,512,513,2048,2049,8192,8193,N};
    std::vector<int> count(T, N), ids(N*T, -1);
    std::vector<float> scores(N*T, -INFINITY);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < valid[t]; ++j) {
            ids[t*N+j] = t == 2 ? valid[t]-1-j : j;
            scores[t*N+j] = j % 7;
        }
    scores[3*N+253] = -INFINITY;
    ids[5*N+3] = -1;
    scores[7*N+2048] = INFINITY;
    scores[8*N+8191] = -0.f;
    Buf<float> ds(scores);
    Buf<int> dn(count), di(ids);
    for (bool mapped : {false, true})
        for (int k : {512, 2048}) {
            Buf<int> baseline(T*k), candidate(T*k);
            da::top(ds.p, mapped ? di.p : nullptr, dn.p, N, k, baseline.p, T, 0);
            da::top(ds.p, mapped ? di.p : nullptr, dn.p, N, k, candidate.p, T, 0, true);
            require(candidate.get() == baseline.get(), "padded prefix parity");
        }
}

// Lists as long as a context, against the kernel that reads them whole for every bit: scores as they come, by the thousand alike (more of
// them than a thinned list has room for), all alike, few that count at all, and most below zero.
void test_long() {
    for (const int stride : {8200, 65536, 131072, 262144}) {
        const int N = stride, T = 9;
        std::mt19937 rng(stride);
        auto s = randoms(size_t(N) * T);
        std::vector<int> n(T, N);
        n[7] = 8192, n[8] = 8193;
        for (int j = 0; j < N; ++j) {
            s[size_t(1) * N + j] = float(rng() % 7);
            s[size_t(2) * N + j] = 1.f;
            s[size_t(3) * N + j] = rng() % 300 ? -INFINITY : s[size_t(3) * N + j];
            s[size_t(4) * N + j] = -INFINITY;
            s[size_t(5) * N + j] = j % 1000 == 3 ? 1e-30f * float(j) : -std::fabs(s[size_t(5) * N + j]);
            s[size_t(6) * N + j] = std::ldexp(1.f + float(j % 64) / 64, -int(rng() % 40));
        }
        s[N - 1] = INFINITY;
        Buf<float> ds(s);
        Buf<int> dn(n);
        Buf<char> scratch(size_t(T) * da::PICK_SCRATCH);
        for (const int k : {512, 2048}) {
            Buf<int> whole(size_t(T) * k), thinned(size_t(T) * k), plain(size_t(T) * k);
            da::set_pick(false);
            da::top(ds.p, nullptr, dn.p, N, k, whole.p, T, 0);
            da::set_pick(true);
            da::top(ds.p, nullptr, dn.p, N, k, thinned.p, T, 0, false, scratch.p);
            da::top(ds.p, nullptr, dn.p, N, k, plain.p, T, 0);
            const auto w = whole.get(), a = thinned.get(), b = plain.get();
            for (int t = 0; t < T; ++t) {
                require(std::equal(w.begin() + t * k, w.begin() + (t + 1) * k, a.begin() + t * k), "a thinned list's picks");
                require(std::equal(w.begin() + t * k, w.begin() + (t + 1) * k, b.begin() + t * k), "a long list's picks, digit by digit");
            }
        }
    }
    std::cout << "lists up to 262,144: thinned and whole, ties, few valid, negative PASS\n";
}

void test_candidates(bool prefix, bool grid) {
    constexpr int N = 18008, B = N / 8, T = 2;
    auto s = randoms(N * T);
    for (int j = 0; j < N; ++j)
        s[j] = 1;
    std::vector<da::Row> rows(T);
    rows[0].pos = N - 4;
    rows[1].pos = 128;
    Buf<da::Row> rr(rows);
    Buf<float> ss(s), bs(B * T);
    Buf<int> nb(T), out(T * 2048), entries(T * 16384), counts(T);
    cudaStream_t st;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreate(&st));
    check(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    da::candidate_scores(ss.p, rr.p, bs.p, nb.p, N, B, T, st);
    da::top(bs.p, nullptr, nb.p, B, 2048, out.p, T, st, prefix);
    da::candidate_expand(out.p, rr.p, entries.p, counts.p, T, st, grid);
    check(cudaStreamEndCapture(st, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, st));
    check(cudaStreamSynchronize(st));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(st));
    auto got = out.get(), ee = entries.get(), spans = counts.get();
    for (int t = 0; t < T; ++t) {
        dr::Vec score(s.begin() + t * N, s.begin() + t * N + rows[t].pos + 1);
        auto mask = dr::select_candidate_blocks(score);
        for (int j = 0; j < N; ++j) {
            bool found = std::binary_search(
                got.begin() + t * 2048, got.begin() + t * 2048 + std::min(2048, int((score.size() + 7) / 8)), j / 8);
            if (j < int(score.size()))
                require(found == mask[j], "candidate reference mask");
        }
        int end = 0;
        for (int j = 0; j < 16384; ++j) {
            if (ee[t * 16384 + j] >= 0) end = j + 1;
            int block = got[t * 2048 + j / 8], id = block * 8 + j % 8;
            require(ee[t * 16384 + j] == ((block >= 0 && id <= rows[t].pos) ? id : -1), "expand partial newest block");
        }
        require(spans[t] == (grid ? end : 16384), "candidate extent after captured expansion");
    }
    std::cout << "candidate top-2048: ties, forced newest, partial blocks PASS\n";
}
// A caller that sizes blocks below ceil(visible/8) must lose the newest blocks, not hand
// top() a row count larger than its stride (blocks=2048 for a lane at pos 300000 read
// ~35k floats past every row of bs). The clamped list still selects normally.
void test_candidates_clamped() {
    constexpr int T = 2, STRIDE = 32768, B = 3000;
    auto s = randoms(STRIDE * T);
    std::vector<da::Row> rows(T);
    rows[0].pos = STRIDE - 1; // 4096 blocks needed, only B were reserved
    rows[1].pos = 8 * B - 9;  // 2999 blocks: the newest one still fits
    Buf<da::Row> rr(rows);
    Buf<float> ss(s), bs(B * T);
    Buf<int> nb(T), out(T * 2048);
    da::candidate_scores(ss.p, rr.p, bs.p, nb.p, STRIDE, B, T, 0);
    da::top(bs.p, nullptr, nb.p, B, 2048, out.p, T, 0); // n[t] must stay inside each bs row
    check(cudaDeviceSynchronize());
    auto gb = bs.get();
    auto gn = nb.get();
    auto got = out.get();
    for (int t = 0; t < T; ++t) {
        int n = rows[t].pos + 1, need = (n + 7) / 8, keep = std::min(need, B);
        require(gn[t] == keep, "candidate count clamped to blocks");
        std::vector<float> block(B, -INFINITY);
        for (int b = 0; b < B; ++b)
            for (int j = 8 * b; j < std::min(n, 8 * b + 8); ++j)
                block[b] = std::max(block[b], s[t * STRIDE + j]);
        if (need <= B)
            block[need - 1] = INFINITY; // pinned only while the newest block is in the list
        for (int b = 0; b < keep; ++b)
            require(gb[size_t(t) * B + b] == block[b], "clamped candidate maxima");
        std::vector<int> idx(keep);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            return block[a] > block[b] || (block[a] == block[b] && a < b);
        });
        std::vector<int> want;
        for (int b : idx)
            if (block[b] > -INFINITY && want.size() < 2048)
                want.push_back(b);
        std::sort(want.begin(), want.end());
        want.resize(2048, -1);
        require(std::equal(want.begin(), want.end(), got.begin() + t * 2048), "clamped candidate selection");
        bool newest = std::binary_search(got.begin() + t * 2048, got.begin() + t * 2048 + 2048, need - 1);
        require(newest == (need <= B), "newest block pinned only when it fits");
    }
    std::cout << "candidate blocks: under-sized list clamped in bounds PASS\n";
}
int main() {
    try {
        da::init();
        for (const bool pick : {false, true}) {
            da::set_pick(pick);
            std::cout << (pick ? "== FNX_DS41_TOP_FAST\n" : "== the first kernel\n");
            test_top();
            test_masked_prefix();
            for (bool prefix : {false, true})
                for (bool grid : {false, true}) test_candidates(prefix, grid);
            test_candidates_clamped();
        }
        test_long();
        check(cudaDeviceSynchronize());
        std::cout << "ds41_top_test: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
