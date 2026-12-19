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
void test_candidates() {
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
    da::top(bs.p, nullptr, nb.p, B, 2048, out.p, T, st);
    da::candidate_expand(out.p, rr.p, entries.p, counts.p, T, st);
    check(cudaStreamEndCapture(st, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, st));
    check(cudaStreamSynchronize(st));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(st));
    auto got = out.get(), ee = entries.get();
    for (int t = 0; t < T; ++t) {
        dr::Vec score(s.begin() + t * N, s.begin() + t * N + rows[t].pos + 1);
        auto mask = dr::select_candidate_blocks(score);
        for (int j = 0; j < N; ++j) {
            bool found = std::binary_search(
                got.begin() + t * 2048, got.begin() + t * 2048 + std::min(2048, int((score.size() + 7) / 8)), j / 8);
            if (j < int(score.size()))
                require(found == mask[j], "candidate reference mask");
        }
        for (int j = 0; j < 16384; ++j) {
            int block = got[t * 2048 + j / 8], id = block * 8 + j % 8;
            require(ee[t * 16384 + j] == ((block >= 0 && id <= rows[t].pos) ? id : -1), "expand partial newest block");
        }
    }
    std::cout << "candidate top-2048: ties, forced newest, partial blocks PASS\n";
}
int main() {
    try {
        da::init();
        test_top();
        test_candidates();
        check(cudaDeviceSynchronize());
        std::cout << "ds41_top_test: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
