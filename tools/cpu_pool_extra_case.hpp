// The small model that the further tests of the pool share, with tools/cpu_pool_test.cpp's own functions
#pragma once
#define main cpu_pool_test_main
#include "cpu_pool_test.cpp"
#undef main

namespace {

struct Case {
    Model M;
    std::vector<TB> bs;
    std::unique_ptr<NumaArena> A;
    std::vector<Out> want;
    // kinds: of its two layers' matrices, where they are not MXFP4
    explicit Case(int node, int parts = 2, const std::vector<LayerKinds>& kinds = {}) {
        ExpertShape s;
        s.k_in = 768, s.ff = 1024, s.n_out = 768, s.nexp = 64, s.gated = true, s.act = Act::SWIGLU;
        M = make_model(kinds.empty() ? "small" : "small, i-quants", s, 10.0f, 2, 8, 5, kinds);
        bs = batches(M, 6);
        A = make_arena(M, std::vector<int>((size_t) parts, node));
        for (const TB& b : bs) want.push_back(reference(M, *A, b));
    }
    size_t expert() const { return (2 * A->unit_bytes(NumaArena::UP) + A->unit_bytes(NumaArena::DOWN)) * (size_t) M.s.nb(); }   // (MXFP4's)
    bool run(CpuPool& pool, size_t i, std::string& why) const {
        std::vector<int> id(bs[i].ent.size());
        for (size_t q = 0; q < id.size(); ++q) id[q] = (int) q;
        return compare(run_pool(pool, M, bs[i], id), want[i], A->parts(), (size_t) M.s.n_out, why);
    }
    bool run_sum(CpuPool& pool, size_t i, std::string& why) const {   // of two parts, added up by the pool (Batch::sum)
        std::vector<int> id(bs[i].ent.size());
        for (size_t q = 0; q < id.size(); ++q) id[q] = (int) q;
        Out sum = want[i];
        const size_t half = (size_t) MB_ROWS * (size_t) M.s.n_out;
        for (size_t v = 0; v < half; ++v) sum.v[v] += sum.v[half + v];
        return compare(run_pool(pool, M, bs[i], id, true), sum, 1, (size_t) M.s.n_out, why);
    }
};
// a down that waits block by block for its activations, and one of MXFP4 behind i-quants
const std::vector<LayerKinds> IQ_KINDS{{iq::Kind::IQ2_XXS, iq::Kind::IQ3_XXS}, {iq::Kind::IQ2_S, iq::Kind::MXFP4}};

}  // namespace
