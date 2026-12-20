// ds41 WP11b: one head card's block source and persistent lane rings.
#pragma once
#include "block_source.hpp"
#include "ds41_dspark.hpp"
#include <memory>
namespace fnx::ds41 {
class DsBlockSource : public BlockSource {
public:
    DsBlockSource(const Gguf& ds, const Gguf& main, int device, int lanes, cudaStream_t stream);
    DsBlockSource(const DsparkW& weights, int device, int lanes, cudaStream_t stream);
    ~DsBlockSource();
    std::vector<BlockDraft> draft(const std::vector<BlockRequest>&) override;
    void seed(int T); // taps/seed_rows already filled on stream
    float *taps=nullptr, *tap=nullptr;
    DsSeedRow* seed_rows=nullptr;
    DsLane* lanes=nullptr;
    ds41_attn::Window* rings=nullptr;
    void reset(int lane);
private:
    int device_, nlanes_;
    cudaStream_t stream_;
    std::unique_ptr<DsparkDev> weights_;
    DsparkW w_;
    void init();
    DsScratch scratch_;
    DsReq* reqs_=nullptr;
    int *tokens_=nullptr, *indices_=nullptr, *zero_=nullptr;
    float *confidence_=nullptr, *values_=nullptr, *pen_=nullptr;
    std::vector<std::shared_ptr<void>> allocations_;
    cudaGraphExec_t graphs_[DS_LANES+1]={};
    template<class T>T* alloc(size_t n);
};
}
