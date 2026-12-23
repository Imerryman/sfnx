// Whole DSpark weights, work buffers and persistent rings on one target device.
#pragma once
#include "block_source.hpp"
#include "ds41_dspark.hpp"
#include "env.hpp"
#include <memory>
namespace fnx::ds41 {
// FNX_DS41_DRAFT_FAST=1: a remote draft with no target window in flight runs its boundaries on the whole card (3.6 ms of
// a 9.7 ms pass went to walking them through one block, which only an occupied card needs), the head no longer waits for
// the rings' seed, and the 64 best logits a position, which no caller reads, are left out. 2: the same, and a boundary is two launches
// that wait for nothing on the card, so that a draft beside a window is as fast.
inline int draft_fast_option() {
    const auto v = env_int("FNX_DS41_DRAFT_FAST", 0);
    if (v < 0 || v > 2) throw std::runtime_error("FNX_DS41_DRAFT_FAST: 0, 1 or 2");
    return int(v);
}
// What windows and lanes see of the drafter on a card: the lanes' rings there, and the seeds a window's rows leave in them
class DsSeeds {
public:
    virtual ~DsSeeds() = default;
    virtual void seed_from_trunk(int rows, const float* taps, const DsSeedRow* rows_at) = 0;
    virtual void join_seed() {}   // the head stream after the seed: once its own work for the window is queued
    virtual void reset(int lane, cudaStream_t owner_stream) = 0;
    virtual std::pair<char*, size_t> lane_state(int lane) const = 0;
    float *taps = nullptr, *tap = nullptr;   // where a window leaves its rows' three stream means, and one layer's on the way
    DsSeedRow* seed_rows = nullptr;
};
class DsBlockSource : public BlockSource, public DsSeeds {
public:
    DsBlockSource(const Gguf& ds, const Gguf& main, const DraftPlacement&, int lanes, cudaStream_t stream, bool mx_split = false);
    DsBlockSource(const DsparkW& weights, int device, int lanes, cudaStream_t stream);
    ~DsBlockSource();
    std::vector<BlockDraft> draft(const std::vector<BlockRequest>&) override;
    void alone(bool yes) override { alone_ = yes; }
    void exclusive(std::function<std::unique_lock<std::mutex>()> lock) override { lock_ = std::move(lock); }
    void record() override;
    void seed(int T); // taps/seed_rows already filled on stream
    void attach_taps(int device, cudaStream_t stream);
    void seed_from_trunk(int rows, const float*, const DsSeedRow*) override;
    void join_seed() override;
    DsLane* lanes=nullptr;
    ds41_attn::Window* rings=nullptr;
    void reset(int lane, cudaStream_t owner_stream) override;
    std::pair<char*, size_t> lane_state(int lane) const override;
private:
    int device_, nlanes_;
    const int fast_ = draft_fast_option();
    bool alone_ = false, seed_open_ = false;
    cudaStream_t stream_;
    int tap_device_ = -1;
    cudaStream_t tap_stream_ = nullptr, seed_stream_ = nullptr, remote_draft_stream_ = nullptr;
    cudaEvent_t taps_ready_ = nullptr, seed_done_ = nullptr;
    void* pinned_ = nullptr;
    std::unique_ptr<DsparkDev> weights_;
    DsparkW w_;
    void init();
    DsScratch scratch_;
    const bool fetch_ = env_int("FNX_DS41_FETCH", 0) == 1;   // small arrays from the host by a kernel (ds41_kernels.hpp)
    DsReq *reqs_=nullptr, *reqs_host_=nullptr;               // the latter page-locked
    int *tokens_=nullptr, *indices_=nullptr, *zero_=nullptr;
    float *confidence_=nullptr, *values_=nullptr, *pen_=nullptr;
    std::vector<std::shared_ptr<void>> allocations_;
    size_t buffer_bytes_ = 0;
    cudaGraphExec_t graphs_[2][DS_LANES+1]={};   // [on the whole card][lanes]
    std::function<std::unique_lock<std::mutex>()> lock_;
    std::unique_lock<std::mutex> lock() const { return lock_ && !remote_draft_stream_ ? lock_() : std::unique_lock<std::mutex>{}; }
    void pass(int lanes, bool solo);
    void record(int lanes, bool solo);
    template<class T>T* alloc(size_t n);
};
}
