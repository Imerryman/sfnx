// Whole DSpark weights, work buffers and persistent rings on one target device.
#pragma once
#include "block_source.hpp"
#include "ds41_dspark.hpp"
#include "ds41_seed_turn.hpp"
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
// FNX_DS41_DRAFT_AHEAD=1: a pass's matrices and its chain with a step's loads ahead of its sums, the same drafts
inline bool draft_ahead() {
    const auto v = env_int("FNX_DS41_DRAFT_AHEAD", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_DRAFT_AHEAD: 0 or 1");
    return v == 1;
}
// FNX_DS41_SEED_BEHIND=1: a window's results leave the head's card before the drafter's rings are seeded from it, not after
inline bool seed_behind_option() {
    const auto v = env_int("FNX_DS41_SEED_BEHIND", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_SEED_BEHIND: 0 or 1");
    return v == 1;
}
class DsBlockSource : public BlockSource {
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
    void seed_from_trunk(int rows, const float*, const DsSeedRow*);
    void join_seed();   // the head stream after the seed: once its own work for the window is queued
    // FNX_DS41_SEED_BEHIND: a window's graph leaves the seed out, seed_behind() runs it from `taps` and `seed_rows` once `results` has passed, and what needs it settles first (ds41_seed_turn.hpp)
    bool behind() const { return behind_; }
    void seed_behind(int rows, cudaEvent_t results);
    void settle();
    float *taps=nullptr, *tap=nullptr;
    DsSeedRow* seed_rows=nullptr;
    DsLane* lanes=nullptr;
    ds41_attn::Window* rings=nullptr;
    void reset(int lane, cudaStream_t owner_stream);
    std::pair<char*, size_t> lane_state(int lane) const;
private:
    int device_, nlanes_;
    const int fast_ = draft_fast_option();
    const bool behind_ = seed_behind_option();
    bool alone_ = false, seed_open_ = false;
    cudaStream_t stream_;
    int tap_device_ = -1;
    cudaStream_t tap_stream_ = nullptr, seed_stream_ = nullptr, remote_draft_stream_ = nullptr;
    cudaEvent_t taps_ready_ = nullptr, seed_done_ = nullptr;
    void* pinned_ = nullptr;
    struct SeedStreams {
        DsBlockSource* s;
        void follow(cudaEvent_t results), done(), wait();
    };
    SeedTurn<SeedStreams> turn_{SeedStreams{this}};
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
    static constexpr int SEED_GRAPHS = 16;       // a decode window's rows at most; a prompt's wider ones seed kernel by kernel
    cudaGraphExec_t seed_graphs_[SEED_GRAPHS+1]={};
    std::function<std::unique_lock<std::mutex>()> lock_;
    std::unique_lock<std::mutex> lock() const { return lock_ && !remote_draft_stream_ ? lock_() : std::unique_lock<std::mutex>{}; }
    void pass(int lanes, bool solo);
    void record(int lanes, bool solo);
    void record_seed(int rows);
    template<class T>T* alloc(size_t n);
};
}
