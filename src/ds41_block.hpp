// Whole DSpark weights, work buffers and persistent rings on one target device.
#pragma once
#include "block_source.hpp"
#include "ds41_draw.hpp"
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
// FNX_DS41_DRAW=1: a request with a temperature gets drafts drawn from DSpark's own distribution, which is what its chances were trained on. Off, nothing of it is there: no memory,
// no kernel in the recorded pass.
inline bool draw_option() {
    const auto v = env_int("FNX_DS41_DRAW", 0);
    if (v < 0 || v > 1) throw std::runtime_error("FNX_DS41_DRAW: 0 or 1");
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
    void keep(int lane, int places) override;
    std::vector<double> chances(int lane, int place, const std::vector<int>& tokens) override;
    void seed(int T); // taps/seed_rows already filled on stream
    void attach_taps(int device, cudaStream_t stream);
    void seed_from_trunk(int rows, const float*, const DsSeedRow*);
    void join_seed();   // the head stream after the seed: once its own work for the window is queued
    float *taps=nullptr, *tap=nullptr;
    DsSeedRow* seed_rows=nullptr;
    DsLane* lanes=nullptr;
    ds41_attn::Window* rings=nullptr;
    void reset(int lane, cudaStream_t owner_stream);
    std::pair<char*, size_t> lane_state(int lane) const;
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
    const bool ranked_ = !fast_ || wants_candidates();       // the 64 best logits a position come along
    // ---- drawn drafts (FNX_DS41_DRAW=1). A drawn draft is judged with its place's whole distribution, which the next pass writes over: the rows of the places offered go to
    // page-locked memory on a stream of their own, and nobody waits for them before the window that judges the drafts has come back.
    const bool draw_ = draw_option();
    Draw *draws_ = nullptr, *draws_host_ = nullptr;   // [DS_LANES], by request; the latter page-locked
    Mass* mass_ = nullptr;                            // [DS_ROWS][DS_MK_BLOCKS]
    float* rows_host_ = nullptr;                      // [lanes][DS_BLOCK][VOCAB], page-locked
    cudaStream_t rows_stream_ = nullptr;
    struct Drawn {
        cudaEvent_t copied = nullptr;
        int request = -1;                             // its place in the last pass, while its rows are still there
        int kept = 0;                                 // places whose rows are on their way
        bool here = false;                            // and have arrived
        float heat = 0;
        double log_mass[DS_BLOCK] = {};
    };
    std::vector<Drawn> drawn_;                        // [lanes]
    void draw_init();
    // ---- end drawn drafts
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
