// DSpark over the last stage's cards (FNX_DS41_DRAFT_SPLIT=1; ds41_dspark.hpp's split pass). A pass of one lane reads 2.2 GB on one card, 2.8 ms of
// its 4.7; with a part of every matrix on each card they read it together, and the head's rows are the trunk's own. Every card has all of the lanes'
// rings: a window seeds them from the card's own streams, which are the same on every card of a stage. A pass runs on the stage's window streams,
// where the host puts it between two windows.
#pragma once
#include "ds41_block.hpp"
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
namespace fnx::ds41 {
inline bool draft_split_option() {
    const auto v = env_int("FNX_DS41_DRAFT_SPLIT", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_DRAFT_SPLIT: 0 or 1");
    return v == 1;
}
class DsStageSource : public BlockSource {
public:
    struct Card {
        int device = 0;
        cudaStream_t stream = nullptr;
        DsPart part;
        const Q8S* head = nullptr;   // its rows of the trunk's head; null: loaded here
    };
    DsStageSource(const Gguf& ds, const Gguf& main, const std::vector<Card>& cards, int lanes, bool mx_split);
    ~DsStageSource();
    std::vector<BlockDraft> draft(const std::vector<BlockRequest>&) override;
    void record() override;
    void exclusive(std::function<std::unique_lock<std::mutex>()> lock) override { lock_ = std::move(lock); }   // for all of the stage's streams
    DsSeeds& seeds(int card);
    // For the test: what the last pass left on a card, every row's picks and h, the card's rows of the logits; and the confidences, on the card
    const DsScratch& scratch(int card) const;
    const float* confidences(int card) const;
    size_t weight_bytes(int card) const;
    size_t buffer_bytes(int card) const;
    static size_t buffers_for(int lanes, int cards);   // what a part takes on its card beside its weights
private:
    struct Part;
    std::vector<std::unique_ptr<Part>> parts_;
    std::function<std::unique_lock<std::mutex>()> lock_;
    std::unique_lock<std::mutex> lock() const { return lock_ ? lock_() : std::unique_lock<std::mutex>{}; }
    const Gguf& main_;
    int nlanes_;
    unsigned pass_ = 0;
    void restart();
};
// For the lab: FNX_DS41_DRAFT_SHADOW=FILE beside a one-card draft. A split one gets the same rings and requests and drafts as well, and FILE a line a request with
// both drafts. The text goes on by the first alone, so both are judged by the same tokens (serve/ds41/kept_drafts.py). It is not in the plan: its weights
// have to find room in FNX_DS41_HEADROOM_MIB.
class DsShadowSource : public BlockSource {
public:
    DsShadowSource(std::shared_ptr<DsBlockSource> drafts, int device, std::shared_ptr<DsStageSource> shadow, std::vector<int> devices, const std::string& path);
    ~DsShadowSource();
    std::vector<BlockDraft> draft(const std::vector<BlockRequest>&) override;
    void alone(bool yes) override { drafts_->alone(yes); }
    void record() override { drafts_->record(), shadow_->record(); }
private:
    std::shared_ptr<DsBlockSource> drafts_;
    std::shared_ptr<DsStageSource> shadow_;
    int device_;
    std::vector<int> devices_;
    std::FILE* out_;
};
}
