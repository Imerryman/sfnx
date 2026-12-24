// Whole DSpark weights, work buffers and persistent rings on one target device.
#pragma once
#include "block_source.hpp"
#include "ds41_draft_cards.hpp"
#include "ds41_draw.hpp"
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
    // FNX_DS41_DRAFT_CARDS (ds41_draft_cards.hpp): the head and the chain over this card and the others of its stage. first: this card's words of the head; others in the stage's order, each with its stream for windows and its
    // words of the trunk's head as it holds them. w1, w2: the chain's tables on the host (BF16, [VOCAB][256])
    struct Card {
        int device = -1;
        cudaStream_t stream = nullptr;
        Q8S head;
        int v0 = 0, v1 = 0;
    };
    void attach_cards(const Card& first, const std::vector<Card>& others, const uint16_t* w1, const uint16_t* w2);
    bool lost() const override { return lost_; }
    unsigned pass_end = MEET_PASSES;   // (a test has them begin again sooner)
    int leave_out = -1;                // (a test's: this card of the stage gets nothing of the next draft)
    // (a test's: rows to score as the blocks would leave them, [L][5][Q8_ROW], and the words before, on this card; the blocks are left out then. Set before the first draft)
    const void* given_rows = nullptr;
    const int* given_words = nullptr;
    // (a test's: a card's part and its stream; [0] this one's)
    std::pair<const DsPart*, cudaStream_t> card_part(size_t c) const { return {&parts_.at(c).p, parts_.at(c).at.stream}; }
    const float* all_scores() const { return scratch_.logits; }   // (of a draft on one card)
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
    static constexpr int SEED_GRAPHS = 16;       // a decode window's rows at most; a prompt's wider ones seed kernel by kernel
    cudaGraphExec_t seed_graphs_[SEED_GRAPHS+1]={};
    std::function<std::unique_lock<std::mutex>()> lock_;
    std::unique_lock<std::mutex> lock() const { return lock_ && !remote_draft_stream_ ? lock_() : std::unique_lock<std::mutex>{}; }
    struct Part {   // a card's side of the shared head and chain; [0] this one's
        Card at;
        DsPart p;
        cudaEvent_t ready = nullptr;   // through with all that came before the draft; [0]: with the drafter's blocks and what they share
        cudaGraphExec_t graphs[DS_LANES + 1] = {};
    };
    std::vector<Part> parts_;
    cudaGraphExec_t front_[DS_LANES + 1] = {};
    unsigned pass_ = 0, *pass_host_ = nullptr;   // page-locked
    bool lost_ = false;
    void front(int lanes);
    void take_given(int lanes, cudaStream_t st);
    void part(size_t card, int lanes);
    void record_cards(int lanes);
    void launch_cards(int lanes);
    void begin_passes();
    void pass(int lanes, bool solo);
    void record(int lanes, bool solo);
    void record_seed(int rows);
    template<class T>T* alloc(size_t n);
    template<class T>T* alloc_on(int device, size_t n);
};
}
