// Whole DSpark weights, work buffers and persistent rings on one target device.
#pragma once
#include "block_source.hpp"
#include "ds41_card_count.hpp"
#include "ds41_draft_cards.hpp"
#include "ds41_draft_record.hpp"
#include "ds41_dspark.hpp"
#include "ds41_attn.hpp"
#include "env.hpp"
#include <memory>
namespace fnx::ds41 {
struct StageRing;   // ds41_ring.cuh
// FNX_DS41_DRAFT_FAST=1: a remote draft with no target window in flight runs its boundaries on the whole card (3.6 ms of
// a 9.7 ms pass went to walking them through one block, which only an occupied card needs), the head no longer waits for
// the rings' seed, and the 64 best logits a position, which no caller reads, are left out. 2: the same, and a boundary is two launches
// that wait for nothing on the card, so that a draft beside a window is as fast. 3: as 2, and the boundaries and experts take the kernels that the windows got since (WINDOW_FAST, WEIGHTS_ONCE, SHARED_PLANES,
// H_INSIDE), with the same bits; without FNX_DS41_MX_SPLIT=1 there is no such kernel for the experts, and it is refused.
inline int draft_fast_option() {
    const auto v = env_int("FNX_DS41_DRAFT_FAST", 0);
    if (v < 0 || v > 3) throw std::runtime_error("FNX_DS41_DRAFT_FAST: 0, 1, 2 or 3");
    return int(v);
}
// FNX_DS41_DRAFT_AHEAD=1: a pass's matrices and its chain with a step's loads ahead of its sums, the same drafts
inline bool draft_ahead() {
    const auto v = env_int("FNX_DS41_DRAFT_AHEAD", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_DRAFT_AHEAD: 0 or 1");
    return v == 1;
}
// FNX_DS41_DRAFT_HEADS=2: the drafter's attention for two or three lanes with half of its heads on another card of the stage (DsHelp), the same drafts. Needs FNX_DS41_DRAFT_CARDS=1
// 4: every card of the stage has a quarter of them, for any number of lanes; stands in the sums of FNX_DS41_DRAFT_EXPERTS and needs it (ds41_draft_cards.hpp). 2 has no place there
inline int draft_heads_option() {
    const auto v = env_int("FNX_DS41_DRAFT_HEADS", 0);
    if (v != 0 && v != 2 && v != 4) throw std::runtime_error("FNX_DS41_DRAFT_HEADS: 0, 2 or 4");
    return int(v);
}
constexpr size_t DRAFT_FREE = size_t(128) << 20;   // what a card keeps free behind all that a draft puts there
class DsBlockSource : public BlockSource {
public:
    DsBlockSource(const Gguf& ds, const Gguf& main, const DraftPlacement&, int lanes, cudaStream_t stream, bool mx_split = false);
    DsBlockSource(const DsparkW& weights, int device, int lanes, cudaStream_t stream);
    ~DsBlockSource();
    std::vector<BlockDraft> draft(const std::vector<BlockRequest>&) override;
    bool begin(const std::vector<BlockRequest>&) override;   // over the stage's cards (attach_cards)
    std::vector<BlockDraft> take() override;
    // FNX_DS41_CARD_DRAFT: a draft over the cards behind a window whose kept words this card counts itself. Launched at once; the stage's lock is the caller's. count: in this card's memory; behind: when the stage's
    // other cards have their lists. -> a number for followed(), which gives what the card asked for and what came of it, or for drop(). Up to FLIGHTS - 1 drafts may be on their way.
    // What such a draft writes into its lanes' rings may be over rows of the window that are the lane's: they are put aside before it, and put_back() brings them back, in the stream's order and without waiting for anything,
    // for every lane whose draft is not taken. That has to come before anything else is asked for the lane.
    int follow(const CardCount* count, const CardLists&, int lanes, const std::vector<cudaEvent_t>& behind);
    struct Followed {
        std::vector<BlockRequest> asked;
        std::vector<BlockDraft> drafts;
        cudaEvent_t end = nullptr;   // on this card (with a time)
    };
    Followed followed(int which);
    void drop(int which);                        // nobody will ask for it. Its end is still looked at:
    void land_dropped();                         // before a window behind such drafts is waited for: that they are through in patience_s, and flagged nothing
    void put_back(const std::vector<int>& lanes);
    void alone(bool yes) override { alone_ = yes; }
    void exclusive(std::function<std::unique_lock<std::mutex>()> lock) override { lock_ = std::move(lock); }
    void record() override;
    void seed(int T); // taps/seed_rows already filled on stream
    void attach_taps(int device, cudaStream_t stream);
    void seed_from_trunk(int rows, const float*, const DsSeedRow*);
    void join_seed();   // the head stream after the seed: once its own work for the window is queued
    float *taps=nullptr, *tap=nullptr;
    DsSeedRow* seed_rows=nullptr;
    DsLane* lanes=nullptr;
    ds41_attn::Window* rings=nullptr;
    void reset(int lane, cudaStream_t stream, int card = 0);        // card, stream: of the stage's (0: the drafter's own), where the others keep the lanes' rings, too (rings_on)
    std::pair<char*, size_t> lane_state(int lane, int card = 0) const;
    bool rings_on(int card) const;                                   // FNX_DS41_DRAFT_HEADS=4: on all of the stage's cards, equal byte for byte
    // FNX_DS41_DRAFT_CARDS (ds41_draft_cards.hpp): the head and the chain over this card and the others of its stage. first: this card's words of the head; others in the stage's order, each with its stream for windows and its
    // words of the trunk's head as it holds them. w1, w2: the chain's tables on the host (BF16, [VOCAB][256])
    struct Card {
        int device = -1;
        cudaStream_t stream = nullptr;
        Q8S head;
        int v0 = 0, v1 = 0;
    };
    // FNX_DS41_DRAFT_EXPERTS, and FNX_DS41_DRAFT_HEADS=4 with it: the drafter's blocks over the stage's cards, once attach_cards has them. rings: each card's side of the stage's sums, in attach_cards' order; the files as this
    // object was made from. The placement has kept room for it (DraftPlacement::more)
    void attach_split(const std::vector<StageRing>& rings, const Gguf& ds, const Gguf& main);
    void attach_help();   // FNX_DS41_DRAFT_HEADS=2, once the cards are there: the stage's third card (of two: the second) takes its half
    void attach_cards(const Card& first, const std::vector<Card>& others, const uint16_t* w1, const uint16_t* w2);
    bool lost() const override { return lost_; }
    double patience_s = 30;            // of the host with a draft over the cards: longer than a kernel's own, 10 s at full clock and twice that at the worst (a test's is shorter)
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
    const int fast_ = draft_fast_option(), heads_ = draft_heads_option();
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
    struct Part {   // a card's side of the shared head and chain; [0] this one's
        Card at;
        DsPart p;
        cudaEvent_t ready = nullptr;   // through with all that came before the draft; [0]: with the drafter's blocks and what they share
        cudaGraphExec_t graphs[DS_LANES + 1] = {};
    };
    std::vector<Part> parts_;
    cudaGraphExec_t front_[DS_LANES + 1] = {};
    struct Help {   // the half of the attention on another card (attach_help); a draft's front in pieces then, since events between the cards stand outside of graphs
        size_t card = 0;   // 0: nobody helps
        DsHelp to;
        DsHeads own;
        cudaEvent_t in[DS_BLOCKS] = {}, out[DS_BLOCKS] = {};   // the drafter's card: a block's rows are over there; the other: its half is back
        cudaGraphExec_t mine[4][2 * DS_BLOCKS + 1] = {}, theirs[4][DS_BLOCKS] = {};   // [lanes]
    } help_;
    bool helped(int lanes) const { return help_.card && (lanes == 2 || lanes == 3) && !given_rows; }
    unsigned pass_ = 0;
    struct Got { int tokens[DS_ROWS]; float confidence[DS_ROWS]; unsigned err; DsReq asked[DS_LANES]; };
    struct Flight {                              // a draft over the cards that is on its way
        Got* got = nullptr;                      // page-locked, as is its number: a draft that is given up may still write there
        unsigned* pass = nullptr;
        cudaEvent_t end = nullptr;
        int lanes = 0;                           // 0: none, or its end has been seen
        bool dropped = false;
        bool first = false;                      // the first with so many lanes
    };
    static constexpr int FLIGHTS = 4;
    Flight flights_[FLIGHTS];
    int next_ = 0, begun_ = -1;                  // whose turn it is; the one that begin() has launched
    bool lost_ = false;                          // a draft over the cards has failed: while it was launched, or in its results
    ds41_attn::Window* aside_ = nullptr;         // [lane][DS_BLOCKS][DS_BLOCK], and [lane]: put aside for put_back()
    int* aside_pos_ = nullptr;
    cudaEvent_t back_ = nullptr;                 // what put_back() has written on the other cards is there
    Flight& flight(int lanes);                   // the next one; if nobody has taken its last draft, that one's end is waited for
    void land(Flight&);                          // waits for its end and looks at its error word
    std::vector<DsReq> requests(const std::vector<BlockRequest>&) const;
    void ask(const std::vector<DsReq>&);         // begin() with the lock held
    void say_free(int lanes) const;
    std::vector<BlockDraft> told(int lanes, const int* tokens, const float* confidence, const float* values, const int* candidates) const;
    struct Split;
    std::unique_ptr<Split> split_;
    void split_piece(size_t card, int lanes);
    void launch_split(int lanes, Flight&, bool counted);
    void front_piece(int lanes, int piece);       // 0: up to block 0's rows; 1, 3, 5: this card's half of a block; 2, 4, 6: behind both halves up to the next block's rows, or to the end
    void help_piece(int lanes, int block);
    template <class Run> void front_helped(int lanes, Run&& run);
    std::unique_ptr<DraftRecorder> record_ = draft_recorder();
    void keep(const std::vector<DsReq>&, const std::vector<int>& words, const std::vector<float>& confidence);
    void wait_cards(cudaEvent_t) const;           // patience_s at the most
    void drain_card(size_t card);                 // what its stream has so far, waited for the same way
    void front(int lanes);
    void share(int lanes);
    cudaEvent_t event(int device, unsigned how = cudaEventDisableTiming);
    void* locked(size_t bytes);   // page-locked, as long as this object
    void spread(const DsSeedRow* rows, int count);
    void take_given(int lanes, cudaStream_t st);
    void part(size_t card, int lanes);
    void record_cards(int lanes);
    // A draft over the cards, whole: its number, every card's kernels, its results' way to the host. counted: this card alone knows what is asked (follow), and has handed out what the others start from
    void launch_over(int lanes, Flight&, bool counted);
    void launch_cards(int lanes, Flight&);
    void ask_back(int lanes, Flight&);
    double launch_ms_[DS_LANES + 1] = {};         // of the host, over the cards; FNX_DS41_DRAFT_TIMES=1 (a lab's): printed at the end
    long launched_[DS_LANES + 1] = {};
    void begin_passes();
    void pass(int lanes, bool solo);
    void record(int lanes, bool solo);
    template<class T>T* alloc(size_t n);
    template<class T>T* alloc_on(int device, size_t n);
};
}
