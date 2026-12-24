// The drafter's head and its chain over all cards of its stage (FNX_DS41_DRAFT_CARDS=1): the rules and sizes. No CUDA in here.
//
// The drafter's blocks run on the stage's first card as before. Then every card scores its own words of the vocabulary, as it holds them of the trunk's head, and in each of the chain's five steps the cards tell each
// other their best word. THE DRAFTS ARE THE SAME BITS AS ONE CARD'S: no sum goes over the cards. A word's score is one row of the head times the same 8-bit input, and one row of the chain's table times the row of the word
// before, both whole on one card and by the kernels that one card runs. What is taken over the cards is a largest key, and that does not hang on who holds which word (draft_key).
//
// WHO WAITS FOR WHOM. Cards of a stage get all their work in one order on one stream each: windows, a bulk read's layers and drafts are launched on every card under the stage's lock. So the cards are through with what came
// before a draft at different times, but never in another order. Before the shared part each card's stream waits for all the others' to have come so far (DsBlockSource::launch_cards): events, no kernel. So from then on a card
// waits for nothing but this draft on the others. Beside it run at most experts on their way into free slots, on streams of their own, for which nothing here waits.
//
// WHEN A DRAFT IS OVER. Behind its last step each card has a launch of its own that tells the drafter's card so, with its error word (k_ds_meet_end), and the drafter's card waits for all of these before its results go to the
// host. So a draft that has been returned has left nothing running on any card: the next one may write its rows, its anchors and its number to all of them at once. And no error stays on the card that has it.
//
// IF A CARD DOES NOT COME, a thread waits about 10 s (Patience, ds41_words.cuh), flags its card and goes on with zeros; a flagged card tells the others so with its next word, the last one at the draft's end, and nobody on a
// flagged card waits again. A card whose EARLIER work does not end never lets the others begin, and no kernel's patience runs then: the host gives the draft up after 30 s (DsBlockSource::patience_s). (If a bulk read waits for the same card at that moment,
// its worker goes on waiting, as it does without this setting: then the front end's watchdog ends the engine, after 120 s and what it allows the read.) Either way the draft
// fails, and with it the Engine (BlockSource::lost): what the cards tell each other can't be trusted any more. The same holds for a call to CUDA that fails anywhere between a draft's first launch and its results.
#pragma once
#include "ds41_model.hpp"
#include "env.hpp"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#if defined(__CUDACC__)
#define DS_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define DS_HOST_DEVICE inline
#endif

namespace fnx::ds41 {
inline bool draft_cards_option() {
    const auto v = env_int("FNX_DS41_DRAFT_CARDS", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_DRAFT_CARDS: 0 or 1");
    return v == 1;
}

// WHICH WORD WINS, on one card and on four: the one with the largest score, and of equal scores the one with the LOWEST NUMBER. A score's bits and its word as one number: a larger score is a larger number (-0 is below +0, a
// NaN without its sign above everything), of equal ones the lower word is the larger. No word's is 0. So the best of all is the best of the cards' bests, whoever holds them.
DS_HOST_DEVICE unsigned long long draft_key(unsigned score_bits, int word) {
    const unsigned up = (score_bits & 0x80000000u) ? ~score_bits : (score_bits | 0x80000000u);
    return ((unsigned long long) up << 32) | (unsigned long long) (0xffffffffu - (unsigned) word);
}
DS_HOST_DEVICE int draft_word(unsigned long long key) { return (int) (0xffffffffu - (unsigned) (key & 0xffffffffu)); }

// What a card sends for a lane and a step: 32 bits a word beside a tag that says the pass and the step, so every word stands for itself and none has to be cleared. The two halves of its best key, whether it has flagged an
// error, and its best word's row of the chain's first table, which the next step needs should that word win: a trip a step, not two.
constexpr int MEET_CARDS = 4, MEET_ROW = 256 / 2, MEET_WORDS = 3 + MEET_ROW;
// A step has words of its own. With one set for all, a fast card's next step could take the place of a word that a slow card has not read yet.
DS_HOST_DEVICE size_t meet_at(int step, int lane, int from) { return ((size_t) step * DS_LANES + (size_t) lane) * MEET_CARDS * MEET_WORDS + (size_t) from * MEET_WORDS; }
constexpr size_t MEET_STEPS = (size_t) DS_BLOCK * DS_LANES * MEET_CARDS * MEET_WORDS;
DS_HOST_DEVICE size_t meet_end_at(int from) { return MEET_STEPS + (size_t) from; }   // on the drafter's card: card `from` is through with the draft
constexpr size_t MEET_BOX = MEET_STEPS + MEET_CARDS;
constexpr unsigned MEET_PASSES = 1u << 29;   // then the boxes are cleared and the passes begin again
DS_HOST_DEVICE unsigned meet_tag(unsigned pass, int step) { return pass * 8u + (unsigned) step + 1u; }
static_assert(DS_BLOCK + 1 < 8 && (unsigned long long) MEET_PASSES * 8 == 1ull << 32, "every step of every pass has a tag, its end one more, and none is 0");   // (passes 0 .. MEET_PASSES - 1; the last one's last tag is below 2^32)

// A card's side of the comparison (k_ds_meet, ds41_meet.cuh)
struct DsMeet {
    int card = 0, count = 0;
    int v0 = 0;                                   // this card's words begin here
    const uint16_t* w1 = nullptr;                 // [its words][256] of the chain's first table
    uint16_t* e = nullptr;                        // [DS_LANES][256]: the row of the word chosen last, a lane's
    unsigned long long* box = nullptr;            // [MEET_BOX], written by the others
    unsigned long long* peer[MEET_CARDS] = {};    // every card's box
    const unsigned* pass = nullptr;
    unsigned* err = nullptr;
};

// What one of the other cards takes: its words' rows of the chain's two tables, the rows to score, scores, keys, box, and small things
constexpr size_t draft_card_weights(int words) { return size_t(2) * size_t(words) * 256 * 2; }
constexpr size_t draft_card_buffers(int words) {
    return size_t(DS_ROWS) * (N / 32 * 36) + size_t(DS_ROWS) * size_t(words) * 4 + size_t(DS_LANES) * 160 * 8 + MEET_BOX * 8 + size_t(DS_LANES) * (256 * 2 + 4) + 8;
}
constexpr size_t DRAFT_CARD_MARGIN = size_t(16) << 20;   // its graphs, a lane count each, and what the allocator rounds up
}  // namespace fnx::ds41
