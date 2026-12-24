// What a card needs to take turns with the others of its stage (ds41_words.cuh says for what): no CUDA in here, the structures of ds41_attn.hpp and ds41_kernels.hpp hold it.
#pragma once
namespace fnx::ds41 {
constexpr int TURN_PEERS = 4;
struct Turns {
    unsigned long long* in = nullptr;            // this card's words, [TURN_PEERS], zero at first and where the tags begin again: card c's at c
    unsigned long long* peer[TURN_PEERS] = {};   // every card's
    const unsigned* tag = nullptr;               // the window's, on this card
};
}  // namespace fnx::ds41
