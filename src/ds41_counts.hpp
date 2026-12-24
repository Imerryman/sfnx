// How often each expert of a stage was picked: a buffer on the card that asks the CPU, but the model's, not the Engine's, so it outlives the Engine that made it. With FNX_DS41_ASK_NARROW another card may ask in
// the next one, and the counts go with it. Whatever fails on the way, they are still there afterwards, in one place: the old buffer goes only once the new one holds them. Plain C++, for ds41_contract_test.
#pragma once
#include <vector>

namespace fnx::ds41 {
// at, on: the buffer and its card, or null: then new ones, all zero. Cards: make(card) a buffer; zero(card, p); read(card, p) all of its counts; write(card, p, counts); each of them may throw, and waits for
// what it does. drop(card, p) lets one go and never throws (if it cannot, it says so, and the memory stays taken: the counts are elsewhere by then)
template <class Cards>
void counts_to(Cards&& cards, unsigned*& at, int& on, int card) {
    if (at && on == card) return;
    std::vector<unsigned> counted;
    if (at) counted = cards.read(on, at);
    unsigned* made = cards.make(card);
    try {
        if (at) cards.write(card, made, counted);
        else cards.zero(card, made);
    } catch (...) {
        cards.drop(card, made);
        throw;
    }
    unsigned* const old = at;
    const int was = on;
    at = made, on = card;
    if (old) cards.drop(was, old);
}
}  // namespace fnx::ds41
