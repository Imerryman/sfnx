// How many drawn drafts a sampled lane offers, and which source they come from (src/batch.cpp, src/session.cpp). Host arithmetic only: tools/drawn_drafts_test.cpp enumerates it.
//
// A draft drawn from q and judged by min(1, p / q), its place filled from max(0, p - q) where it falls, leaves the model's distribution as it is, but only if the choice to offer it
// was made without knowing it. A block source's stated chances know the tokens before their place: the chance of place 3 knows the drafts of places 1 and 2. So
//   - a place is offered by the chances up to its own, never by a later one;
//   - whether the lane takes the source's drafts or a lookup's is settled by the first chance, which knows only the text;
//   - where the window has too few rows, cut_to_window (batch_plan.hpp) cuts the longest lane until it fits. That keeps the lowest places of all, so a place's fate hangs on places below it in any
//     lane and never on one above it in its own, which would know its token; done twice, or in other groups, it is still so. Rows shared by another order beforehand would undo it:
//     a lane's next place could push out another lane's lower one, and the cut then spare this lane. So the lanes that draw offer what their own chances say, and the others are
//     planned without looking at them.
#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace fnx {

// the chance to reach and keep each place, as long as it is `least` or more: the places offered. chances: each place's own, given that those before it stand
inline std::vector<double> drawn_reach(const std::vector<double>& chances, double least, int room) {
    if (!(least > 0 && least <= 1) || room < 0) throw std::runtime_error("drawn drafts: a least chance in (0, 1], room for 0 drafts or more");
    std::vector<double> reach;
    double p = 1;
    for (double c : chances) {
        if (!(c >= 0 && c <= 1)) throw std::runtime_error("drawn drafts: a chance that is none");
        if ((int) reach.size() == room || (p *= c) < least) break;
        reach.push_back(p);
    }
    return reach;
}

// how many drafts such a block is expected to keep when only its first chance is known: the later ones are taken to be like it
inline double drawn_expected(double first, double least, int room) { return first <= 0 ? 0 : [&] { double n = 0; for (double p : drawn_reach(std::vector<double>((size_t) std::max(0, room), first), least, room)) n += p; return n; }(); }

}  // namespace fnx
