// FNX_DS41_COLD=copy: the experts a card's router asked for and RAM has to give, list[0] of them, a layer's number * NEXP + the expert's each.
#pragma once
#include "ds41_model.hpp"
#include "model.hpp"
#include <atomic>

namespace fnx::ds41 {
// What is wrong with a list, or null. entries: how many the card's part of the ring holds.
inline const char* copy_list_fault(const int* list, int layer, int entries) {
    const int n = list[0];
    if (n < 0 || n > MAXT * TOPK) return "a card's list of experts to copy has a length that no window has";
    if (n > entries) return "a card asked for more experts than its part of the copy ring holds (FNX_DS41_SLAB_MIB)";
    for (int i = 1; i <= n; ++i)
        if (list[i] < layer * NEXP || list[i] >= (layer + 1) * NEXP) return "a card's list of experts to copy names one of another layer";
    return nullptr;
}
// The same where the host finds it: a list with a fault becomes an empty one, whose length goes back to the card before it copies (or it would copy by the bad one).
inline const char* take_copy_list(int* list, int layer, int entries) {
    const char* fault = copy_list_fault(list, layer, entries);
    if (fault) list[0] = 0;
    return fault;
}
// The first such fault of this process. Whoever finds it is a host step among the cards' work and may not throw: the window it belongs to fails at its end.
inline std::atomic<const char*> copy_fault{nullptr};
}  // namespace fnx::ds41
