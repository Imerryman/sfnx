// Every kernel on its card before the first wait for another card. Each source file with kernels is a code module, which CUDA
// loads with the first launch out of it, and that launch then holds the host until the card is idle. A card that waits for
// another one's words is not idle before this host has launched there too, so the two can wait for each other for good, with
// no kernel running, no error and no time limit (cuStreamWaitValue32 has none): docs/verification.md, "A start that hung".
#pragma once

#include <atomic>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {

// one kernel of each module in the program, in no order that means anything
inline std::vector<const void*>& code_modules() {
    static std::vector<const void*> v;
    return v;
}
struct CodeModule {
    explicit CodeModule(const void* kernel) { code_modules().push_back(kernel); }
};

// the kernels of all of them that are on the current card, and how many there are
struct KernelsHere {
    int on = 0, of = 0;
};
KernelsHere kernels_here();
// all of them onto the current card, those out of a module already on it too, and looked at then: how many
int load_modules();
// the cards that has been done for, a bit each (a test takes one out)
inline std::atomic<unsigned long long> modules_on{0};
// before the streams of these cards wait for each other: refused, nothing launched yet, when it has not been done for one of them
inline void require_modules(const std::vector<int>& cards) {
    for (int c : cards)
        if (!(modules_on >> c & 1)) throw std::logic_error("card " + std::to_string(c) + " has not loaded its kernels ahead (load_modules)");
}

}  // namespace fnx

// at the end of a source file with kernels, its own or an included header's, outside any namespace: its module among
// code_modules(). CI counts the modules of a finished program and compares (.github/workflows/ci.yml)
#define FNX_CODE_MODULE \
    namespace {         \
    __global__ void k_here() {} \
    const fnx::CodeModule code_module_here{(const void*) k_here}; \
    }
