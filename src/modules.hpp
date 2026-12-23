// Every kernel on its card before the first wait for another card. Each source file with kernels is a code module, which CUDA
// loads with the first launch out of it, and that launch then holds the host until the card is idle. A card that waits for
// another one's words is not idle before this host has launched there too, so the two can wait for each other for good, with
// no kernel running, no error and no time limit (cuStreamWaitValue32 has none): docs/verification.md, "A start that hung".
#pragma once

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

// all the kernels of all of them onto the current card, those out of a module already on it too
void load_modules();
// whether that has been done for a card: asked before its streams wait for another one
bool modules_loaded(int card);

}  // namespace fnx

// at the end of a source file with kernels, its own or an included header's, outside any namespace: its module among
// code_modules(). CI counts the modules of a finished program and compares (.github/workflows/ci.yml)
#define FNX_CODE_MODULE \
    namespace {         \
    __global__ void k_here() {} \
    const fnx::CodeModule code_module_here{(const void*) k_here}; \
    }
