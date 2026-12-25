// Every kernel on its card before the first wait for another card. Each source file with kernels is a code module, which CUDA
// loads with the first launch out of it, and that launch then holds the host until the card is idle. A card that waits for
// another one's words is not idle before this host has launched there too, so the two can wait for each other for good, with
// no kernel running, no error and no time limit (cuStreamWaitValue32 has none): docs/verification.md, "A start that hung".
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <initializer_list>
#include <map>
#include <mutex>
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

// Kernels of an optional path, identified by the same host stub the runtime registers.
inline std::map<const void*, bool (*)()>& optional_kernels() {
    static std::map<const void*, bool (*)()> v;
    return v;
}
struct OptionalKernels {
    OptionalKernels(bool (*enabled)(), std::initializer_list<const void*> kernels) {
        for (const void* k : kernels) optional_kernels().emplace(k, enabled);
    }
};

// The kernels of the whole program, as each source file's module names them to the CUDA runtime before main(): the linker hands those calls to modules.cpp (Makefile, HEARS_KERNELS). So this
// does not rest on what a source file says of itself
struct ProgramKernel {
    const void *module, *host;   // host: its address, as code_modules() has it
    const char* name;            // as the compiler writes it
};
inline std::vector<ProgramKernel>& program_kernels() {
    static std::vector<ProgramKernel> v;
    return v;
}
// of each module that has none of its kernels among `known` (code_modules(): its source file has no FNX_CODE_MODULE) the first kernel: load_modules() cannot know of it, and its kernels are
// loaded in service, each at its first launch
inline std::vector<std::string> left_out(const std::vector<ProgramKernel>& all, const std::vector<const void*>& known) {
    std::map<const void*, const char*> first;   // null: it is among them
    std::vector<const void*> order;
    for (const ProgramKernel& k : all) {
        const auto [at, fresh] = first.try_emplace(k.module, k.name);
        if (fresh) order.push_back(k.module);
        if (std::find(known.begin(), known.end(), k.host) != known.end()) at->second = nullptr;
    }
    std::vector<std::string> out;
    for (const void* m : order)
        if (first[m]) out.push_back(first[m]);
    return out;
}
// What loading the kernels took of each card's memory, the first time in this process and for good: an engine that is made after another one finds them there, and they are as much a part of
// its reserve as of the first one's
class ModulesTook {
public:
    void first(int card, size_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        took_.try_emplace(card, bytes);
    }
    size_t of(int card) const {
        std::lock_guard<std::mutex> lk(mu_);
        const auto at = took_.find(card);
        return at == took_.end() ? 0 : at->second;
    }

private:
    mutable std::mutex mu_;
    std::map<int, size_t> took_;
};
inline ModulesTook modules_took;
// what is left of memory kept for whatever is loaded and allocated later, once the kernels that were a part of that have taken `took` of the card
inline size_t reserve_after(size_t reserve, size_t took) { return reserve > took ? reserve - took : 0; }

// Kernels on the current card, and how many there are. With all=false, count the engine's enabled paths.
struct KernelsHere {
    int on = 0, of = 0;
};
KernelsHere kernels_here(bool all = true);
// all of them onto the current card, those out of a module already on it too, and looked at then: how many. What they take is in modules_took
int load_modules(bool all = true);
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
