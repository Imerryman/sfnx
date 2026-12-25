#include "modules.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <string>

// what nvcc puts into every source file with kernels calls this for each of them (crt/host_runtime.h), before main(). The linker sends those calls here and gives the runtime's own the
// other name (--wrap)
extern "C" void __real___cudaRegisterFunction(void**, const char*, char*, const char*, int, void*, void*, void*, void*, int*);
extern "C" void __wrap___cudaRegisterFunction(void** module, const char* host, char* fun, const char* name, int threads, void* tid, void* bid, void* block, void* grid, int* w) {
    fnx::program_kernels().push_back({module, host, name});
    __real___cudaRegisterFunction(module, host, fun, name, threads, tid, bid, block, grid, w);
}

namespace fnx {

namespace {
void cu(CUresult r, const char* what) {
    const char* s = nullptr;
    if (r != CUDA_SUCCESS) throw std::runtime_error(std::string("load_modules: ") + what + ": " + (cuGetErrorString(r, &s) == CUDA_SUCCESS && s ? s : "?"));
}
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("load_modules: ") + what + ": " + cudaGetErrorString(e));
}
template <class F> void each_kernel(F f) {
    for (const void* kernel : code_modules()) {
        cudaFunction_t one = nullptr;
        ck(cudaGetFuncBySymbol(&one, kernel), "a kernel");
        CUmodule m = nullptr;
        cu(cuFuncGetModule(&m, (CUfunction) one), "its module");
        unsigned n = 0;
        cu(cuModuleGetFunctionCount(&n, m), "how many functions");
        std::vector<CUfunction> all(n);
        cu(cuModuleEnumerateFunctions(all.data(), n, m), "its functions");
        for (CUfunction g : all) f(g);
    }
}
}  // namespace

KernelsHere kernels_here() {
    KernelsHere k;
    each_kernel([&](CUfunction g) {
        CUfunctionLoadingState s = CU_FUNCTION_LOADING_STATE_UNLOADED;
        cu(cuFuncIsLoaded(&s, g), "whether it is loaded");
        k.on += s == CU_FUNCTION_LOADING_STATE_LOADED, ++k.of;
    });
    return k;
}

int load_modules() {
    int card = 0;
    size_t before = 0, after = 0, total = 0;
    ck(cudaGetDevice(&card), "the card");
    ck(cudaMemGetInfo(&before, &total), "its memory");
    each_kernel([](CUfunction g) { cu(cuFuncLoad(g), "loading one"); });
    ck(cudaMemGetInfo(&after, &total), "its memory");
    modules_took.first(card, before > after ? before - after : 0);
    const KernelsHere k = kernels_here();
    if (k.on != k.of || !k.of) throw std::runtime_error("load_modules: " + std::to_string(k.on) + " of " + std::to_string(k.of) + " kernels are on card " + std::to_string(card));
    modules_on |= 1ull << card;
    return k.of;
}

}  // namespace fnx
