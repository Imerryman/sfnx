#include "modules.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <string>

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
    each_kernel([](CUfunction g) { cu(cuFuncLoad(g), "loading one"); });
    int card = 0;
    ck(cudaGetDevice(&card), "the card");
    const KernelsHere k = kernels_here();
    if (k.on != k.of || !k.of) throw std::runtime_error("load_modules: " + std::to_string(k.on) + " of " + std::to_string(k.of) + " kernels are on card " + std::to_string(card));
    modules_on |= 1ull << card;
    return k.of;
}

}  // namespace fnx
