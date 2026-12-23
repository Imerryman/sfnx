#include "modules.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <stdexcept>
#include <string>

namespace fnx {

namespace {
std::atomic<unsigned long long> done{0};   // a bit for each card
}
bool modules_loaded(int card) { return done >> card & 1; }

void load_modules() {
    auto cu = [](CUresult r, const char* what) {
        const char* s = nullptr;
        if (r != CUDA_SUCCESS) throw std::runtime_error(std::string("load_modules: ") + what + ": " + (cuGetErrorString(r, &s) == CUDA_SUCCESS && s ? s : "?"));
    };
    for (const void* kernel : code_modules()) {
        cudaFunction_t f = nullptr;
        if (const cudaError_t e = cudaGetFuncBySymbol(&f, kernel); e != cudaSuccess)
            throw std::runtime_error(std::string("load_modules: ") + cudaGetErrorString(e));
        CUmodule m = nullptr;
        cu(cuFuncGetModule(&m, (CUfunction) f), "its module");
        unsigned n = 0;
        cu(cuModuleGetFunctionCount(&n, m), "how many functions");
        std::vector<CUfunction> all(n);
        cu(cuModuleEnumerateFunctions(all.data(), n, m), "its functions");
        for (CUfunction g : all) cu(cuFuncLoad(g), "loading one");
    }
    int card = 0;
    if (const cudaError_t e = cudaGetDevice(&card); e != cudaSuccess) throw std::runtime_error(std::string("load_modules: ") + cudaGetErrorString(e));
    done |= 1ull << card;
}

}  // namespace fnx
