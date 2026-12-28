// Check Nsight's library selection on a CPU-only runner with the R580
// user-mode library unpacked in a scratch directory. Expects no CUDA device.
#include <cstdio>
#include <dlfcn.h>

int main() {
    void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver) {
        std::fprintf(stderr, "libcuda: %s\n", dlerror());
        return 1;
    }
    const auto version = reinterpret_cast<int (*)(int*)>(dlsym(driver, "cuDriverGetVersion"));
    const auto initialize = reinterpret_cast<int (*)(unsigned)>(dlsym(driver, "cuInit"));
    if (!version || !initialize) return 1;
    int number = 0;
    const int version_result = version(&number);
    const int init_result = initialize(0);
    std::printf("cuDriverGetVersion=%d version=%d cuInit=%d\n", version_result, number, init_result);
    return 0;
}
