#pragma once

#include "ds41_migration.hpp"
#include <cuda_runtime.h>
#include <cstdio>

namespace fnx::ds41 {

struct MigrationCuda {
    static void check(cudaError_t result, const char* op) {
        if (result != cudaSuccess)
            throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(result));
    }
    static uint8_t* allocate(size_t bytes) {
        void* host = nullptr;
        check(cudaHostAlloc(&host, bytes, cudaHostAllocPortable), "ds41 migration pinned staging allocation");
        return static_cast<uint8_t*>(host);
    }
    static void release(uint8_t* host) noexcept {
        const auto result = cudaFreeHost(host);
        if (result != cudaSuccess)
            std::fprintf(stderr, "ds41 migration pinned staging release: %s\n", cudaGetErrorString(result));
    }

    void select(int device) { check(cudaSetDevice(device), "pool swap device"); }
    // With a pinned host endpoint, cudaMemcpy completes either direction before returning.
    void download(void* dst, const void* src, size_t bytes, const char* what) {
        check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), what);
    }
    void upload(void* dst, const void* src, size_t bytes, const char* what) {
        check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), what);
    }
};

}  // namespace fnx::ds41
