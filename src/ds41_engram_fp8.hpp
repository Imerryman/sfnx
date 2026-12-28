// DeepSeek's two publisher Engram tables, with separately stored scales.
#pragma once

#include "ds41_model.hpp"

#include <array>
#include <memory>
#include <string>

namespace fnx::ds41 {

constexpr int EG_SCALE_BLOCK = 32, EG_SCALE_COLS = EG_DIM / EG_SCALE_BLOCK;
constexpr std::array<int64_t, EG_LAYERS> EG_FP8_ROWS = {384006168, 384016682};
constexpr uint64_t EG_FP8_MAP_HASH = 0x4d3ea022d7c72bd6ull;
constexpr char EG_MAP_KEY[] = "deepseek41.engram.token_map";

struct Fp8EngramRow {
    const uint8_t* weight;
    const uint8_t* scale;
    int layer;
    int64_t index;
    void decode(float* out) const;
};

struct Fp8ScanError {
    int layer;
    int64_t row;
    int column;  // -1 when both planes of the row are all zero bytes
    const char* reason;
};

struct Fp8ScanResult {
    uint64_t invalid_rows = 0;
    uint64_t zero_rows = 0;
};

class Fp8Engram {
public:
    explicit Fp8Engram(const std::string& index, std::array<int64_t, EG_LAYERS> rows = EG_FP8_ROWS);
    Fp8EngramRow row(int layer, int64_t index) const;
    const std::array<int64_t, EG_LAYERS>& rows() const { return rows_; }
    size_t bytes() const;
    size_t advise_random() const;
    // Counts invalid and all-zero rows, reporting the first 20 locations of each.
    Fp8ScanResult scan(const std::function<void(int layer, int64_t rows_done, int64_t rows_total)>& progress,
                       const std::function<void(const Fp8ScanError&)>& report) const;

private:
    struct Shard;
    std::array<std::shared_ptr<const Shard>, EG_LAYERS> shards_;
    std::array<int64_t, EG_LAYERS> rows_;
};

// Compare the reference sidecar against the core GGUF's metadata or its layout dump.
void check_engram_meta(const std::string& path, const Layout& core);

}  // namespace fnx::ds41
