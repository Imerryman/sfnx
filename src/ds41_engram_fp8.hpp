// DeepSeek's two publisher Engram tables, with separately stored scales.
#pragma once

#include "ds41_model.hpp"

#include <array>
#include <memory>
#include <string>
#include <string_view>

namespace fnx::ds41 {

constexpr int EG_SCALE_BLOCK = 32, EG_SCALE_COLS = EG_DIM / EG_SCALE_BLOCK;
constexpr std::array<int64_t, EG_LAYERS> EG_FP8_ROWS = {384006168, 384016682};
constexpr uint64_t EG_FP8_MAP_HASH = 0x4d3ea022d7c72bd6ull;

bool engram_index_path(std::string_view path);
float engram_fp8_value(uint8_t weight, uint8_t scale);

struct Fp8EngramRow {
    const uint8_t* weight;
    const uint8_t* scale;
    void decode(float* out) const;
};

class Fp8Engram {
public:
    explicit Fp8Engram(const std::string& index, std::array<int64_t, EG_LAYERS> rows = EG_FP8_ROWS);
    Fp8EngramRow row(int layer, int64_t index) const;
    const std::array<int64_t, EG_LAYERS>& rows() const { return rows_; }
    size_t bytes() const;
    size_t advise_random() const;

private:
    struct Shard;
    std::array<std::shared_ptr<const Shard>, EG_LAYERS> shards_;
    std::array<int64_t, EG_LAYERS> rows_;
};

// Compare the reference sidecar against the core GGUF's metadata or its layout dump.
void check_engram_meta(const std::string& path, const Layout& core);

}  // namespace fnx::ds41
