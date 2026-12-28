// How an expert's matrix lies when a bulk read's kernels take it (ds41_bulk_kernels.hpp), and which kernels may. Without CUDA, so that ds41_contract_test holds it on every machine.
#pragma once
#include "iq_units.hpp"

#include <stdexcept>
#include <string>

namespace fnx::ds41::bulk {
enum class ExpertForm {
    PLANES,        // in VRAM, codes then scales (FNX_DS41_MX_SPLIT=1)
    BLOCKS,        // in VRAM, the GGUF's 17-byte blocks
    PACKED_ROWS,   // gate and up as the CPU's arena packs them, eight rows a group, straight from RAM
    PACKED_COLS,   // and down: a run of 5,120 rows for every 32 columns
    IQ_ROWS,       // an i-quant's gate and up (src/iq_units.hpp), its units one after another, in VRAM as in RAM
    IQ_COLS,       // and down: its units, the D-blocks that its FF blocks touch behind them
    VTQ_ROWS,      // VTQ gate and up tiles (src/vtq_units.hpp)
    VTQ_COLS,      // VTQ down's complete disk blocks intersecting the logical FF slice
};
// The kernels for jobs of few rows (ds41_moe_short.cuh, FNX_DS41_SHORT_JOBS) read MXFP4 alone. An i-quant's bytes would come out of them as numbers, wrong ones, and nothing would say so. So their
// launch has no other way to a kernel than through here, and anything else throws. The first guard is bulk_by_size (ds41_bulk_plan.hpp), which leaves such a layer's jobs in one launch
enum class ShortForm { PLANES, PACKED_ROWS, PACKED_COLS };
inline ShortForm short_form(ExpertForm form, iq::Kind kind) {
    if (kind == iq::Kind::MXFP4) switch (form) {
        case ExpertForm::PLANES: return ShortForm::PLANES;
        case ExpertForm::PACKED_ROWS: return ShortForm::PACKED_ROWS;
        case ExpertForm::PACKED_COLS: return ShortForm::PACKED_COLS;
        case ExpertForm::VTQ_ROWS: case ExpertForm::VTQ_COLS:
            throw std::logic_error("ds41 short jobs: VTQ_T2P5 requires its own bulk kernels");
        case ExpertForm::BLOCKS: case ExpertForm::IQ_ROWS: case ExpertForm::IQ_COLS: break;
    }
    throw std::logic_error("ds41 short jobs (FNX_DS41_SHORT_JOBS): their kernels read MXFP4 in planes or packed, not " + std::string(iq::name(kind)) + " in form " + std::to_string(int(form)));
}
}  // namespace fnx::ds41::bulk
