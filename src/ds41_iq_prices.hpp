// What a cold expert in i-quants costs the CPU pool in a prompt's chunk, for the choice between copying it to the cards and computing it (bulk_split): its read from
// RAM at least, else its kernels' time, which is so much to unpack it and so much for every row that asked for it. A layer of MXFP4 keeps bulk_prices' own.
// The choice is made by these constants and by counts, never by how fast anything ran: a prompt read twice must leave the same bits.
#pragma once

#include "ds41_bulk_plan.hpp"
#include "numa_arena.hpp"

namespace fnx::ds41 {

// A pair of kinds on the pool itself, us: for an expert, and more for each of its rows. bin/cpu_pool_bench --kinds all on the two E5-2697 v4 that this engine is tuned
// for, 24 December 2026, 17 threads a part, weights out of RAM, four experts a call: lines through 1, 2, 4 and 8 rows, off by 7% at most. A chunk's calls (80 experts
// with 3 or 10 rows each on the mean, tried with the two commonest pairs) come out within 1% of them. UD-Q2_K_XL's seven pairs
struct PoolPrice { iq::Kind gu, dn; double each, row; };
constexpr PoolPrice POOL_PRICES[] = {
    {iq::Kind::IQ2_XS, iq::Kind::MXFP4, 88, 24.4},
    {iq::Kind::IQ2_XXS, iq::Kind::IQ2_XXS, 83, 25.9},
    {iq::Kind::IQ2_XXS, iq::Kind::IQ3_XXS, 95, 27.0},
    {iq::Kind::IQ2_S, iq::Kind::MXFP4, 93, 24.0},
    {iq::Kind::IQ2_S, iq::Kind::IQ3_S, 106, 27.6},
    {iq::Kind::IQ3_XXS, iq::Kind::IQ3_S, 131, 24.9},
    {iq::Kind::IQ3_XXS, iq::Kind::IQ3_XXS, 126, 25.7},
};
// Any other pair by its kernels' cycles
struct StepCycles {
    double first, row;   // of one thread for a step of eight rows of weights by 32 values: to unpack it, and for each row of activations
};
// Lines through what bin/cpu_iq_test --speed gave for 4 and for 32 rows, weights in the caches, on the E5-2697 v4 this engine is tuned for; gate and up, then
// down. (Of the kernels' first version, 2026-12-23; the last one's are up to 18 lower)
constexpr StepCycles step_cycles(iq::Kind k, bool down) {
    switch (k) {
        case iq::Kind::IQ2_XXS: return down ? StepCycles{56, 11.5} : StepCycles{55, 13};
        case iq::Kind::IQ2_XS: return down ? StepCycles{54, 12} : StepCycles{58, 14};
        case iq::Kind::IQ2_S: return down ? StepCycles{54, 12} : StepCycles{60, 13};
        case iq::Kind::IQ3_XXS: return down ? StepCycles{76, 11.5} : StepCycles{78, 13};
        case iq::Kind::IQ3_S: return down ? StepCycles{82, 9.5} : StepCycles{72, 12};
        case iq::Kind::MXFP4: break;
    }
    return {15, 14};
}
// c: bulk_prices'; bytes: a whole expert's
inline BulkCost iq_prices(BulkCost c, const cpu::LayerKinds& k, size_t bytes) {
    if (k.mx()) return c;
    constexpr double RAM = 133e3;                   // bytes a us, all channels
    constexpr double CYCLES = 34 * 2.7e3, POOL = 1.2;   // a us on the pool's 34 threads, and what a call of the pool takes beside its kernels
    constexpr double us = double(N) * FF / iq::BLOCK / CYCLES * POOL;   // a cycle a step, over one matrix
    c.least_us = double(bytes) / RAM;
    if (k.vtq()) {
        // Early VTQ pool, four experts a call, 17 threads on each of two nodes.
        static constexpr std::array<double, 4> VTQ_US = {465, 524, 673, 963};
        c.measured_us = &VTQ_US;
        return c;
    }
    for (const PoolPrice& m : POOL_PRICES)
        if (m.gu == k.gu && m.dn == k.dn) return c.each_us = m.each, c.row_us = m.row, c;
    const StepCycles gu = step_cycles(k.gu, false), dn = step_cycles(k.dn, true);
    c.each_us = us * (2 * gu.first + dn.first), c.row_us = us * (2 * gu.row + dn.row);
    return c;
}

}  // namespace fnx::ds41
