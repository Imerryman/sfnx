// Mistral 5 Nano's CPU expert tier (make FNX_MODEL=nano, FNX_CPU_POOL=1; src/nano_tier.cu). With FNX_EXPERT_RAM_GIB set,
// the routed experts placed in RAM are computed by the CPU pool where they sit (src/cpu_pool.hpp over a block-major
// NUMA arena, src/numa_arena.hpp), instead of being copied into a VRAM slot on a miss:
//   - load: placement by smoothed decode share per byte (src/expert_tier.hpp); the residents in VRAM slots on every card
//     (src/model.cpp), the cold ones in the arena only (no per-card host copies);
//   - each window, each MoE block: card 0 publishes the window's cold experts (one entry a distinct expert with every row
//     that picked it, lanes and draft rows alike) and their q8_1 latent rows to a host-mapped mailbox, or answers the call
//     itself; every card's VRAM experts skip the cold picks; before the block's sum card 0 waits for the answer and adds
//     the CPU's part (src/tier_kernels.cuh); a block with no cold pick never waits;
//   - between windows: heat admission swaps a hot cold expert in for the layer's coldest resident, its copies on a copy
//     stream off the critical path, the tables flipped before the next launch (graphs read tables, nothing recaptured);
//   - prompts read through windows (the prompt path's chunks would read cold experts in place from per-card host copies,
//     which the tier does not keep: piece streaming from the arena is the ds41 prompt path's, WP10).
// Off by default: without FNX_CPU_POOL=1 nothing here runs and Nano's copy-on-miss cache is as it was.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fnx {

class Gguf;
struct Tensor;
struct Model;
struct CardBuf;
struct NanoTier;
namespace cpu {
class NumaArena;
}

// FNX_CPU_POOL: 1 turns the tier on, 0 or unset leaves it off (anything else throws). Read at each call
bool cpu_tier_on();
// FNX_TIER_INFLIGHT (default 8): admission's swaps at once, and so the spare VRAM slots each card keeps for them
int tier_spares();
// expert e's card slice (up rows [ff0, ff1), down's 32-value blocks [ff0 / 32, ff1 / 32) of every row) from its GGUF
// tensors (MXFP4, Nano's shapes) into dst: [up rows | down rows of the card's blocks], an ExpertCache slot's layout
void tier_card_slice(const Tensor& up, const Tensor& down, int e, int ff0, int ff1, uint8_t* dst);
// the arena of the cold experts (resident[l][e] == 0 in MoE blocks), filled from the GGUF's mapping: one part a NUMA node
// the process may run on and take memory from (FNX_CPU_POOL_NODES=a,b,..: these), each part its FF blocks of every cold
// expert; its slot table set
std::shared_ptr<cpu::NumaArena> tier_arena(const Gguf& g, const std::vector<std::vector<char>>& resident);

// the engine's side (nano_engine.cu calls these; each card's CardBuf::tier is set by tier_make)
std::shared_ptr<NanoTier> tier_make(Model& m, const std::vector<CardBuf*>& cards);
void tier_publish(CardBuf& b, int l, int T);   // in routed_partial, after the latent's q8_1 rows (card 0 publishes)
void tier_wait(CardBuf& b, int l, int T);      // in the block, before its sum (card 0 adds the CPU's part)
void tier_tick(NanoTier& t);                   // between windows (Engine::arena_churn): heat, swaps, table flips
void tier_restart(NanoTier& t);                // the ring tags start again (all cards idle): a zeroed mailbox, a new service
std::string tier_stats(NanoTier& t, bool since_last);   // the stats line (Engine::tier_line)

}  // namespace fnx
