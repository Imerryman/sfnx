// ds41 WP6b: one NUMA arena and pool, with every stage's mailbox on one service.
#pragma once
#include "ds41_runtime.hpp"
#include "ds41_pool_option.hpp"
#include "ds41_kernels.hpp"
namespace fnx { struct CardBuf; }
namespace fnx::ds41 {
struct CpuTier;
struct PoolPhaseSnapshot;
struct RouteSnapshot;
RouteSnapshot pool_route_snapshot(const Runtime&);
std::vector<ExpertId> pool_rank(const Plan&);
std::shared_ptr<CpuTier> pool_load(Runtime&, const Gguf&, bool pack8);
size_t pool_mailbox_bytes(const Runtime&);
void pool_attach(CardBuf&);
Publish pool_publish(CardBuf&, int layer);
void pool_record(CardBuf&, int layer, int rows);
// Waits for the CPU's answer and adds it to the card's experts: on the stage's lead, before the ring sum, or with
// FNX_DS41_SUM_FIRST on every card of the stage, after it.
void pool_wait(CardBuf&, int layer, int rows);
void pool_tick(Runtime&);
void pool_restart(Runtime&);
std::string pool_stats(Runtime&, bool since_last);
// FNX_DS41_ROUTE_LOG=FILE: a finished window's picks by layer and expert, one line a window (the device counters' growth
// since the last one: with two windows in flight a line can hold some of the next window's first-stage picks). For
// replaying residency policies offline; it reads the counters back and is not for timed runs.
void pool_route_log(Runtime&, int rows, bool prompt);
PoolPhaseSnapshot pool_phase_snapshot(Runtime&);
// FNX_DS41_ADAPT=1 (ds41_adapt.hpp). A Model loaded with it follows the traffic in every Engine made while the setting is
// 1, and keeps the placement it has reached in one made while it is 0. No-ops for a Model loaded without it.
void adapt_load(Runtime&);                                    // the cards' free slots, after the experts are in planes
void adapt_flip(Runtime&, int stage, unsigned ticket);        // before the stage's part of a window, on the engine's thread
void adapt_heat(CardBuf&, int slot);                          // in a card's part, after its graph: the picks so far to the host
void adapt_settled(Runtime&, int slot, int rows);
void adapt_decide(Runtime&, unsigned launched, unsigned oldest);
}
