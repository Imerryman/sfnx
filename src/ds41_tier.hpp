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
std::shared_ptr<CpuTier> pool_load(Runtime&, const Gguf&, bool pack8, bool trace_cold_rows);
size_t pool_mailbox_bytes(const Runtime&);
void pool_attach(CardBuf&);
Publish pool_publish(CardBuf&, int layer);
void pool_record(CardBuf&, int layer, int rows);
void pool_wait(CardBuf&, int layer, int rows);
void pool_tick(Runtime&);
void pool_restart(Runtime&);
std::string pool_stats(Runtime&, bool since_last);
PoolPhaseSnapshot pool_phase_snapshot(Runtime&);
}
