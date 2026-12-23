// ds41 WP6b: one NUMA arena and pool, with every stage's mailbox on one service.
#pragma once
#include "ds41_runtime.hpp"
#include "ds41_busy_clock.hpp"
#include "ds41_pool_option.hpp"
#include "ds41_kernels.hpp"
#include <array>
namespace fnx { struct CardBuf; }
namespace fnx::cpu {
class NumaArena;
struct Batch;
}
namespace fnx::ds41 {
struct CpuTier;
struct PoolPhaseSnapshot;
struct RouteSnapshot;
RouteSnapshot pool_route_snapshot(const Runtime&);
std::vector<ExpertId> pool_rank(const Plan&);
std::shared_ptr<CpuTier> pool_load(Runtime&, const Gguf&, bool pack8);
size_t pool_mailbox_bytes(const Runtime&);
size_t pool_locked_bytes(const Runtime&);   // of the cold experts' RAM, page-locked for the cards (FNX_DS41_PIN)
void pool_attach(CardBuf&);
Publish pool_publish(CardBuf&, int layer);
void pool_record(CardBuf&, int layer, int rows);
// Waits for the CPU's answer and adds it to the card's experts: on the stage's lead, before the ring sum, or with
// FNX_DS41_SUM_FIRST on every card of the stage, after it.
void pool_wait(CardBuf&, int layer, int rows, int first = 0, int columns = 0);   // columns: of the CPU's part only those from first on
// The pool without a mailbox, for a prompt read in bulk (ds41_bulk.cu): its caller has the picks on the host and deals them out itself.
struct PoolDirect {
    const cpu::NumaArena* arena = nullptr;
    int batches = 1, rows = 0;   // a run's at most
    bool pinned = false;         // the experts in RAM are page-locked: the cards copy them from where they are
};
PoolDirect pool_direct(Runtime&);
bool pool_has(Runtime&, int layer, int expert);              // in VRAM
void pool_run(Runtime&, const cpu::Batch*, int n);           // when the windows' requests leave the pool free
BusyCounts pool_busy(Runtime&);                              // so far; no window in flight
void pool_tick(Runtime&);
void pool_restart(Runtime&);
std::string pool_stats(Runtime&, bool since_last);
// FNX_DS41_ROUTE_LOG=FILE: a finished window's picks by layer and expert, one line a window (the device counters' growth
// since the last one: with two windows in flight a line can hold some of the next window's first-stage picks). For
// replaying residency policies offline; it reads the counters back and is not for timed runs.
void pool_route_log(Runtime&, int rows, bool prompt);
PoolPhaseSnapshot pool_phase_snapshot(Runtime&);
// FNX_DS41_REQUEST_LOG=FILE (read when an Engine is made): "W tag position P|V tokens..." as a window's first stage is
// launched and "R tag layer expert:rows..." (a bit a row) as the CPU gets each layer's cold experts. For scoring ways to
// guess them; not for timed runs. FNX_DS41_WARM=K, also an Engine's: ds41_guess.hpp's guesses use the tokens too.
// FNX_DS41_HINT=1 or 2, an Engine's (2: with the rows rescaled by the two layers' norms): beside layer l's experts the stage's lead
// runs layer l + 1's router over layer l's rows (route_hint), and FNX_DS41_WARM's guesses are its picks first. With WARM=0 the hints
// are only scored: pool_stats says how many of the experts named were asked for.
void pool_hint(CardBuf&, int layer, int rows);
void pool_window(Runtime&, const int* ctl, const std::vector<int>& tokens, bool prompt);   // before its first stage's part
// FNX_DS41_ADAPT=1 (ds41_adapt.hpp). A Model loaded with it follows the traffic in every Engine made while the setting is
// 1, and keeps the placement it has reached in one made while it is 0. No-ops for a Model loaded without it.
void adapt_load(Runtime&);                                    // the cards' free slots, after the experts are in planes
void adapt_flip(Runtime&, int stage, unsigned ticket);        // before the stage's part of a window, on the engine's thread: both of the next two
// The swaps that take place before the stage's part of window `ticket`, windows in their order, on the engine's thread; and the cards' tables taking
// them, by whoever launches that part, in front of it.
struct ExpertSwap { int layer, in, out, slot; };
std::vector<ExpertSwap> adapt_due(Runtime&, int stage, unsigned ticket);
void adapt_apply(Runtime&, int stage, unsigned ticket, const std::vector<ExpertSwap>&);
// FNX_DS41_ADAPT_IDLE=2: the copies wait for a pause of their stage. adapt_pause sends the next swap's there, and says whether to ask again soon;
// adapt_beside, behind the stage's part of window `ticket`, those that the next window needs and no pause came for.
bool adapt_in_pauses(const Runtime&);
bool adapt_pause(Runtime&, int stage);
void adapt_beside(Runtime&, int stage, unsigned ticket);
void adapt_heat(CardBuf&, int slot);                          // in a card's part, after its graph: the picks so far to the host
void adapt_settled(Runtime&, int slot);
void adapt_reset(Runtime&);                                   // FNX_DS41_ADAPT_RESET=1, as an Engine is made: the placement of the load
// As window `launched` has been launched (slot: its), and as the last stage's part of `oldest` has been queued (settling; slot: its)
void adapt_decide(Runtime&, unsigned launched, unsigned oldest, int slot, bool settling);
void adapt_read(Runtime&, const uint32_t* picks);              // a prompt read in bulk, no window in flight: its picks [NL * NEXP]
void adapt_hold(Runtime&, bool on);                            // the placement stays, whatever is asked for; swaps under way still end
// Experts that have changed places since the load, by stage; those of them a window had to wait for; those whose copies found a pause (FNX_DS41_ADAPT_IDLE=2),
// by stage.
std::array<uint64_t, 5> adapt_moves(const Runtime&);
}
