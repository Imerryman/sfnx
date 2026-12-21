# DS41 expert admission timing and warmup

The six-card SFNX capture measured 4.6 tokens/s for the first coding request and 27.0 tokens/s for a different feedback request. The reported Maya rate of 70 tokens/s came from four cards. These observations leave prompt, prefix reuse, draft acceptance, expert placement and runtime configuration uncontrolled. They establish neither a throughput ceiling nor a scaling result.

The captured run logged 181 warmup swaps, 1,499 during the first request and 244 during feedback. The first request re-promoted 111 experts that synthetic warmup had demoted. An expert swap transfers 18,800,640 weight bytes in each direction across its stage's cards, in addition to assembly, arena writeback and table publication. Those counts point to substantial movement and recovery from synthetic placement. The captured promotions were largely distinct, so the counts alone give no evidence of repeated oscillation. Timing and throughput after the change require matched runs.

## Isolation

`Engine::warm_graphs()` pauses the DS41 pool's admission ticks across prefill, solo and batched warmup windows. A stream-ordered flag pauses only the heat update in each stage lead's route-record node, including nodes captured during warmup. The same nodes keep counting real heat when replayed after the flag clears. The pool still serves cold experts and reports hit and wait counters during warmup. The pause never consumes pending real picks, advances policy decay or rotation, or swaps weights. Both pending device heat and accumulated policy heat live with the Model, along with placement. Each Engine gets new stream flags and mailbox tags.

On exception, the warmup scope queues resumption on every lead stream so already submitted synthetic work stays behind the pause. A CUDA failure that prevents resumption leaves the current Engine's admission paused and reports the cleanup error. The next Engine has its own stream flags and inherits the Model's heat and placement. A CUDA context failure can also prevent normal engine recovery.

## Timing

Set `FNX_DS41_ADMISSION_TIMING=1` before loading a DS41 CPU-pool Model. Each existing pool summary can report up to four admission aggregates for `warmup`, `prefill`, `window` and the standalone diagnostic `prefix`. Request reports use deltas since the previous delta read, and lab totals use the lifetime of the loaded Model. Phase refers to the caller that pays for the tick. A tick may consume pending picks from earlier windows or requests. Warmup contributes skipped attempts. A staged request can pay for a tick only at a boundary with no tickets in flight. The hit and wait counters retain their existing meaning and include synthetic windows until the first delta read.

`tick_ms` covers elapsed host time inside active ticks. The parts cover the stream fence (`sync_ms`), heat readback, clear submission and aggregation (`readback_ms`), decay and selection (`policy_ms`), weight movement and reconstruction (`move_ms`), and pointer, slot and residency publication (`publish_ms`). `other_ms` accounts for the remainder, such as temporary buffer destruction. The parts sum to the total within printed rounding. The byte count covers the weight payload in each direction, excluding metadata and memory copies on the host. Timing uses a steady host clock and disjoint elapsed intervals. Per-layer CPU wait and GPU window timings are different measurements and can overlap other window work.

The shared window timer `last_ms` starts after the admission hook. The sum of reported `tick_ms` for a measured interval is the active admission time to add when comparing window timers to request wall time. Request wall also includes work such as admission bypasses, commits, sampling and output. The timing flag adds no per-window log output and reads no clocks when disabled. The pool's existing total swap count remains available, and individual promotions are no longer logged.

## Comparison and regression

Compare the same prompt and continuation, prefix state, draft mode, card/stage split, placement profile and generation settings across fresh starts of the reviewed base and this branch. A matched repeated request quantifies warm behavior. Record request and admission wall time, swaps, weight bytes, hit rate, accepted rows and the existing quality gates. Keep fast prefill disabled. `FNX_TIER_INFLIGHT=0` retains heat readback and policy bookkeeping while preventing swaps. `FNX_TIER_ADMIT=0` bypasses host ticks while retaining the real-request GPU record node. These init-time controls separate movement from bookkeeping. The default cap stays at eight.

The existing `tools/tier_test.cpp` admission and replay modes exercise host policy on the CPU. The one-card `tools/ds41_admission_graph_test.cu` regression uses the DS41 recording kernel and stream gate with no model file. It seeds pending real heat, re-creates the graph owner, captures during a pause, checks that both synthetic paths leave heat intact, then checks that replay on the same executable records real picks and crosses the promotion threshold. Compile it from the repo with the existing object rule, then link the two objects. Run the resulting program only inside the assigned GPU lease.

```sh
make -j2 ARCH=70 FNX_MODEL=ds41 FNX_NCARD=6 build/tool_ds41_admission_graph_test.o build/expert_tier.o
/usr/local/cuda/bin/nvcc -ccbin g++-14 -arch=sm_70 -o bin/ds41_admission_graph_test \
    build/tool_ds41_admission_graph_test.o build/expert_tier.o
bin/ds41_admission_graph_test
```
