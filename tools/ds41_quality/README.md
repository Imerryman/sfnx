# DS4.1 matched quality client

Run the capture command inside the parent’s private loopback namespace after its
lease, fresh Model identity, root acknowledgement and native tape are ready.
The client uses the host monotonic clock, accepts only a numeric loopback HTTP
origin, and checks the exact SFNX Model ID, context and thinking-off support.
It makes no retries or lifecycle calls. All paths passed to `--out` must be new.
Health and model checks each have a five-second budget. Request budgets are
180 s per serial coding call, 240 s per parallel group, 95 s per cache or marker
call and 65 s for the disconnect. The absolute parent cutoff bounds every group.
The parent reserves time for fencing, native capture and closure outside these
budgets. A complete maximum-budget Maya serial measurement can take 2,710 s
including preflight. Split the workload only with an explicitly revised plan.

## Capture

Run from the checkout with Python 3.12 or newer. Set `QUALITY` to this directory,
`BASE_URL` to the private origin, `MODEL` to the expected model ID, `CONTEXT`
to the parent’s context pin, `DEADLINE_NS` to the parent’s absolute
`time.monotonic_ns()` cutoff and `OUT` to a private evidence directory on that
host. The parent starts, fences and retires each Model. Invoke one phase at a
time and fence its tape before proceeding.

```bash
capture() {
    phase="$1"
    shift
    python3 "$QUALITY/client.py" "$phase" --base-url "$BASE_URL" --model "$MODEL" \
        --context "$CONTEXT" --deadline-ns "$DEADLINE_NS" --out "$OUT/$phase" "$@"
}
capture maya-serial
capture interval-pair
capture lanes-1
capture lanes-2
capture lanes-4
capture lanes-6
```

The 15 serial calls use the five archived tasks in three rounds, with the same
code-only wrapper and new deterministic UUID hex nonces. Freeze the requests
for both engine adapters with the command below. Each call contains the exact
SFNX and Maya request JSON as separate files. When staging the Maya replay pass
the Maya Model ID to the freeze-only invocation and submit the
`maya-request.json` files serially with the approved Maya runner in its private
namespace. Freeze-only performs zero network I/O. The archived UUID bytes
weren’t retained. Prompt message hashes, cap and nonce match when using either
adapter. SFNX uses the pinned front’s `chat_template_kwargs.enable_thinking`,
`reasoning_effort`, and `strata_checkpoint` fields. Checkpoint creation is
enabled only on the seed and repeat. SFNX’s temperature 0, top_p 1 and seed 42
are explicit. The Maya adapter sends the archive’s keys and defaults.

```bash
python3 "$QUALITY/client.py" maya-serial --model "$MAYA_MODEL" \
    --freeze-only --out "$OUT/maya-frozen"
```

The interval pair changes just the output cap on the original R5 coding
request, and compares it with the Maya-style closed-interval task at cap 2048.
The original wording omits a public name. The original grader accepts
`merge_intervals`, `merge_half_open_intervals` or `merge`, requires a merge for
overlapping half-open intervals and keeps merely touching intervals separate.
The Maya task explicitly merges touching closed intervals. The same first Maya
interval request and cap are sent byte for byte to every lane in all four lane
counts. Use a parent-provided comparable admission/cache setup and record
actual native concurrency, exact residency, reuse, placement and speculation
for every arm. A client-reported concurrent group establishes concurrent HTTP
submission. Qualification of native multi-lane work requires the parent’s
batch-window proof.

Each phase saves its complete request plan first. Per-lane receipts include raw
SSE body bytes, stream line byte offsets and monotonic receive timestamps,
headers, HTTP status, finish, usage, frontend timings, cached counts, visible
text, separate reasoning, DONE and any error. DONE and HTTP end have separate
timestamps. Native times are supplied by the parent tape. A length result stays
separate from an incomplete or malformed capture. No fallback from missing
usage to SSE chunk count is used.

Maya-formula per-stream TPS is `(usage.completion_tokens - 1) /
(last_visible - first_visible)`. SFNX’s usage counts generated target IDs,
including EOS on the ordinary stop path. The timestamps cover visible content,
even if multiple IDs arrive in one SSE event or one ID contributes no visible
text. The figure is therefore a reproduction of the archived formula. The
common visible-span aggregate divides the sum of completion counts minus one
per lane by the span from the earliest first visible event to the latest last
visible event. The wall aggregate divides total completions by the span from
earliest submission to latest DONE. Jain fairness uses the individual
Maya-formula rates. The 15-call mean is an arithmetic mean of serial rates.
Record functional and native verdicts alongside these diagnostic rates before
using them to compare engines.

## Cache and recovery phases

Every arm begins on a parent-verified fresh Model with the same intended
profile, independently of the other arms. Use separate `OUT` directories.
A standalone cold cache control sends the substantial ledger request with
checkpoint creation off and requires actual zero reuse.

```bash
capture cache-cold
# Fresh Model for the cold marker arm.
capture marker-cold
# Fresh Model for the warm arm. Fence after each line.
capture cache-seed
capture cache-repeat
capture marker-warm
# Fresh Model and a fresh OUT for the cancel arm. Fence after each line.
capture cache-seed
capture cache-repeat
capture cancel
capture marker-after-cancel --seed-run "$OUT/cache-seed" \
    --repeat-run "$OUT/cache-repeat" --cancel-run "$OUT/cancel" \
    --native "$OUT/native.json" --oracle "$ORACLE" \
    --receipt "$OUT/collection.json" --lease "$ACTIVE_LEASE"
```

The seed and repeat request bodies are byte-identical. The sealed tokenizer
oracle has 1,486 input IDs and its second User boundary is at position 1,472.
The cache gate requires a checkpoint creation trace at that position, then a
reuse trace with the same checkpoint ID, position and original HTTP/native
owner, generation and slot. Seed and cold controls require observed zero reuse.
Exact retrieval text is checked independently on each call. A claim about
parking requires an observed parked-checkpoint reuse frame. The native command
must carry `ckpt=0` for calls that disable writes. Such calls can still read an
existing checkpoint or a live prefix.

The cancel phase closes on the first visible SSE event, reproducing the R5
trigger. Leased recovery requires a passing seed and repeat, with their fences
ordered before the cancel. The parent’s sealed pre-recovery collection covers
these three phases in the same epoch and canonical HTTP origin. The verifier
joins STOP or BSTOP, five observed target frames, DONE/BDONE and the drained
cancel fence to the same owner. The active receipt must name that fence as
its current drained phase. Immediately before sending recovery POST bytes,
the client checks the active receipt again and verifies the accepted TCP
socket belongs to the leased frontend PID. Before inspecting the TCP tuple,
it requires the POST worker and frontend to share the same Linux network
namespace. It checks the namespace again at authorization and verifies the
frontend and Model process start ticks against the lease. A shared Model alias and
context are insufficient to bind the destination.

The recovery marker is always the exact string `RECOVER-LIME-284`. Every
additional character fails the marker check. For the fallback, repeat the
corresponding fresh-Model sequences with `ledger-cold`, `ledger-warm` and
`ledger-after-cancel`. The verifier checks any observed positive warm reuse
against a source and shared prefix in the same arm. If lease qualification
is unavailable, the parent can explicitly collect a raw diagnostic with
`capture marker-after-cancel --raw-recovery` or the ledger equivalent.
This mode is recorded as `raw-diagnostic` in the capture plan and leaves
leased recovery unverified. The existing raw interval-pair and lanes-1
capture commands also remain available.

Use the exact sealed oracle shipped with the packet. To reproduce it, run the
pinned Python dependencies on CPU CI and a read-only checkout at
`184353bf63f5728b66dc9a2d4d824c15a34a5f25`. Its byte SHA-256 must be
`ec946ebddeaf0e92192fec94698e44a126757574d54a552c316dc4bf269f72bf`.

```bash
python3 "$QUALITY/oracle.py" --source "$PINNED_SOURCE" > "$ORACLE"
python3 "$QUALITY/evidence.py" "$OUT/cache-repeat" --native "$OUT/native.json" \
    --receipt "$OUT/collection.json" --oracle "$ORACLE" --seed-run "$OUT/cache-seed"
python3 "$QUALITY/evidence.py" "$OUT/marker-after-cancel" --native "$OUT/native.json" \
    --receipt "$OUT/collection.json" --oracle "$ORACLE" --seed-run "$OUT/cache-seed" \
    --repeat-run "$OUT/cache-repeat" --cancel-run "$OUT/cancel"
```

### Parent collection contract

The parent owns collection and issues the receipt after its successful drain.
Retain the raw collector tapes and join provenance. Populate the normalized
owner events from the collector’s observations. The tokenizer oracle is solely
the expected input. Reconstructing IDs from the client body leaves native
qualification **UNVERIFIED**. Retained diagnostic captures can be replayed and
functionally graded without native qualification.

**Collection receipt** (`--receipt`) has `schema: 2`, `status: "PASS"`,
`purpose: "parent-collection"`, `lease`, `collected_ns`, the byte
`sidecar_sha256`, `tapes`, `captures` and, for cache/recovery, `fresh`.

- `lease` contains `lease_id`, `epoch`, `model`, `context`, `boot_id`,
  `model_pid` and `profile_sha256`. The Model epoch identifies one process
  lifetime. Use Linux’s boot ID for the monotonic clock domain.
- `tapes` maps `commands`, `ipc`, `events` and, when applicable,
  `checkpoint` and `batch` to objects containing their relative `path` and
  byte `sha256`. Commands hold the original GEN/BGEN and STOP/BSTOP lines.
  IPC holds the original native output frames. All tape files stay under the
  receipt directory.
- `captures` maps scenario names to `plan_sha256`, `summary_sha256` and
  `lanes`. Each lane key is the frozen plan directory name, with the actual
  `http_id` and a `files` map of file names to byte SHA-256 values. Seal
  `request.json`, `response.sse`, `lines.tsv`, `result.json`, `visible.txt`
  and `reasoning.txt`. Keep prior phases from the same lease in the receipt
  used for offline verification.
- `fresh` contains `arm` (`cold`, `seed-no-cancel` or `cancel`),
  `first_scenario`, `first_http_id` and `ready_event`. The parent records
  a `fresh-ready` owner event with `http_id` of its first request,
  `model_pid`, `context`, `model_started_ns` and `prior_http_requests: 0`.
  Cold and seed must be the first verified capture in their respective
  epochs. The warm arm excludes any cancel capture.

**Active lease receipt** (`--lease`) has `schema: 2`, `status: "active"`,
`lease`, `valid_from_ns`, `valid_until_ns` and `last_drained`. The validity
interval starts with the lease and includes the seed and requested recovery
cutoff. The `last_drained` record contains `phase: "cancel"`, `http_id`,
`fence_ref` and `fence_ns` for the current cancel owner. For leased recovery
all three identity objects (active receipt, collection receipt and native
sidecar) also carry canonical numeric `http_origin`, `frontend_pid`,
`frontend_start_ticks` and `model_start_ticks`. Use the PIDs as visible to
the client, with process start ticks from field 22 of `/proc/<pid>/stat`.
The client must be able to read the frontend’s Linux procfs socket table and
file descriptors and both network namespace identities for qualified recovery.
It records the canonical POST origin in the plan and the observed peer binding
in the lane result. The `http_peer.network_namespace` object records the
`client` and `frontend` identities as Linux nsfs `[device, inode]` pairs.
Either identity being missing, unreadable or different leaves the recovery
unqualified. The
parent provides the active receipt for the same lease and controls concurrent
access to that endpoint.

**Native sidecar** (`--native`) has `schema: 2`, the identical `lease`,
and `requests` keyed by actual HTTP response ID. Each request has
`input_source: "observed-commands"`, ordered `generations`, and `fence`.
A generation refers to the observed events by ID with `join`, `command`,
`targets` (ordered event IDs), `done`, `admission` for BGEN, `batch_done`
when BADM continues, and `stop` for the cancelled generation. Use an owner
generation serial that increases on GEN/BGEN continuations, even if the
physical slot changes. Completed rows include `decoded_visible_sha256` and
`decoded_reasoning_sha256` from the parent’s independent native decode. If
known, `visible_targets: [first_event, last_event]` identifies the target
frames contributing the first and last visible text. `creation` and `reuse`
refer to observed checkpoint events. `batch_windows` lists observed batch
event IDs at the top level.

**Owner events tape** is JSONL. Every object has `id`, `kind`, `epoch`,
`lease_id` and `monotonic_ns`. Request-specific events add `http_id`,
`owner` (the independently joined native owner), `generation` and `slot`.
A `join` includes `previous_join` (null at the first generation). Each
`command`, `target`, `done`, `admission`, `batch-done` and `stop` has
`source` and a half-open byte `range` covering one original raw line in
`commands` or `ipc`. Observe the physical owner of solo GEN/T/DONE using the
parent’s frame correlation. A `fence` refers to the final event by
`terminal` and records `drained: true`. Raw frame references are unique.
Checkpoints and batch membership use the following observed parent traces.

- `checkpoint-create` and `checkpoint-reuse` have `checkpoint_id`,
  `position` and `origin: [http_id, owner, generation, slot]`; reuse has a
  `reuse_kind` of `live-checkpoint`, `parked-checkpoint` or `live-prefix`.
  The event references a raw JSONL line in `checkpoint` containing those
  fields, `kind`, the current owner fields, `model_epoch` and `lease_id`.
- A `batch-window` references a raw JSONL record in `batch` with `epoch`,
  `monotonic_ns` and the full `owners` array of
  `[http_id, owner, generation, slot]` for the same observed decode window.
  Every participant must have its own observed `BGEN`, `BADM <slot> 1` and
  `BDONE <slot> ...` with a positive batch-round count. The window timestamp
  must be strictly between that participant’s BADM and BDONE, and all slots
  must be distinct. On the same raw IPC tape the last participating BADM
  must precede the first participating BDONE. The observed IPC frame clocks
  must also be nondecreasing in byte order from the earliest participating
  target frame through the last participating BDONE. The protocol comes from `tools/sfnx.cpp` lines 7–20,
  583–590, 688–708 and 992–1005 at the source pin. The verifier reports the
  observed generation modes even when a group window remains unverified.

Native per-stream rate uses `(observed_target_count - 1) /
(last_target_time - first_target_time)`, including EOS when emitted as a
target, with the parent’s observed T/BT frame timestamps. The group aggregate divides
the sum of those per-stream numerators by the common first-to-last target
span. Jain fairness uses the native per-stream rates. The verifier retains
the frontend’s reported rate and client Maya-formula rate separately, plus
client first-visible, last-visible and DONE times. Missing ownership or
boundaries leave native metrics unavailable.

If warm and cold markers diverge, retain the
common target prefix and request a matched teacher-forced logit capture across
`RECOVER-L`, including IDs 201 (newline) and 24791 (IME), both logits, the
top-two values and the margin. For batch divergence retain the first mismatch
with native target IDs, common-prefix logits and residency. These are separate
parent evidence requests. Pass `--baseline-verdict` with a prior single-request
`evidence.py` JSON verdict to record a byte-matched first target mismatch and
the required logit fields. Use the cold verdict for marker comparisons and
the lanes-1 verdict for the parallel coding comparisons.

## Functional grading on CPU CI

Copy the completed raw capture to the CPU CI VM after the measured Model phase
is done. Execute the grader through an admitted `ci-remote` job. The grader
requires a locally available pinned Python image and the documented CI hosts.
It executes each complete candidate in its own non-root container, without
network or host secrets, with only two read-only file mounts, a read-only image,
and limits on wall time, CPU, memory, processes, scratch space and output.
The grader replays saved SSE with its line clock and checks finish, usage,
DONE and both channel bytes before extracting visible code. The candidate
worker returns one bounded observation per host challenge. The trusted host
writes the verdict and keeps all expected values outside the container.
Fresh held-back checks follow the archived cases, and the host compares
returned arguments for input mutation. Observations from arbitrary Python
are untrusted data. OS containment supplies the execution boundary. The
candidate code and original response remain available for regrading. The metadata-only mode extracts code and produces no functional
pass. It treats unclosed or ambiguous fences as extraction failures and
preserves the exact visible response. A complete unambiguous Python fence may
have surrounding Markdown. The grader uses only visible text.

```bash
python3 "$QUALITY/grade.py" "$CAPTURE" --out "$NEW_GRADE_OUTPUT"
```

For the narrow fixture gate, stage this directory and the sealed `oracle.json`
into a CI delivery directory. SFNX has no
`scripts/ci-local.sh` at the source pin. Use the wrapper below in the CI delivery
directory, outside the source tree, and run
`ci-remote "$CI_DELIVERY" tools/ds41_quality`.

```bash
#!/usr/bin/env bash
set -euo pipefail
[[ "${1:-}" == tools/ds41_quality ]]
export DS41_FIXTURE_ORACLE="$PWD/oracle.json"
python3 -B tools/ds41_quality/test_quality.py
```

## Provenance

The repository’s MIT license applies to the new implementation. The exact
task descriptions and wrapper are transcribed from the operator-approved
Maya benchmark archive. The implementation and check vectors are new.
Archive source notices are retained here. The archive files have no embedded
license declaration. Benchmark authorship credit in the archive goes to
Codex for `code-quality.py`. The exact R5 prompt text and settings are carried
forward from the operator-provided SFNX receipt.

| Retained source | SHA-256 |
| --- | --- |
| Maya `code-quality.py` | `d94819f33909973ec3da9addb0ce73bab61eb08278096ca95127e679fa97c1e8` |
| Maya `quickcode.py` | `29029c7ea5d056b528095a90731c44be48ef342ffc8123aad6a128255c24a2d3` |
| Maya `runs/q4-wrap-t34-v119/graded.jsonl` | `8e32b3e0da84562e32e0c0458d9a3e6d8f5a716619babed7649cbbece2c73c71` |
| R5 `admit-0/coding-solo.0.request.body` | `cb505a34144510d1ff3794becd5ff86aab29da99274a0ac0e9f8aa04ff5abc4a` |
| R5 `admit-0/after-cancel.0.request.body` | `0f5998acdd4a485b6ab0d5779d91278b98365ed0875cfadcf4e49e4301f47766` |
| R5 `admit-0/after-cancel.0.sse` | `0011dd7a004ad666527195c48f8ab6484bb793bad3539624084777acf1cafc2b` |

Maya v1.2.19’s archived six-V100 result was 74.114 TPS, 15/15 passing,
131–328 output tokens, context 262144, DSpark confidence 0.7 and three draft
blocks on CUDA0. R5 used context 4096 and lookup drafts with DSpark off. Its 13
coding completions hit their 128/160/320 caps. The cache repeat reused one of
572 input IDs at the BOS boundary. The separate post-cancel marker was
`RECOVER-L\nIME-284` in the native IDs and visible SSE. The R5 receipt remains
failed. Comparisons must preserve the context, residency, cache and draft
differences, and account for the unavailable historical nonce bytes. The
four-card 70 TPS claim has unresolved workload provenance.
