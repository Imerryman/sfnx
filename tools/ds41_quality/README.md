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
capture marker-after-cancel --cancel-run "$OUT/cancel" \
    --native "$OUT/native.json" --oracle "$ORACLE"
```

The seed and repeat request bodies are byte-identical. The second User boundary
follows an 80-entry ledger and a fixed assistant acknowledgement. The offline
oracle renders the actual pinned template and tokenizes the messages, computes
the exact last User boundary, and checks the no-thinking suffix. Repeat
requires the exact checkpoint length, full shared input IDs, and provenance
identifying the seed generation and physical slot, plus the exact marker in
both retrieval replies. The checked oracle places the boundary at token position
1,472. Seed and cold controls require actual zero reuse.
Repeat can establish live or parked checkpoint reuse. A claim about parking
requires the parent to observe a parked checkpoint and record how the lane was
parked. `strata_checkpoint:false` inhibits creation and still allows reads.

The cancel phase closes on the first visible SSE event, reproducing the R5
trigger. The client cannot count the produced target IDs at disconnect.
Before the after-cancel request, it requires the parent’s STOP, exactly five
native target IDs, DONE cancel and a subsequent fence with the same cancelled
owner. A different native count fails the arm. The recovery marker is always
the exact string `RECOVER-LIME-284`, with any additional character a failure.
The ledger variants `ledger-cold`, `ledger-warm` and `ledger-after-cancel`
provide the fallback with the same marker if the cold marker fails. Repeat the
associated fresh-Model sequence for each ledger variant. With the new
two-turn checkpoint the marker should share less than the stored boundary and
reuse zero. The native receipt must confirm actual zero and ordered fences.

Use the pinned Python dependencies on a CPU CI VM and a read-only checkout at
`184353bf63f5728b66dc9a2d4d824c15a34a5f25` to derive the oracle. The output
maps each frozen prompt SHA-256 to complete input IDs.

```bash
python3 "$QUALITY/oracle.py" --source "$PINNED_SOURCE" > "$ORACLE"
python3 "$QUALITY/evidence.py" "$OUT/cache-repeat" --native "$OUT/native.json" \
    --oracle "$ORACLE" --seed-run "$OUT/cache-seed"
python3 "$QUALITY/evidence.py" "$OUT/marker-after-cancel" --native "$OUT/native.json" \
    --oracle "$ORACLE" --seed-run "$OUT/cache-seed" --repeat-run "$OUT/cache-repeat" \
    --cancel-run "$OUT/cancel"
```

The parent normalizes the framed tape and checkpoint trace into one JSON
sidecar per Model epoch. Top-level fields are `schema: 1`, `model_epoch` (the
parent’s unique Model identity), and `requests` (an object keyed by the exact
HTTP response ID). Each row records these fields.

| Field | Source |
| --- | --- |
| `physical_slot`, `generation`, `ipc_range` | Framed owner and its exact IPC byte range |
| `input_ids`, `target_ids`, `cached_tokens`, `finish` | Full native GEN/BGEN input, target IDs and native DONE counts/finish |
| `first_target_ns`, `done_ns`, `fence_ns` | Corresponding native timestamps on the client’s monotonic clock domain |
| `first_visible_ns`, `last_visible_ns` | Native timestamps of target IDs contributing first and last visible text |
| `decoded_visible_sha256`, `decoded_reasoning_sha256` | SHA-256 of separately reconstructed native channels for a completed request |
| `stop_sent_ns` | Observed native STOP for the cancelled generation |
| `checkpoint` | Null at zero reuse. Otherwise the source `request_id`, `physical_slot`, `generation`, `position` and `kind` from the tape |

For parallel qualification include `batch_windows` in the top-level sidecar.
Each entry gives its native `monotonic_ns` and `request_ids`, the owner IDs that
actually participated in the same native decode window. A multi-lane result
remains unverified without a window containing the full requested group on
distinct physical slots.

Checkpoint kinds are `live-checkpoint`, `parked-checkpoint`, and `live-prefix`.
A repeat gate accepts only the first two at the exact seed checkpoint position.
Missing parent data remains **UNVERIFIED**. Never infer a slot, generation,
checkpoint source or native timestamp from SSE usage. Preserve both raw tapes
and the normalization provenance. If warm and cold markers diverge, retain the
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
Candidate behavior is checked against expected results held outside that
container. The candidate code and the original response remain available for
regrading. The metadata-only mode extracts code and produces no functional
pass. It treats unclosed or ambiguous fences as extraction failures and
preserves the exact visible response. A complete unambiguous Python fence may
have surrounding Markdown. The grader uses only visible text.

```bash
python3 "$QUALITY/grade.py" "$CAPTURE" --out "$NEW_GRADE_OUTPUT"
```

For the narrow fixture gate, stage this directory and the pinned checkout’s
`front/` and `data/tokenizer-ds41/` into a CI delivery directory. SFNX has no
`scripts/ci-local.sh` at the source pin. Use the wrapper below in the CI delivery
directory, outside the source tree, and run
`ci-remote "$CI_DELIVERY" tools/ds41_quality`.

```bash
#!/usr/bin/env bash
set -euo pipefail
[[ "${1:-}" == tools/ds41_quality ]]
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
| Maya `/home/ian/ds-quant-bench/code-quality.py` | `d94819f33909973ec3da9addb0ce73bab61eb08278096ca95127e679fa97c1e8` |
| Maya `/home/ian/ds-quant-bench/quickcode.py` | `29029c7ea5d056b528095a90731c44be48ef342ffc8123aad6a128255c24a2d3` |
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
