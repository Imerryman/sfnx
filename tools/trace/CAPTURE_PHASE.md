# Run one private capture phase

The phase uses the reviewed R5 guard, original native session, HTTP client,
frame reader, resource observer and owner handshake. It starts one ordinary
prefill target Model from the existing `184353b` six-card publication with
the R5 `admit-0` control. The parent supplies the lease and its deadlines,
handles candidate GPU assignment, owns production drain and restore, and
handles the root ownership acknowledgment. The helper has no root path or
lease-management commands. It uses the same guarded STOP, QUIT and idle
proof for its own frontend and native process.

## Parent integration

Keep the existing verified R5 mounts for the exact native publication
path, model inputs, runtime venv, `/benchmark`, `/matched-baseline`, and
fresh root-owned read-only `/ownership`. Use the pinned runtime image
`sha256:08191631914678879d05f1951e050226d05f172ad5ef955cf669947c552414a7`
and the six R5 CUDA UUIDs in physical PCI bus order. The helper verifies the
consumed R5 files. The parent verifies the original outer publication
manifest and passes the native inner manifest digest for `optimized-ds6`.
The parent also verifies the actual container image, mounts and ordinal
order before acknowledging ownership. Use the native UID, PID namespace,
private cgroup namespace and usual runtime privileges. Set
`DS41_GPU_UUIDS` to the verified R5 order.

Add these mounts to the parent’s fresh evidence and private container:

| Destination | Binding |
| --- | --- |
| `/trace-runner` | Read-only helper and cleared analyzer sources from this packet |
| `/sealed-trace` | Read-only cleared `libcupti_capture.so` and `libcupti.so.12` |
| `/evidence` | Fresh private writable evidence directory, native UID, mode `0700` |
| `/trace-output` | Writable alias of the host directory also visible as `/evidence/trace-output` |

Provision `/evidence/trace-output` empty, native UID, mode `0700`.
Keep it on the `/evidence` mount. The helper writes marker contents in a sibling
directory and renames them into the trace directory through the evidence
path. This makes publication atomic on the same mount while CUDA sees
`/trace-output`. The helper verifies the two directory names refer to
the same inode. Keep `/ownership` fresh so prior ACKs cannot collide.

Run inside the parent-assigned container, with the existing pinned Python:

```sh
python -IB /trace-runner/capture_phase.py run \
  --run "$RUN_ID" \
  --native-manifest-sha256 "$OPTIMIZED_DS6_MANIFEST_SHA256" \
  --work-deadline-ns "$WORK_DEADLINE_MONOTONIC_NS" \
  --teardown-deadline-ns "$TEARDOWN_DEADLINE_MONOTONIC_NS"
```

Reserve 900 seconds of work time for startup, ownership and the short
request phases, plus at least 60 seconds for the R5 teardown method.
The parent retains its earlier external watchdog and restore margin.
The recorder’s requested tracing interval is six seconds with the sealed
15-second ceiling and 128 MiB raw cap. Its terminal wait is at most
11 seconds or the remaining work budget. The request and drain bounds
reuse the loopback client and R5 fence. The parent should reserve evidence
space for the raw trace and use a CPU environment for offline export.

The helper publishes the real R5 readiness challenge at
`/evidence/admit-0/ready.json` after the native READY frame, health and
native fence agree. It records original PID and start ticks, executable
and library bindings, namespace links, ordered card UUIDs and sealed
profile digests. Use the existing R5 ownership publisher for attempt
`admit-0`. It validates the host PID and native namespace PID against
the original start ticks, host cgroup, candidate container and GPU
inventory. The phase waits for `/ownership/admit-0.json` and checks
the matched readiness digest before a model request or start marker.
The PID and time namespace checks align the native recorder and
in-container observer. For host-side proc or TID data, the parent should
carry the original host PID, `NSpid` chain and namespace links when joining
records. The helper supplies no per-expert CPU job timings.

The exact three trace variables are added only at the guarded
`StrataEngine` native exec. The reviewed guard checks the complete
expected child environment and refuses automatic restart. The frontend,
observer and helper environment stay clear of injection settings.
Use one collector during this phase. The intended mounts, pins and
marker schema are described in [the recorder contract](README.md#capture-interface).

## Workload and evidence

After the acknowledgment, run the literal R5 96-token prompt three times
with the same 64-token generation cap, seed, lookup policy and
checkpoint disabled. The first request warms the route. The second is
the trace-off control with injection loaded and unarmed. The third is
sent once inside the acknowledged interval if at least 4.5 seconds
remain immediately before dispatch. The same Model stays loaded
through all three cases.

Raw HTTP, SSE, IPC and stderr evidence stays in the private arm
directory. The receipts include request/output and target-token digests,
native counter accounting and monotonic send/drain stamps. The helper
requires zero request-cache reuse and zero expert movement. Prior
lookup and load history still differ across adjacent requests. The
control is labeled `injection_loaded_unarmed`, and the phase does not
qualify as a matched uninstrumented overhead estimate. Keep fully
uninstrumented throughput qualification and DSpark full-model correctness
in their own parent-owned runs.

The helper records STOP after the native drain when the interval is still
open. If a trace was started, it waits for the recorder’s authoritative
terminal acknowledgment or records a partial outcome at the bounded
wait. The parent treats a nonzero phase exit as diagnostic evidence and
uses its existing restore path.

Export after the phase using the cleared analyzer:

```sh
python -IB /trace-runner/capture_phase.py export /evidence /private-export/timeline
```

The helper selects recorder source
`0d4879e4f672346049018adf31335b922e843e86` for the raw header and uses analyzer
source `33832f1e6253cae70b7cd7158e8d6a6dcdf6b8a3`. Exports include the normal
structured timeline and SVGs along with a request coverage receipt that
checks dispatch through native drain against the observed trace interval.
An incomplete or out-of-interval capture returns 2 with the available
evidence. Raw request bodies and model weights stay out of the exports.
