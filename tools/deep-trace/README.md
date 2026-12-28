# DeepSeek dependency trace

The disposable lab engine is built on fork main from the join8d source
revision `9f3e02a3`. CI compares `src/`, the server and the Makefile to that
revision before applying the overlay. It adds the existing given-replies
lab hook, opaque NVTX IDs, and a timing receipt from already-enabled busy
events. The trace is an isolated native stdin server using the pinned Q2
profile, both vision switches and `FNX_BLOCK_CONF=0.6`. It needs a reserved
eight-card slot. There is no HTTP listener.

The driver samples replies once from five synthetic topics, then forces
those token IDs in the before, capture and after arms and the node warmup. The four
graph classes are one, two and four writing conversations and four writers
with a 190-row read. The short node capture repeats the mixed class in a
second model load, bracketed again by its own controls. Only one profiler
mode may be configured per launch in Nsight Systems 2025.3. The capture
range starts after all writers are producing tokens, immediately before the
read in the mixed class.

The separate one-card self-test takes two captures capped at 1 s each.
It requires the 12.9 CUPTI load receipt, the known four-byte download,
the correct device and result, and a correlated graph envelope and
two correlated nodes in their respective captures. Its archived receipt
is bound to the package, probe, image and driver. The full launcher
checks the receipt before loading any model. The full trace collects four
1.8 s ranges and one 1 s range for an 8.2 s budget. Controls and collection
use the same lab instrumentation.

The GPU launcher collects the raw `.nsys-rep` files and workload logs.
After archiving and returning the cards, run `export.sh RAW RESULTS NSYS`
on a CPU host. It reads the archive, verifies any existing SQLite files,
exports missing or broken SQLite from the original reports and writes the
derived output to a separate result directory. It emits partial results
and exits nonzero if reports or usable joined windows are missing.

`windows.jsonl` exports complete ticket/stage pairs, CUDA API entry and
return, GPU start/end by card and graph piece, copy records and CPU
mailbox jobs linked by the tag encoded in their sequence. The graph
analysis partitions inter-window gaps while the other stage is active.
It distinguishes time before API entry, time in the submit API and time
after return. Waits that could have blocked the host are kept separate.
The node view exposes peer handoff and the ring and expert kernels.
A ring kernel combines arithmetic, traffic and polling. The expert kernel
can both wait and add. Their full durations are upper bounds. CUDA event
records and the timestamp of a producer's readiness are required for a
causal stream dependency. The script leaves opaque or ambiguous portions
unknown and preserves the SQLite for inspection.

The per-class inflation check compares the recorded GPU stage intervals
and the host submit interval against controls at the same window ordinal
and row shape. A capture can outlast the measured workload. Only windows
inside the workload phase and profiler range belong to that class.
Missing launches or finishes exclude boundary windows. A control that
starts during the trace, mismatched shapes, or inflation or drift above
10% makes the class **not trustworthy**. The short node capture has its
own inflation result.

| Evidence at the first missing dependency | Decision |
| --- | --- |
| Ready stage spends over 0.5 ms/window before graph submission, without an identified blocking producer | Test win-glue-graph |
| Exposed peer or ring wait exceeds 0.5 ms/window | Test the narrower exchange in PR #136 or share-words copy |
| Exposed CPU expert wait exceeds 0.5 ms/window | Test hints or expert placement |
| All causes including the unknown residual are bounded by 0.5 ms/window | Stop here |
| Over 10% inflation, an ambiguous producer, or unresolved time could change the choice | Undecided |

Nsight Systems CLI 2025.3.1.90 bundles `libcupti.so.12.9` as its newest
CUPTI library. NVIDIA lists Activity API support for Maxwell and newer
in CUPTI 12.9, including Volta (sm_70), and requires driver 515.43 or newer
for graph-level tracing. The next two 2025.3.2 packages also ship 12.9,
alongside 13.0 (.367) or 13.1 (.474). NVIDIA lists Activity API support
from Turing (sm_75) in CUPTI 13.0 and 13.1. On R580 with V100 the .474
package loaded 13.1 and returned `CUPTI_ERROR_INVALID_DEVICE`.
[CUPTI 12.9 GPU support](https://docs.nvidia.com/cupti/12.9.1/release-notes/release-notes.html#gpu-support)
[CUPTI 13.0 GPU support](https://docs.nvidia.com/cupti/13.0.1/release-notes/release-notes.html#gpu-support)
[CUPTI 13.1 GPU support](https://docs.nvidia.com/cupti/13.1.0/release-notes/release-notes.html#gpu-support)
[2025.3 CLI guide](https://archive.docs.nvidia.com/nsight-systems/2025.3/UserGuide/index.html#cuda-graph-trace)

CI verifies the package and EULA hashes, checks its CLI in the CUDA 12.9.1
Ubuntu 24.04 image, and rehearses both passing and failing exports. The
reserved self-test checks the CUPTI library selection and CUDA export on
a physical V100. CUDA and NVTX tracing are enabled with CPU sampling and
context switches disabled. Keep the proprietary tool outside the kit and
traces. [NVIDIA Ubuntu 24.04 package index](https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64/)
[Nsight Systems license](https://docs.nvidia.com/nsight-systems/CopyrightAndLicenses/index.html)
