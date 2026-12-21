# DS41 shared expert gate and up weights

The trunk loader places each local Q8_0 gate and up pair in two arena planes.
The code plane contains all gate rows followed by all up rows. The scale plane
uses the same row order, with one original F16 scale per 32 codes. Each half
starts on a 256-byte boundary because the loader splits the FF dimension in
32-row blocks. The two named tensor views still describe their individual GGUF
slices, so the loader's readback checks can inspect each independently.

The ordinary window passes the gate base of both planes to the existing shared
expert launcher. The launcher still sees `2 * local_ff` rows of width 5120,
with the same row strides, down slice, clamping, and activation buffers. The
fork still orders the activation producer (and CPU-pool publication when
enabled) before the side stream. The join still orders shared output before the
MoE combination. Captured graphs can retain the arena addresses for the model's
lifetime. Engine teardown synchronizes the streams and releases graph
executables while the model still owns the arena. Prefix runs use the same
views and synchronize before releasing their runtime. Only Q8_0 trunk pairs
use the packed layout. Engine setup checks each layer's packed views against
its FF split, plane offsets and arena bounds before graph capture. The loader
accepts its legacy native dense types, while engine setup refuses a mixed
shared gate and up pair.

## Copy and allocation accounting

For a local FF slice of width `f`, the old window issued four D2D copies per
layer and card. Each code copy moved `5120 * f` bytes and each scale copy
moved `5120 * f / 16` bytes. Summing the card slices of one layer gives
25,067,520 bytes because their FF widths sum to 2304.

| Ordinary full trunk window | D2D calls removed | Logical bytes removed |
| --- | ---: | ---: |
| DS4, 40 layers across four cards | 640 | 1,002,700,800 |
| DS6, layers 0–26 across four cards | 432 | 676,823,040 |
| DS6, layers 27–39 across two cards | 104 | 325,877,760 |
| DS6, both stages | 536 | 1,002,700,800 |

The total is 943,718,400 bytes of codes and 58,982,400 bytes of scales,
independent of window row count. These are logical copy sizes for local GPU
traffic. Both the source reads and destination writes disappear. PCIe and
runtime bandwidth were outside this accounting.

The packed weights occupy exactly the old weight bytes and padding. Upload
uses temporary host buffers for one matrix slice at a time, with the same
peak per-slice staging as before. There is no new persistent host or device
weight copy. The scratch bump allocator skips the old restack buffers
(25,067,520 bytes for DS4 and 50,135,040 bytes for DS6). The existing scratch
reservation, CUDA arena allocation and routed-expert reservation have a
zero-byte delta.

## Verification

`bin/ds41_contract_test` maps synthetic GGUF tensors with distinct gate and
up codes and scales, sends them through the load plan and arena packing code,
and checks every loaded byte against the original rows. It covers every card
in the four-card and six-card layouts and checks the stage boundaries. It
also calls the engine setup validator with the loaded views, a mixed-format
pair, and malformed packed views.

`bin/ds41_kern_test` uses the loader's packing code and compares gate/up
intermediates, Q8_1 activations, and strided shared-expert outputs bitwise with
the four-copy path. It covers 1, 2, 7, 16 and 64 rows at the planned FF slice
widths and exercises the packed pointer in the existing graph replay check.
The GPU test requires an assigned lease. End-to-end throughput remains to be
measured against the same model, hardware and request.
