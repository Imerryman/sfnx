# DS41 FP8 Engram verification

The publisher index names `layers.1.engram.embed.{weight,scale}` and
`layers.14.engram.embed.{weight,scale}`. Shards 47 and 48 hold 384,006,168
and 384,016,682 rows respectively. Each weight row is 256 E4M3 bytes and
each scale row is eight E8M0 bytes. Each scale applies to the next 32
weights in that row. A weight NaN, reserved scale code 255, or product
that overflows float32 raises an error with the layer, table-local row
and zero-based column. A bad scale reports the first column in its
32-weight block. Other products use their exact float32 operands and
float32 rounding, including signed zeros and subnormals.

`deepseek_v41_engram_meta.bin` is a CUDAXceed asset of 517,952 bytes.
It has four little-endian arrays in this order.

| Byte offset | Contents |
| ---: | --- |
| 0 | 129,280 int32 compressed token IDs |
| 517,120 | 48 int64 head primes |
| 517,504 | 48 int64 per-layer head offsets |
| 517,888 | 8 int64 hash multipliers |

Within each layer, the 24 heads are in 2-, 3-, then 4-gram order,
eight per order. Layer 1's heads come first in the metadata. The
per-layer offset of a head is the sum of the preceding head primes in
that layer. This is the core GGUF's global head offset minus the
layer's first offset, 0 for layer 1 and 384,006,168 for layer 14.
The row number adds the token-history hash modulo the head prime to
that local offset. The index pairs each named weight and scale table
with the corresponding layer. The byte addresses add the row number
times 256 or 8 to the respective tensor's data start.

The CUDAXceed asset has SHA-256
`bac33e1bfb24da289dc4d60247a03019614856f4f8249c1e168bb3cdda2dcc90`.
Its map assigns token 2 to compressed ID 2 and has the same FNV-1a
fingerprint `4d3ea022d7c72bd6` as both checked-in Unsloth layouts.
The checker uses the metadata asset to compare the hash parameters
with a layout dump or the first core GGUF shard. It compares each map
entry when given a GGUF. Serving uses the embedded GGUF map and
requires its pinned fingerprint. The metadata asset is needed only
for the optional comparison. The contract's repeat-token fixture
stores repeated token positions and their compressed IDs as pairs
of little-endian 24-bit numbers. New IDs are numbered in order. To
rebuild the fixture from the metadata asset above, run this from the checkout.

```bash
python3 - /path/to/deepseek_v41_engram_meta.bin <<'PYTHON'
import struct
import sys
from pathlib import Path

ids = struct.unpack("<129280I", Path(sys.argv[1]).read_bytes()[:517120])
repeats = bytearray()
next_id = 0
for token, compressed in enumerate(ids):
    if compressed == next_id:
        next_id += 1
    else:
        assert compressed < next_id
        repeats.extend(token.to_bytes(3, "little") + compressed.to_bytes(3, "little"))
assert next_id == 99092
Path("data/ds41-engram/token-map-repeats.bin").write_bytes(repeats)
PYTHON
```

## Scan before serving

Run this once on the model host to check every FP8 row before serving.
It reads the weight and scale planes in sequential chunks, reports
progress, and advises the OS to drop pages already scanned. It reads
about 203 GB of payload using roughly 4 MiB of buffers. It reports the
counts and the first 20 locations each for invalid rows and rows whose
weight and scale bytes are all zero. An invalid row includes the
first invalid column. Either finding makes the scan exit with failure.
Run it outside serving hours to avoid competing for SSD bandwidth
and page cache.

```bash
bin/ds41_engram_check --scan /path/to/model.safetensors.index.json
```

An all-zero row can come from a sparse or incomplete copy. Whether the
publisher's tables contain any such rows is unverified. Compare the
shard's SHA-256 with the publisher's when the scan reports them.
These hashes match the publisher manifest and verified download receipts for
`deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe`.

| Layer | Publisher shard | SHA-256 |
| ---: | --- | --- |
| 1 | `model-00047-of-00048.safetensors` | `d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf` |
| 14 | `model-00048-of-00048.safetensors` | `56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead` |

## Compare sampled rows

The CPU contract runs every weight and scale code pair through the row
decoder and checks valid products against a float64 formula rounded
to float32. It runs the serial and parallel
readers on sparse tables with the publisher's row counts using both
checked-in Unsloth layouts. The real-file check uses eight raw rows
from `DeepSeek-V4.1-Flash-1214-Engram-FP8.gguf` at revision
`9510961cf01f08950de33a073c4a0d274451e9dc` in
`karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared`. The samples include
the first, second, interior and last rows of each table. If given a
quantized donor, the checker compares its corresponding rows with
a relative RMS error limit of 0.30 to allow for quantization.

Run the following on the model host. Put the CUDAXceed metadata asset
in the Engram directory for this command. The donor arguments are
optional and also accept a combined Q8_0 Engram GGUF.

```bash
make FNX_MODEL=ds41 FNX_NCARD=8 bin/ds41_engram_check
engram=/path/to/engram-source
donor=${DS41_MODELS:-${MODELS:-models}}/Engram-Q6_K-1214
bin/ds41_engram_check \
  "$engram/model.safetensors.index.json" "$engram/deepseek_v41_engram_meta.bin" \
  data/ds41-layout/unsloth-UD-Q2_K_XL.txt data/ds41-engram/cudaxceed-fp8-rows.txt \
  "$donor/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf" \
  "$donor/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf"
```
