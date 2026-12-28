# DS41 FP8 Engram verification

The publisher index names `layers.1.engram.embed.{weight,scale}` and
`layers.14.engram.embed.{weight,scale}`. Shards 47 and 48 hold 384,006,168
and 384,016,682 rows respectively. Each weight row is 256 E4M3 bytes and
each scale row is eight E8M0 bytes. Each scale applies to the next 32
weights in that row. A weight NaN or scale code 255 raises an error on
read. CUDAXceed decodes those codes to NaN. SFNX refuses them before
they can reach the Engram projection. Finite codes use their exact
float32 operands, with float32 rounding of the product, including
signed zeros, subnormals and overflow.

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

The bundled asset has SHA-256
`bac33e1bfb24da289dc4d60247a03019614856f4f8249c1e168bb3cdda2dcc90`.
Its map assigns token 2 to compressed ID 2 and has the same FNV-1a
fingerprint `4d3ea022d7c72bd6` as both checked-in Unsloth layouts.
The check tool compares the metadata arrays to either a layout dump
or a GGUF's first shard. With a GGUF it compares each map entry too.
The engine validates the plan and fingerprint using the core GGUF,
so the sidecar is optional during serving.

The CPU contract checks every weight and scale code pair against a
float64 formula rounded to float32 and verifies addresses and decoded
rows on two synthetic shards. The real-file check uses eight raw rows
from `DeepSeek-V4.1-Flash-1214-Engram-FP8.gguf` at revision
`9510961cf01f08950de33a073c4a0d274451e9dc` in
`karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared`. The samples include
the first, second, interior and last rows of each table. If given a
quantized donor, the checker also compares the first, middle and last
row that each head addresses. These 144 comparisons test row order
with a relative RMS error limit of 0.30 to allow for quantization.

Run the following on the model host after the publisher shards and
the donor are available. The two donor arguments may also be replaced
with the path to a combined Q8_0 Engram GGUF.

```bash
make FNX_MODEL=ds41 FNX_NCARD=8 bin/ds41_engram_check
engram=/mnt/qwen-test/vtq-test/scratch/ds41-official-output/engram-source
donor=${DS41_MODELS:-${MODELS:-models}}/Engram-Q6_K-1214
bin/ds41_engram_check \
  "$engram/model.safetensors.index.json" "$engram/deepseek_v41_engram_meta.bin" \
  data/ds41-layout/unsloth-UD-Q2_K_XL.txt data/ds41-engram/cudaxceed-fp8-rows.txt \
  "$donor/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf" \
  "$donor/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf"
```
