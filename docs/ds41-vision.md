# DeepSeek V4.1 Flash 1214 image input

The eight-card DeepSeek profile has image input off by default. Chat Completions, Responses and Anthropic Messages can send image blocks in text or tool results. Expanded image rows count against the context window. A lane with images uses target-only generation.

## Enable it

Build the engine as usual for `FNX_MODEL=ds41 FNX_NCARD=8`. Build the pinned CPU vision worker with `vision/build-ds41.sh cpu`. It needs CMake, Ninja and a C++ compiler, and fetches llama.cpp at the revision recorded in the script. Keep the matching Unsloth `mmproj-F16.gguf` next to your model files. The roughly 0.97 GB projector file includes the whole vision tower. The worker opens only the projector.

Copy the served 4+4 config. Add `--vision` to its existing engine `args` and add a `vision` section. The front end expects a `model` path in the config, which can be the target GGUF you already use.

```json
{
  "vision": {
    "exe": "bin/sfnx-vision-ds41-cpu",
    "mmproj": "models/mmproj-F16.gguf",
    "model": "models/first-target-shard.gguf",
    "gpu": false,
    "threads": 4
  }
}
```

For CUDA 12.x with Volta support, build `vision/build-ds41.sh cuda`. Set `vision.exe` to `bin/sfnx-vision-ds41-sm70`, `vision.cpu_exe` to `bin/sfnx-vision-ds41-cpu`, and `vision.gpu` to `true`. In the engine's existing `env`, set `FNX_DS41_VISION_RESERVE_MIB` to `2560` for an initial trial. The front end binds the worker to the engine's logical card 2, the third GPU in the engine order. The worker warms up before expert placement. The target caps usable VRAM on that card to preserve room when the worker is restarted. The amount it leaves for ordinary engine allocations is separate. A GPU worker startup failure falls back to CPU if `cpu_exe` is configured. To turn vision off, remove the `vision` section, `--vision`, and the reserve setting.

`vision.flash_attn` accepts `"on"`, `"off"`, or `"auto"`. For a precision check, `"off"` uses FP32 attention in blocks of 512 queries. Each block attends to all image patches, preserving the full receptive field. The largest score buffer for a 1,920 × 1,080 screenshot is about 263 MiB with this setting. Measure the complete worker's peak memory before serving it beside the engine. The worker keeps its existing default when the field is absent.

## Pi and omnigent

Add the following to Pi's `~/.pi/agent/models.json`, or use the directory named by `PI_CODING_AGENT_DIR`. Replace `deepseek-service` with your service host and use the model ID advertised by `/v1/models`. The example uses the 262,144-token context and a 32,768-token output cap.

```json
{
  "providers": {
    "sfnx": {
      "baseUrl": "http://deepseek-service:8097/v1",
      "api": "openai-completions",
      "apiKey": "$SFNX_API_KEY",
      "models": [{
        "id": "deepseek-v4.1-flash-1214-ud-q2_k_xl",
        "input": ["text", "image"],
        "reasoning": true,
        "contextWindow": 262144,
        "maxTokens": 32768,
        "inputLimits": {
          "images": {
            "resize": {"maxWidth": 2000, "maxHeight": 2000, "maxBytes": 4718592, "jpegQuality": 80}
          }
        }
      }]
    }
  }
}
```

Set `SFNX_API_KEY` in Pi's environment, or use a dummy key for an unauthenticated service. Select `sfnx/<model-id>`. For Anthropic Messages, use `"api": "anthropic-messages"` and the base URL without `/v1`. Pi's defaults of 2,000 × 2,000, 4.5 MiB of base64 and JPEG quality 80 work for ordinary pictures. DeepSeek fits each image to at most 1,024 prompt rows independently. [Pi model settings](https://github.com/earendil-works/pi/blob/4a080252/packages/coding-agent/docs/models.md#describe-model-input-and-caching)

In omnigent, select the model in the `pi-native` harness. Include its qualified ID in `enabledModels` if the picker is curated. A picture dropped into omnigent appears to Pi as an attachment file path. Keep Pi's `read` tool enabled and ask it to read that path. The tool sends pixels on the following request when the selected model advertises image input. [Pi read tool](https://github.com/earendil-works/pi/blob/4a080252/packages/coding-agent/src/core/tools/read.ts)

## Image detail and cost

The encoder fits each image into a single grid with at most 1,024 prompt rows, including the learned start, end and newline rows. A 1,920 × 1,080 screenshot becomes a 1,708 × 966 canvas and 968 rows. A 3,000 × 2,000 plan becomes about 1,568 × 1,050 and 977 rows. Small print on plans can be lost. Cut a page into pieces and attach the relevant crops as separate images to preserve detail.

Send an overview for orientation and label the crops by page and region. Crop from the source-resolution plan, before downsizing the overview. Each crop gets its own row budget. For measurements or coordinates, include the crop's original offset. This follows DeepSeek's rich-layout guidance of passing cropped figures beside their surrounding text. [DeepSeek File Parsing](https://api-docs.deepseek.com/guides/document_parsing/#choose-a-parsing-purpose)

The 1,920 × 1,080 screenshot took 2.18 seconds with blocked FP32 attention
on card 2, with a 2,162 MiB encoder peak. The older half-precision CUDA flash
path took 0.74 seconds and exceeded the 8% error limit on the red-square
fixture. On the hosted CPU runner with two threads, reference encodes take
about two minutes each. The GPU budget trades stage-0 expert residency for
the worker. [CPU reference run](https://github.com/Imerryman/sfnx/actions/runs/51895463767)

The DeepSeek front end accepts PNG, JPEG, WebP, GIF and BMP through Pillow and sends RGB PNG to the worker. It applies EXIF orientation before dropping alpha. The reference Python RGB conversion also drops alpha and keeps the stored orientation. Animated images use their first frame. WebP needs a Pillow build with WebP support. Both the front end and worker check image dimensions before decoding, with a limit of 64 Mi pixels and 65,536 pixels on either side. Very thin images keep at least one content pixel across their short side when fitted into the padded grid.

DeepSeek encodes up to 16 image occurrences in the prompt, including tool results and repeated images. Once the history reaches 17–24 pictures, the oldest eight become `[older image omitted]` notes. At 25–32, the oldest 16 become notes. This keeps the prompt prefix stable as tool screenshots arrive within a group of eight. Rounding first uses older turns, then completed tool calls when needed. It does not round into pictures after the latest assistant reply. A user batch of more than 16 pictures keeps its newest 16. The server logs each trim, and omitted pictures are skipped before download. The same history rule applies to `count_tokens`.

The server checks the expanded context before asking the worker to encode. Cached rows can be used while the worker is down, and text requests can continue. The shared encode deadline is normally 300 seconds. Set `STRATA_VISION_ENCODE_S=0` to wait without an encode deadline. An unreadable tool image or a picture from an older user turn becomes a fixed `[image omitted]` note if it cannot be fetched or decoded. The server retries once if a picture stops the encoder. If it stops again, an older or tool picture becomes the same note. The server logs the reason. A literal model marker in text stays text.

Embed images as data URLs or use public HTTP(S) image URLs. All URL downloads in a request share 60 seconds, including time waiting for a download slot. DeepSeek fetches the current turn’s pictures first. Each file has a 32 MiB limit. The same defaults for local files and private URLs apply to DeepSeek, Qwen and the other models. [Image source configuration](config.md#image-sources)

In the expert trace, an `R` line without a corresponding `W` line can come from a picture window. `R` records the CPU expert picks for a layer. Picture windows skip the `W` announcement used for ordinary windows.

Long text spans before and after pictures can still use bulk reads or chained text windows. A picture uses ordinary windows of at most 16 rows. The 968 screenshot rows took about 2.9 seconds of model reading in a 100,000-token Q2 conversation. A following turn reused the cached picture rows. Each checkpoint and change of row type ends the current span, so short text fragments between pictures may also use ordinary windows. Image requests bypass admission overlap and the read-line queue. Drafting for a conversation that holds a picture is off by default. Set `FNX_DS41_VISION_DRAFTS=1` to opt in to the experimental path. [Design and card checks](ds41-vision-drafts.md)

## Checking a build

On a CI VM, run `vision/build-ds41.sh cpu` and then `python tools/ds41_vision_check.py bin/sfnx-vision-ds41-cpu build/ds41-vision-fixtures` with PyTorch CPU, NumPy and Pillow installed. The check fetches the pinned projector and only the official vision, aligner and sentinel tensor byte ranges. It compares the preprocessing first, then every encoder row from the same pixels. In the seven-fixture CPU run, the normalized pixels matched after BF16 conversion and the learned delimiter rows matched exactly. Mean relative row L2 error was at most 0.13% per image, with a worst row of 4.71%.

For each text quant, compare identical fixed-seed text requests on main and this build with vision and its reserve off. Compare prompt and output IDs, raw logits and saved state. Run the same corpus with the existing CUPTI tracer and compare exact launch counts by device and kernel name from the engine's CSV. Repeat with a cold start and a warmed conversation cache. Compare the image fixtures and full answers separately. Run card capacity, latency, GPU restart and mixed-lane checks before rollout. [sFNX tracing](verification.md)


## Experimental encoder speed

- `vision.fused_attention: true` selects a CUDA attention kernel for DeepSeek's 64-wide heads. It normalizes operand tiles by powers of two and splits their FP32 significands into two half operands.
- Tensor cores accumulate the high product and two cross terms in FP32. Softmax, the running denominator, and the running weighted values stay in FP32. CPU and unsupported graphs use blocked FP32 attention.
- The original row limits apply to every image on the card. Mean relative L2 must be at most 2.5%, worst at most 8%, and learned delimiters must match exactly. The full-screenshot target is below one second.
- `vision.overlap_encode: true` runs up to two CPU conversions at a time and gives the single worker a lock independent of the language model. Another request can be reading or writing at the same time.
- The current engine opens the complete rows file before reading an image prompt. Overlapping successive images within one request needs a streaming engine protocol with a committed prefix and cancellation rules.
- Card 2 already has 2,560 MiB reserved. The other cards have 0.5–1.4 GB free, below the measured worker peak. A second GPU worker would require a new placement and residency check.
- Card 2 serves stage one as well as the encoder. The slot compares the four writers' rates and longest gaps directly.
- The shared 64-entry LRU keys normalized images by content hash. At about 19 MiB a full image, 64 entries take about 1.2 GiB plus temporary request files. It survives worker reloads for the life of the front end.
- All three switches default to off. The fast mode uses the same image dimensions, row order, and engine wire format.
- `vision.batch_crops: true` batches two uncached crops with the same fitted canvas and at most 256 rows each. Each image has its own attention and output rows. Full screenshots continue singly.

For cold local images and short replies, budget the following provisional
wall times. These estimates assume one second per full encode and the
observed 8.1 seconds of model reading for the seven-image request alone.
They exclude network downloads and time behind earlier picture requests.

| Cold images | Alone | Beside four writers |
| --- | ---: | ---: |
| 7 | 16–18 s | 17–28 s |
| 3 | 7–9 s | 8–13 s |

The mixed estimates allow 1.3–2.5 seconds of model reading per image, plus up
to 1.2 seconds per encode. The card test records these cases separately.

### Thirteen-minute card check

Use a copy of the validated Q2 vision build and its `q2-profile.json`.
Set its `front/` to this revision, install the CPU and SM70 workers with their
matching shared libraries, and unpack the CI oracle files under
`vision-oracle/`. Place `tools/vision-encoder-cards/` in the tree. Preserve
the rest of the build and its card order. Copy the libraries from the CUDA
artifact's `build/ds41-mtmd/sm70/bin/` into `lib/sm70/`, preserving their
SONAME names and the adjacent `llama.cpp.LICENSE`. The worker and shell launcher need executable permissions.

```bash
cd "$HOME/sfnx-test/ds41-bench"
source b16/cards8.env
export LOCK="$HOME/sfnx-test/gpu-test.lock" CARDS CARDS_N=8 BASE="$PWD/b16" MEM=244g
BUILD="$HOME/sfnx-test/ds41-q2/builds/encoder-vision-gate2"
MODEL="$(python3 -c 'import json,sys; a=json.load(open(sys.argv[1]))["args"]; print(a[a.index("--native")+1])' "$BUILD/q2-profile.json")"
flock -w 7200 "$LOCK" serve/hold.sh encoder-vision "$BUILD" 780 \
    "$BUILD/tools/vision-encoder-cards/encoder-cards.sh" "MODEL=$MODEL"
```

Register the launcher's rehearsal stamp against the bench checkout before the
slot. Both workers encode the same official fixtures. Each image must meet
the 2.5% mean and 8% worst row limits. The fused mean pooled over all rows
must stay within 1.5 times the exact worker's pooled mean.

Both served arms use the independent encoder queue and crop batching. They
must return every picture's printed two-digit marker in order. Each arm makes
cold 3- and 7-picture requests alone and beside four writers allowed 4,096
tokens each. The rule was set before any card run. Each writer must keep at
least 80% of its six-second, four-writer text control rate up to the picture
response header, which arrives after encoding. Report the rate from the
header through the first answer token separately. The live bulk reader alone
can bring writers to about 65–90% of their usual rate. Keep the 0.35-second
pause limit across both intervals, including a pause that crosses the header.
The previous picture run beside six writers saw a longest pause of 0.17 seconds.

The mixed seven-picture request launches a second, uncached picture when
its header arrives. This checks concurrent serving and the second answer's
marker. Use the separate off/on check below for the overlap recommendation.
The crop request checks the worker's successful pair record. The served
fused arm requires the fused CUDA attention message in its engine log.

The hold gives each service 200 seconds to reach ready and up to 30 seconds
to shut down. It uses the daily service's defaults for stage and graph slots.
Plan for 7–9 minutes and book 13. A third load with today's crop and overlap
switches off would consume the time margin, so the gate uses two served arms.
The work script leaves 20 seconds for cleanup. The summary gives separate
rows, memory, speed and serving verdicts plus a `SERVE` line for each switch.
A missed screenshot speed target leaves the fused switch off and the other
checks still run. `RUN ENCODER FINISHED` and exit 0 mean the panel finished.
The `SERVE` lines give the switch recommendations. An incomplete panel exits 1.

### Separate encoder overlap check

Use `tools/vision-encoder-cards/overlap-cards.sh` from a new Q2 bench copy
with the updated card scripts and the same worker, profile and oracle images.
It uses the card hold's `PREFIX`, `MODEL` and `/out`, and can follow another
work step in the same hold. Use its own summary and register its rehearsal
stamp for a standalone hold. Plan 6–7 extra minutes and reserve 10. The
switch is read at startup, so the check uses two matched service loads.
Both run exact attention and single-image encodes with adaptive expert moves
disabled. The payloads, order and other settings are identical in both arms.

Each arm runs three cold trials beside four writers. Once the worker is
processing the first full picture, the client sends another full picture
and a text prompt that must read at least 6,000 uncached rows. The tracing
wrapper records both requests' server arrival while the first encode is
still active. It also records each picture's wait from entry into the
encoder queue to lock acquisition. The report gives first-word latency for
all three requests and each writer's rate and longest pause until all three
have begun answering. The three answers must be correct and byte-identical
between the arms.

Recommend overlap only if the median sum of the three first-word latencies
improves by at least 250 ms and 10%, and the largest writer pause across the
three trials is no longer than the off arm's and stays within 0.35 s. These
limits are fixed before the card run. `RUN OVERLAP FINISHED` and exit 0 mean
the comparison finished, even when `SERVE vision.overlap_encode off` is the
recommendation. Missing timing evidence or an interrupted comparison gives
`RUN OVERLAP INCOMPLETE` and exit 1.
