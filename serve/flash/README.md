# Flash on other engines: a speed test and a quality trial

Both answer questions about Mistral 5 Flash before an engine for it exists here (docs/flash.md). Both load ggml-org's MXFP4 GGUF once, from a
file server, inside the GPU host's shared `hold.sh`: it takes the lock on the cards, watches temperature and memory, and cleans up.

| File | What it does |
|---|---|
| `flash.sh`, `speed.py` | The speed test, one engine a run: `ARM=llama` or `ARM=maya`. What matters most comes first: a stream of code, one of prose, both kinds at once (llama.cpp only: Maya drafts only while it may serve one conversation), reads of 4,096 and 32,768 tokens; last five texts at once with the experts' picks recorded. About 25 minutes to load, about 15 to run |
| `slot.sh` | The same in one hold of the lock on the cards, 44 minutes at most: llama.cpp, or Maya if the model does not fit llama.cpp, which it says before it reads anything. If llama.cpp crawls (under 5 tok/s for a stream of code) Maya takes over too, and only then the slot may last 74 minutes |
| `llama-record.patch` | For llama.cpp: writes down each batch's rows, and which experts every row picked while `<record>.on` exists |
| `picks.py` | Reads that record: speeds, drafts kept by text and depth, what share of picks the hottest 43% and 72% of experts take, time a pass |
| `uncache.py` | Gives the model files' pages in the file cache back after the load: left there, they had the kernel compact memory without end |
| `quality.sh`, `quality_side.sh`, `quality_gate.py`, `model-settings.yml` | The quality trial: Aider's Polyglot benchmark with the settings of the recorded Qwen and Nano runs |
| `prompts.py`, `interleave.py` | The fixed texts; memory spread over both sockets. Flash's template cannot switch thinking off, so the timed texts begin behind an empty thought: they are code and prose from the first token |
| `rehearse.sh`, `stand_in.py` | Either kit without cards, against a small random model with Flash's exact layout |

**Needs.** The 243 GB of files, read over the network (22 to 24 minutes at 170 to 190 MB/s; from a second NVMe drive it would be two or three, and
the trial could stop and go on between other work). On six cards about 130 GiB of host memory for the experts that do not fit in VRAM. No copy on
the GPU host's disk. For llama.cpp a 32 GB card last (`CARDS`): it puts the draft block, the head and every layer whose experts stay in RAM there.

**llama.cpp's build.** Commit 3ea58b12 with 67c5ad3dd5 on top (before it, every rejected draft cost a second pass) and the patch: `cmake
-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF`, targets `llama-server ggml-cuda
ggml-cpu`. **Maya's:** project-maya pull request 1979 at d03d170c, `-DMAYA_NEMOCHONK_ONLY=ON -DMAYA_ENABLE_CUDA=ON -DNC_CUDA_ARCHITECTURES=70`. It
drafts only while it serves one conversation.

## The quality trial

Six exercises at a time, in the bench's fixed order, mixed by language. The server stays up for the whole night, so the slow load happens once.
An exercise that is done stays done: the next night goes on from there. After the load comes a short speed check, which prints how long 60, 120
and 225 exercises will take. The first 20 minutes record the experts' picks.

**The rule, set before the first run.** Qwen v31 has 49 of the first 60 right within two tries, Nano 43.

| After | Stop if at most | As good as Qwen, stopped anyway | At Nano's level, stopped |
|---|---|---|---|
| 60 exercises | 42 right | 2 in 100 | 44 in 100 |
| 120 | 88 right | 1 in 200 | 81 in 100 |

It never stops early for success: Flash has to reach Qwen's 84.4% on all 225, and is compared with DeepSeek on the same exercises. Two exercises
(`javascript/affine-cipher`, `javascript/resistor-color-trio`) cannot pass in the image for any model; they count against every model alike.

At Nano's 10,300 tokens an exercise the first 60 are 620,000 tokens: five to six hours at 35 tok/s, a night. All 225 would be about 20 hours.

State: both kits passed a rehearsal on a CI machine with the engines on the CPU (`rehearse.sh`), the trial with a stand-in for the bench's own script and
Aider's image. **The speed test has run on six cards** (23 December, llama.cpp; results in docs/flash.md): 27 minutes to load, 15 to measure. Maya's arm was not needed. The quality trial has not run.
