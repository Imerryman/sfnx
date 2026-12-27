# DeepSeek card benchmarks

These tools use separate benchmark run directories. Model files, task inputs, generated replies and raw run logs stay with the operator.

## Placement and first load

The [placement recipe](../data/ds41-start/README.md) rebuilds the bundled expert ranking from condensed route recordings.
`placement.py` accepts decode logs, bulk pick files and other placement files. Its `--check FILE --cards eight --cut 20`
mode reports the experts that fit the example stage layout. The engine decides the actual resident count when it loads.

`serve/ds41/first_hour8.sh cards` writes `$BASE/cards8.env` from the local V100 topology. Set `KNOWN` to the UUID prefixes
of cards already qualified. The optional `accept ACCEPT_BINARY` command requires an external card acceptance
executable that can run in the CUDA container. It takes no arguments for a single card and takes `peer` to check
the links between the last four cards. The launcher also offers `kernels BUILD`,
`load BUILD CUT`, `placement BUILD CUT [START ...]`, and `poly BUILD CUT`. Run from a dedicated benchmark host and
set `BASE` and `LOCK` as in the [GPU test plan](ds41-gpu-test-plan.md). Export `MODELS` with the directory
containing the weights. `first_hour8.sh` reads `CARDS` from `$BASE/cards8.env` and exports both settings to
`hold.sh`. For a direct `hold.sh` invocation, export `CARDS` as well. Use the rehearsal and lock procedure
in the test plan. Put the Python clients required by the chosen work script in `$BASE/bench`, with the front end's Python dependencies
in `$BASE/bench/site` if the image lacks them.

For placement runs put each start at `$BASE/bench/placement/START.bin`. Use `placement_texts.py PROMPTS.json OUT_DIR` to
prepare held-out token files in that same directory. The input JSON supplies arrays `code`, `prose`, and `think` with four
prompts each, two `call` prompts, and a `system` string for tool questions. `placement_table.py RUN...` compares the requests
for cold experts with each start.

`card_checks.sh` is a work script for the DSpark placement, stopped-read, parking, and page-store checks.
Its `PARTS` selects `placement`, `rare`, and `server`. The server part expects `served_steps.py` and `provoke.py` in
`$BASE/bench` and a local repository-text snapshot at `$BASE/bench/agent/repo.json`.

## Agent and offline comparisons

- `agent_bench.py --set DIR --url URL --out RUN PHASE...` runs the agent phases from local `repo.json` and `a.json`
  through `c.json`. Fan-out phases also use `subs.json` and a `close` prompt in `prompts.json`. The returning-reader phases
  use the `note` and `more` prompts in that file. Use `--even` to keep the read lengths comparable.
- `profile_more.sh` and `more_agents.py` replay the six-, eight- and ten-agent phases on one load.
  Pass `PROFILE` pointing to a ten-slot config and put `more_agents.py`, `agent_bench.py`, `served_steps.py`
  and the agent set under `$BASE/bench`.
- `read_lines.py LABEL=RUN[,RUN] LABEL=RUN[,RUN] [LO-HI ...]` compares bulk-read times by prompt length from engine logs.
- `script_bench.py` records and replays equal-work agent turns for a fixed-reply lab build. The `real` and `tiny` recording
  modes use a local `hard.json` array of prompts for long replies. `script_score.py` checks a sealed plan against the run
  artifacts and scores the complete loads. Use the usage text at the top of each file for the manifest and input formats.
- `talk_judge.py RUN META.json [API_FOLDER]` compares sampled replies against reference logits in `.lgr` files.
  `--prove BANK.lgr...` checks the thresholds on sampled text before using the judge on a comparison.
- `whole_cuts.py` prepares cut points for whole-conversation reads. `whole_judge.py` compares those reads against the
  fp32 and alternate-chunk references, using the existing read-gate table format.

## Polyglot

Use an Aider Polyglot image built from the benchmark revision in [the methodology](ds41-polyglot.md#how-the-runs-were-made).
Provide a local `POLY_DIR` with `order.txt` (one `language/exercise` per line) and `model-settings.yml`. Set
`POLY_CPUS` to the benchmark client's reserved CPUs and `POLY_MODEL` to the model name exposed by the server,
prefixed with `openai/`. For the old DeepSeek Q4 example the default model is already set.

`polyglot_side.sh` runs beside the engine in the isolated benchmark container's network. Select runs with
`POLY_RUNS="ds41:high: qwen-medium:medium:80"` on the appropriate engine and set `WORKERS` and `MINUTES`.
Use `NO_TEXT=1` to omit prompt and answer bodies from the recorder. Aider still writes its own local exercise logs.

For Qwen, use `USE_DS41_ENV=0 SHM=6g SIDE=/path/to/polyglot_side.sh` with `hold.sh` and work script
`polyglot_qwen.sh`. Pass `CONFIG=/bench/qwen.json` or a path relative to the build root. Use a two-stage
config with paths available inside the benchmark container, and set the appropriate memory and card layout.
The runner binds the front end to container loopback port 8097 for the client.

`polyglot_dry.sh` rehearses the worker against a fake server. `polyglot_caches.sh` fills or checks the Aider
image's local dependency cache. `polyglot_metrics.sh` prepares tables from the run folders.
`polyglot_report.py` summarizes one run and `polyglot_read.py` compares exercise results across runs.
`polyglot_replies.py` and `polyglot_four.py` support follow-up tries using locally recorded replies.
See the [table definitions](ds41-polyglot.md#the-tables) for the report fields.
