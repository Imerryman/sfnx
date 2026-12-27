# Join8d picture bulk retest

Book a ten-minute hold for about six minutes of work, including one Q2 load.
The wrapper stops by 580 seconds. Use the verified join8d proof binary and
worker with the retest scripts. The earlier card slot already checked text
parity and measured speed.

```bash
cd "$HOME/sfnx-test/ds41-bench"
source b16/cards8.env
export LOCK="$HOME/sfnx-test/gpu-test.lock" CARDS CARDS_N=8 BASE="$PWD/b16" MEM=244g
BUILD="$HOME/sfnx-test/ds41-q2/builds/join8d-retest"
MODEL="$(python3 -c 'import json,sys; args=json.load(open(sys.argv[1]))["args"]; print(args[args.index("--native")+1])' "$BUILD/q2-profile.json")"
flock -w 7200 "$LOCK" serve/hold.sh join8d-retest "$BUILD" 600 "$BUILD/picture-bulk-cards.sh" "MODEL=$MODEL"
```

## Accuracy

The driver draws four synthetic pictures and scores 192 non-repeating
teacher-forced tokens for each. Over all 768 tokens, mean
KL(window, bulk) must be at most 1.5 times mean KL(window, moved window).
Both window arms use 16-row windows. The moved arm must show a changed
residency, and the pinned arms must use the original placement.

The two healthy bulk runs must produce byte-identical FP32 logits for
each picture. Text router bias must change those bytes. The planted Engram
and other-lane faults must each reach three times the healthy pooled mean KL
against the same window reference.

## Resume

For four pictured prompts, stop after the first text bulk chunk and submit
exactly the same prompt again. The trace must show the remaining text through
the picture boundary ran in bulk. Compare against an uninterrupted read at
the original residency and repeat that read at the moved residency. Collect
100 fixed continuation tokens per prompt and the last 256 stored positions
through the picture boundary. Pooled mean KL must stay within 1.5 times the
moved control. Apply the same multiplier to mean and worst relative L2 for
each layer and stored row type. Layer 0 must match byte for byte.

Both comparisons keep the paired NLL limit of 0.005 nat per token plus two
standard errors. The CI rehearsal resamples healthy cases using the measured
short-read spread and checks the planted faults and service decision.

Both verdicts must pass to serve `join8d --vision-drafts --vision-bulk`.
Otherwise serve `join8d --vision-drafts`.
