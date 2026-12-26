# Drafts after a DeepSeek picture

The Q2 card run measured 13.4 tokens/s and zero proposals in 42 picture replies. Text alongside them ran at 35.9 tokens/s. The draft ring lacked the picture rows because the target skipped DSpark's taps and seed for those windows. Solo and batch generation also skipped both the head and lookup for every lane that held a picture.

With `FNX_DS41_VISION_DRAFTS=1`, seed the picture's real target residuals from layers 37–39 into the drafter at their original positions. The seed takes residuals and lane positions. The proposal pass embeds the next text anchor and the four usual noise tokens. The Markov chain starts from that text anchor. Lookups use text after the last picture. Truncate either proposal before a native image token or a synthetic picture row ID. The target uses its ordinary text check window with the original picture K/V behind it. It commits only verified rows. Greedy output must match target-only decoding. Sampled decoding keeps the target distribution.

Picture reads keep their existing windows, including checkpoint splits. A seed joins the head stream before the window completes. The draft rings already travel with live checkpoints and parked state. A stopped read still finishes to its required boundary or rolls back before drafting. The switch is off by default.

## First word

The 194-row picture is read in at least 13 target windows of at most 16 rows. The earlier long Q2 run took about 2.9 seconds of target read time for 968 image rows, roughly 0.58 seconds for 194 rows at the same rate. That rate is an estimate for the mixed workload. The measured 1.5 seconds to the first word also includes scheduling, the final prompt row and any encoder work on a cache miss. Compare the encoder time on a miss and a hit with the engine's prompt and first-token times to attribute the rest. The full-screen encoder took 2.18 seconds with bounded FP32 attention and 0.74 seconds with flash attention on V100. Those are screenshot measurements.

For the encoder, keep bounded FP32 as the reference and fallback. A fused kernel can use FP32 online softmax and value accumulation without materializing the score matrix. Retain the bounded path for shapes and arithmetic outside its validated range. Consider the faster half path only where precision has been established against the reference, including low-norm, nearly uniform and high-range patches. A finite half result cannot establish that by itself. The encoder and picture bulk reads are separate work.

## Next card slot

Use the Q2 ten-lane bundle and overlay the `vision-draft-card-overlay` artifact from the [card probe workflow](../.github/workflows/ds41-vision-draft-cards.yml). Check `VISION-DRAFT-PROOF.sha256`. The wrapper is installed at the bundle root. It uses the shipping q2-profile.json, card-2 FP32 worker, projector, tokenizer and pictures already in the bundle. Rehearse the wrapper with the bench fixture before putting it under the GPU lock.

```bash
serve/hold.sh vision-drafts "$BUILD" 600 "$BUILD/vision-draft-cards.sh"
# Add SCREENSHOT=1 after the script path if the optional check should run.
```

The proof executable adds idle-only fixture commands in its isolated build. It does one Q2 load with `FNX_DS41_ADAPT=0` and checks that expert residency, widths and move counters agree at the beginning and end. The production executable uses the startup environment switch. Using two production loads would add about 138 seconds at the measured Q2 load time. Budget about seven minutes for the required checks, a 570-second internal deadline, and a ten-minute hold including cleanup. The optional screenshot runs last if at least 70 seconds remain.

- One conversation at a time at temperature 0, with 200 output IDs for each measured reply. Run text, one image with a text suffix, a second image in a tool result with and without parking the prefix, and a stopped bulk read continued with an image before the saved end. Clear the conversation cache at each mode switch. Check the simple image answers as well as the token IDs.
- Log the actual off-arm top two logits at each output. If the text control is identical, any differing ID fails. Otherwise each different ID must be the off run's runner-up with a gap no larger than the gap at the first text-control difference. The proof records those positions alongside the answers. Each pictured solo reply needs at least 50 proposals with both accepts and rejects when enabled and zero when disabled. Restore must reproduce IDs and both counts.
- Run six text writers alongside two picture writers for each mode. Require all eight to emit while they overlap. Check lane markers and picture answers, and report per-stream tokens/s and the longest within-reply pause. With the optional switch, encode a full screenshot while six writers run and test its answer and pauses. The run fails on a DSpark error or changed expert residency. The wire transcripts and per-check results are in the hold's output folder.
