# Drafts after a DeepSeek picture

The Q2 card run measured 13.4 tokens/s and zero proposals in 42 picture replies. Text alongside them ran at 35.9 tokens/s. The draft ring lacked the picture rows because the target skipped DSpark's taps and seed for those windows. Solo and batch generation also skipped both the head and lookup for every lane that held a picture.

With `FNX_DS41_VISION_DRAFTS=1`, seed the picture's real target residuals from layers 37–39 into the drafter at their original positions. The seed takes residuals and lane positions. The proposal pass embeds the next text anchor and the four usual noise tokens. The Markov chain starts from that text anchor. Lookups use text after the last picture. Truncate either proposal before a native image token or a synthetic picture row ID. The target uses its ordinary text check window with the original picture K/V behind it. It commits only verified rows. Greedy output must match target-only decoding. Sampled decoding keeps the target distribution.

Picture reads keep their existing windows, including checkpoint splits. A seed joins the head stream before the window completes. The draft rings already travel with live checkpoints and parked state. A stopped read still finishes to its required boundary or rolls back before drafting. The switch is off by default.

## First word

The 194-row picture is read in at least 13 target windows of at most 16 rows. The earlier long Q2 run took about 2.9 seconds of target read time for 968 image rows, roughly 0.58 seconds for 194 rows at the same rate. That rate is an estimate for the mixed workload. The measured 1.5 seconds to the first word also includes scheduling, the final prompt row and any encoder work on a cache miss. Compare the encoder time on a miss and a hit with the engine's prompt and first-token times to attribute the rest. The full-screen encoder took 2.18 seconds with bounded FP32 attention and 0.74 seconds with flash attention on V100. Those are screenshot measurements.

For the encoder, keep bounded FP32 as the reference and fallback. A fused kernel can use FP32 online softmax and value accumulation without materializing the score matrix. Retain the bounded path for shapes and arithmetic outside its validated range. Consider the faster half path only where precision has been established against the reference, including low-norm, nearly uniform and high-range patches. A finite half result cannot establish that by itself. The encoder and picture bulk reads are separate work.

## Next card slot

Use the Q2 ten-lane `join8c-vision-gate3` bundle. Run `join8c-cards.sh` once inside a 720-second bench hold. The wrapper clears the previous verdict and verifies the staged release and proof executables before either load.

A takes about 5½ minutes including two Q2 loads, with a 430-second deadline. It compares the running revision with the candidate at matched expert widths and residency. Five short texts and an 8,192-token agent prefix must give identical F32 logits and greedy IDs. The four-lane served text panel uses fixed zero drafts in both loads so the timed planner cannot influence that comparison.

B reuses the candidate and restores its normal batch planner. It has at least 265 seconds before the 695-second work deadline. The drafts-off arm must pass the solo image checks and the six-text/two-picture mixed run before the on arm begins. Each arm compares a live two-picture prefix with the same prefix restored from host memory. The prefix ends just after the second picture and within the drafter's look-back of the next reply. The probe compares the actual saved and loaded DSpark ring as well as emitted IDs and counts.

- The greedy control sends the same text with speculation enabled and disabled. The first differing token's target-only gap sets the allowance, with a hard cap of 0.10 logits. That rounds down the measured p95 of 0.1013 in the Q2 short-read gate `1226-124107-gate` (`turns.txt` and `long.txt`, served versus moved residency). The measurement is the absolute change in the top-two gap over the 53 of 2,080 forced rows where the served top token had at most 1.25:1 odds over the runner-up. A wider control split leaves B `OPEN`. Each picture reply is judged at its first difference. The drafted token must be the target-only runner-up within the control margin. If the control agrees exactly, any image difference fails.
- Each enabled pictured solo reply needs at least 50 DSpark offers and both an accepted and a rejected DSpark proposal. The report counts lookup separately. The off arm must offer zero drafts on pictured lanes. The mixed reports record each stream's rate, pause and lane marker.
- The combined hold omits the optional full screenshot to reserve time for the off arm and restore checks. The standalone vision draft script retains it when time permits.

Serve `join8c-vision-gate3` with the switch on if A and both B arms pass. Use it with the switch off if A and B's off arm pass and B is open or its on arm fails. Every other outcome retains `join8b-lanes10-vision`.
