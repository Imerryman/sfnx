# Drafts after a DeepSeek picture

The Q2 card run measured 13.4 tokens/s and zero proposals in 42 picture replies. Text alongside them ran at 35.9 tokens/s. The draft ring lacked the picture rows because the target skipped DSpark's taps and seed for those windows. Solo and batch generation also skipped both the head and lookup for every lane that held a picture.

With `FNX_DS41_VISION_DRAFTS=1`, seed the picture's real target residuals from layers 37–39 into the drafter at their original positions. The seed takes residuals and lane positions. The proposal pass embeds the next text anchor and the four usual noise tokens. The Markov chain starts from that text anchor. Lookups use text after the last picture. Truncate either proposal before a native image token or a synthetic picture row ID. The target uses its ordinary text check window with the original picture K/V behind it. It commits only verified rows. Greedy output must match target-only decoding. Sampled decoding keeps the target distribution.

Picture reads keep their existing windows, including checkpoint splits. A seed joins the head stream before the window completes. The draft rings already travel with live checkpoints and parked state. A stopped read still finishes to its required boundary or rolls back before drafting. The switch is off by default.

## First word

The 194-row picture is read in at least 13 target windows of at most 16 rows. The earlier long Q2 run took about 2.9 seconds of target read time for 968 image rows, roughly 0.58 seconds for 194 rows at the same rate. That rate is an estimate for the mixed workload. The measured 1.5 seconds to the first word also includes scheduling, the final prompt row and any encoder work on a cache miss. Compare the encoder time on a miss and a hit with the engine's prompt and first-token times to attribute the rest. The full-screen encoder took 2.18 seconds with bounded FP32 attention and 0.74 seconds with flash attention on V100. Those are screenshot measurements.

For the encoder, keep bounded FP32 as the reference and fallback. A fused kernel can use FP32 online softmax and value accumulation without materializing the score matrix. Retain the bounded path for shapes and arithmetic outside its validated range. Consider the faster half path only where precision has been established against the reference, including low-norm, nearly uniform and high-range patches. A finite half result cannot establish that by itself. The encoder and picture bulk reads are separate work.

## Next card slot

- Use the same Q2 model, resident expert IDs, profile and seeds with the switch off and on. Compare greedy output for text-only requests, a new picture followed immediately by text, and a restored two-image tool conversation.
- Run six text writers alongside two picture conversations. Report tokens/s during pictured replies, proposals and acceptance by lane, first-token time and the longest gap in the text lanes.
- Send a cold full-HD screenshot beside the six writers, then continue the same conversation with the cached picture. Record encoder time, target read time, time to first token, clocked pauses and peak VRAM. Keep the existing encoder row limits.
