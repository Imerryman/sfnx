# Q2 picture bulk card slot

Plan 15 minutes plus five minutes of contingency. The wrapper stops within
1,150 seconds, leaving 50 seconds for the 1,200-second hold to clean up. It
checks text against the existing join8c proof first, then runs all picture
checks on one join8d load. The text panel compares exact FP32 logits, greedy
tokens and expert placement for five prompts at matched widths.

Use the eight-card bench profile and Q2's first shard as `MODEL`. Set
`BUILD` to the staged gate bundle and register its rehearsal stamp. Keep the
stock and proof binaries, Q2 profile, tokenizer, Python packages, worker,
projector, red-square image and 968-row screenshot from the verified bundle.
The script generates the plan and the second screenshot in `/out`.

```bash
flock -w 7200 "$LOCK" serve/hold.sh join8d "$BUILD" 1200 "$BUILD/picture-bulk-cards.sh" "MODEL=$MODEL"
```

`RESUME` stops an 8,192-row text read more than 2,414 rows before its end and
places a picture 32 rows after the stop. The log must show that those 32 rows
ran in a real bulk read. Compare the revised prompt with an uninterrupted
read using the stored window K/V, compressed rows, index keys and a fixed
continuation. Stored-row mean and worst relative L2 limits are 0.08 and 0.35
for window K/V and 0.12 and 0.50 for compressed rows and keys. The continuation
has a mean KL limit of 0.005 nat. Use `PICTURE_BULK_CHECK=resume` for this check
alone.

`ACCURACY` scores the same fixed continuation after each picture and after a
roughly 968-row text substitute. The picture reference uses 16-row windows.
Pool both pictures' roughly 1,100 token scores. Mean KL must stay within
three times the pooled text bulk-versus-window KL and at most 0.005. Expert
placement stays pinned through those comparisons. Ordinary picture windows
with genuinely moved experts calibrate the tail. The share of rows over 0.1
KL may exceed that control by at most 0.003. Any row over 0.3 fails if the
moved control is at or below 0.1 there.

On each picture's first 192 tokens, healthy bulk uses the absolute KL cap.
Each planted fault (text router bias, active Engram or another lane's rows)
must exceed three times the text calibration for the same 192 tokens and
reach at least three times healthy bulk's mean KL. For the fixed continuation
comparisons, the mean forced NLL increase may be at most 0.005 nat per token
plus two standard errors of the paired token differences. The CI rehearsal
also resamples 200 healthy trials from the measured Q2 read gate
`1226-124107-gate`.

`WINDOWS` and `PICTURE_BULK` check answers and timings in their respective
modes. They run independently of `ACCURACY`. The screenshot asks for label 42.
The 3,000 × 2,000 plan asks for valve tag C4 and drain 17. One writer carries
label 97 to expose cross-lane image mix-ups. All seven mixed streams request
400 tokens. The script checks lane labels and overlapping replies and reports
prefill time, first-word time and pauses. For 968 picture rows the expected
bulk prefill is 0.7–0.9 seconds alone and 1.1–1.5 seconds beside writers,
compared with the earlier 2.9 seconds in windows. Encoder time is separate.

| Verdicts | Service selection |
| --- | --- |
| Text, windows, resume, bulk answers, accuracy and clean engine exit pass | `join8d --vision-drafts --vision-bulk` |
| Text and ordinary picture windows pass, engine exits cleanly, another picture check fails | `join8d --vision-drafts` |
| Text or ordinary picture windows fail, or the engine dies | `join8c-vision-gate4 --vision-drafts` |
