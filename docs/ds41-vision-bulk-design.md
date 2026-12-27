# DeepSeek picture reads and encoder attention

- Feed each homogeneous picture span, up to 1,024 rows, through the ordinary bulk stages. Cut at picture edges, checkpoints, and the configured chunk limit.
- Stage 0 copies the worker's projected rows into its embedding input. Both stages carry the span type with the chunk and select the VL router bias before top-k, including cold experts.
- Keep the same sequential positions, causal and local masks, compression phase, sparse index keys and top-k rules as picture windows. Attention sees preceding text and picture rows in the same lane.
- Keep the synthetic image IDs and row identities in history. Skip both Engram planes for picture chunks, clear reused input planes, and stop text n-grams at the last picture row.
- Initially compute every picture row in every layer. Seed DSpark at the original positions when enabled, and settle both stages before reporting progress or handing the lane back.
- Compare routed IDs, sparse selections, K/V and draft state, target logits, and greedy answers on Q2 and Q4. Include adjacent pictures, cold experts, park/restore, and a second stop before the old read end.
- The 968-row screenshot took 2.9 s in target windows. Q2 text reads near 1,100 rows took 0.69 s at best and 1.1–1.2 s at the median. Expect picture prefill of 0.7–0.9 s alone and 1.1–1.5 s beside six writers, then verify on cards.

- Keep bounded FP32 encoder attention as the baseline and fallback. Fuse tiled QK, stable softmax and PV with FP32 scores, reductions and accumulation wherever the half path lost precision.
- Compare the fused result with bounded FP32 and the official CPU tower per picture. If bit identity is required, preserve reduction order or use the baseline. Gate any half-precision path on row-level evidence.
- Recheck worst-row relative and absolute error and cosine, including low-norm patches, extreme shapes, and the previous outliers. Record peak memory and encoder time separately from model prefill.
- The 968-row screenshot encoder took 2.18 s in FP32. The 0.74 s half path missed the row gate. Approaching its speed with acceptable rows would save up to about 1.4 s on an encoder cache miss.
- Time the same screenshot with warm and cold image caches. Target bulk can help either run; encoder fusion helps misses. The 194-row first-word totals include scheduling and generation.
