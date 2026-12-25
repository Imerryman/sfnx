# Round two's final: one set 5.0% faster, and no winner

25 December 2026, eight V100s, times in UTC. Two sets of settings, X and Y, against today's profile (the parent) on one build. Every load plays the same conversations again, prompt for prompt and token for token, so a plain clock says who is faster. How it works: [ds41-bench.md](ds41-bench.md), "Fixed replies" and the paragraphs behind it.

**The verdict by the rules frozen before the first load: nobody wins.** X gets 5.0% more turns done, over both task sets and in every phase. Y can't be told from the parent. Both broke the same one of nine rules, the one on first words.

## The sets

| | Settings over the parent's |
|---|---|
| **X** | `FNX_DS41_CARD_DRAFT=2` `FNX_DS41_TOP_BEHIND=1` `FNX_DS41_NEXT_BEHIND=1` `FNX_DS41_DRAFT_FAST=3` `FNX_DS41_DRAFT_EXPERTS=1` `FNX_DS41_DRAFT_HEADS=4` `FNX_DS41_BULK_CPU_US_MID=0,80,10,4096` |
| **Y** | `FNX_DS41_ANSWER_SHARE=1` `FNX_DS41_DRAFT_HEADS=2` |

## Turns an hour, load by load

Set one has replies as they come (up to 1,000 tokens) and 30 counted turns an agent, set two replies as long as real agents wrote (up to 4,000 tokens) and 10. All 12 loads count: every reply came from the recording, every request ended, the running engine had the frozen settings.

| Set | | Load | Four agents | Six | Two | One |
|---|---|---|---:|---:|---:|---:|
| one | parent | 1 | 3,761 | 3,519 | 3,025 | 1,506 |
| one | parent | 2 | 3,757 | 3,495 | 2,978 | 1,500 |
| one | **X** | 1 | 3,955 | 3,599 | 3,131 | 1,590 |
| one | **X** | 2 | 3,952 | 3,685 | 3,123 | 1,595 |
| one | Y | 1 | 3,814 | 3,495 | 3,016 | 1,518 |
| one | Y | 2 | 3,772 | 3,463 | 2,975 | 1,502 |
| two | parent | 1 | 1,159 | 1,047 | 998 | 1,743 |
| two | parent | 2 | 1,132 | 1,059 | 1,002 | 1,756 |
| two | **X** | 1 | 1,200 | 1,118 | 1,057 | 1,823 |
| two | **X** | 2 | 1,211 | 1,099 | 1,053 | 1,799 |
| two | Y | 1 | 1,142 | 1,059 | 1,015 | 1,748 |
| two | Y | 2 | 1,144 | 1,057 | 1,001 | 1,742 |

| Against the parent | One: four, six | One: score | Two: four, six | Two: score | **Both** |
|---|---|---:|---|---:|---:|
| **X** | +5.2%, +3.9% | +4.7% | +5.3%, +5.3% | +5.3% | **+5.0%** |
| Y | +0.9%, -0.8% | +0.3% | -0.2%, +0.5% | 0.0% | +0.2% |

One load is off by 0.52% in these loads, 0.45% in the calibration. Two sides count as told apart from 0.62% on over both task sets.

## The rules

| Rule | X | Y |
|---|---|---|
| Two agents not over 2% slower | kept: +4.2%, +5.5% | kept: -0.2%, +0.8% |
| One agent not over 2% slower | kept: +5.9%, +3.5% | kept: +0.5%, -0.3% |
| Nowhere over 4% fewer turns | kept: worst +3.5% | kept: worst -0.8% |
| The slowest agent not over 5% slower | kept: 3.4% faster | kept: +0.3% |
| **First words, 19 in 20, not over 5% later and beyond the loads' scatter** | **broken: set two, four agents, 5.77 to 9.17 s, +59% (±35)** | **broken: the same place, 5.77 to 8.58 s, +49% (±35)** |
| Longest first word not over twice the parent's | kept: 7.6 to 10.6 s | kept: 7.6 to 10.1 s |
| No writer still for over 1.0 s where the parent's isn't | kept: 0.78 s | kept: 0.80 s |
| Answers (below) | kept | kept |
| 128 MiB free on every card | kept: 418 MiB | kept: 418 MiB |

**Answers.** 11,207 words that the model wrote itself in two agents' conversations, read from the first token on:

| Against the parent | Cost, nat a word | Another first choice, in 1,000 words |
|---|---:|---:|
| Allowed | +0.003 | 13.3 |
| X | -0.0008 | 9.4 |
| Y | 0 | 0: the parent's answers at every word |
| Parent after 1,243 moves of experts (the measure) | +0.0005 | 10.3 |
| Parent in chunks of 2,048 rows (judges nobody) | -0.0002 | 10.1 |
| Parent once more | 0 | 0 |

With nine kinds of requests side by side (`mixed.py`) every answer was as the rule wants it, for both.

## The broken rule

In that phase 40 turns count per load, so "19 in 20" is practically the second-longest first word. Two turns decide it: long reads of two agents, 3,609 and 3,394 tokens, about 7 seconds into the phase.

| Load | First word of the one, s | Of the other, s | |
|---|---:|---:|---|
| parent 1, parent 2 | 7.6, 7.6 | 4.1, 4.1 | the second begins just after the first is read |
| Y 2 | 7.7 | 4.4 | the same |
| X 1, X 2 | 10.6, 10.0 | 8.8, 9.5 | the second begins while the first is being read |
| Y 1 | 10.1 | 9.4 | the same |

Y did both, with one build. The rule took its scatter from equal loads, and these meet at the same moments; so it was too narrow for two builds of slightly different speed. That is a weakness of the rule, not a reason to bend it afterwards. **For the next rules:** first words need many starting moments, and their scatter has to come from those.

What speaks against X all the same: its mean first word is later in all six phases with several agents, by 1 to 7%. By kind of turn, with four agents on set two: short turns 1.39 s (parent 1.50), long reads that meet no other 2.73 (2.95), long reads that meet 5.05 (4.11); with six agents these last are level, 5.97 (6.01). A test of this question alone follows, with its rule written first: 16 starting moments, the same for both.

## The referee's two slips

Both were in the first check of the answers, neither touched a contestant, and both were repaired before any scored load.

1. **15:42.** The common load ended as "not measured": the way that reads in chunks of 2,048 rows was refused by the engine beside the parent's settings. It judges nobody. It now asks for the lab's sets by name.
2. **16:06,** found in that load's log before it could cost another one: the judge demands the engine's count of moved experts, and the lab writes it only with `FNX_DS41_CPU_TRACE_CALLS`. Check 1 has it since, the same for everybody; no timed load had it, as the running engines' environments show.

The rehearsals had passed because the stand-in engine took any chunks and always wrote the count. It does as the engine does since. Before the second freeze a small load with every way of the check, parent only, went through the real judge.

Sealing the tables of the failed load, the referee printed checksums and so saw that Y's answers were the parent's, before that check was judged. The decision on the second freeze had been made before. After the score both freezes were compared: all eight tables are the same byte for byte.

## Seals

| | |
|---|---|
| First freeze, 15:05:52 | `530ae7cd64978cfc` |
| Second freeze, 16:30:14 | `478a01185335e3f7`: the same but for the two repairs |
| Plan of the 12 loads, 18:31:54 | `08d18055f2f6a6d6` |
| Build | sfnx `99bef98eb9aba7da`, fnx_run `68de4e9710e00093` |
| Client | script_bench.py `9bc27e43a64ebf4e`, agent_bench.py `9a80d6cbed8a8e26` |
| Scoring | script_score.py `75492e2466b976fe`, answers_judge.py `ce842c9e6bc7b7c2`, fixed_final.py `f4e0df6c7d2f7184` |

Repeated turns behind an agent's counted ones read exactly as many tokens as the first time, in all 36 phases with several agents.
