## Scores

**All exercises: the 80 that all of them have done.**

|  | Qwen, medium |
|---|---|
| right on the first try | 38 (47.5%; 37 to 58) |
| right within two | 67 (83.8%; 74 to 90) |
| tokens an exercise: median, mean, nine in ten within | 1857, 2717, 5816 |
| the model's seconds an exercise: median, mean | 41, 92 |
| edits it could not read; tests timed out | 0; 0 |

| within two, by language | Qwen, medium |
|---|---|
| go (16) | 12 |
| java (19) | 15 |
| javascript (20) | 18 |
| python (13) | 12 |
| rust (12) | 10 |

| wrong after two tries: what the tests said last | Qwen, medium |
|---|---|
| wrong in all | 13 |
| did not compile | 6 |
| only the exact wording of an exception, which the tests show a try later than the rest | 0 |
| a quarter of the tests or fewer | 3 |
| more of them, or the output does not say how many there are | 4 |
| ran out of time, or not understood | 0 |

## Qwen, medium: where the time goes

80 exercises, 2.1 hours of a worker's time; the server worked 2.0 hours of streams on 122 requests.

| of the streams' time | hours | share |
|---|---|---|
| reading, until the first word | 0.53 | 26.2% |
| thinking | 1.09 | 53.6% |
| answering | 0.41 | 20.2% |
| (of all that, Aider's summaries of its own history) | 0.00 | 0.0% |

| request | number | tokens, mean | of them thinking | hours | share of the time |
|---|---|---|---|---|---|
| first request of an exercise | 80 | 1887 | 58.3% | 1.17 | 57.4% |
| failed tests (second try) | 42 | 1582 | 72.8% | 0.87 | 42.6% |

## Qwen, medium: speed and drafts

| text | drafts kept a window | tokens a second, a stream |
|---|---|---|
| thinking | 1.54 | 39 |
| answers | 1.80 | 57 |
| answers in go | 2.16 | 70 |
| answers in java | 1.73 | 69 |
| answers in javascript | 1.53 | 54 |
| answers in python | 1.68 | 46 |
| answers in rust | 1.92 | 48 |

All of it: 76462 windows, 2.09 drafts offered a window, 1.64 kept (78.4%). Alone on the engine: 0.1% of the tokens, 70.5% of those windows with lookup drafts.

Prompts: 536009 tokens, 8.0% of them held, 492872 read (688 a second), 40455 of those a second time. Writing beside another request's read: 87.8% of the writing time. Longest pause inside a reply: over 2 s in 23.0% of the requests, over 10 s in 17.2%, at most 37 s. Thinking ended by the server: 0 times.

## Qwen, medium: the ten slowest exercises

| exercise |  | time | why |
|---|---|---|---|
| python/pov | right, second try | 14 min | 12719 tokens, 89.9% thinking |
| go/pov | wrong | 9 min | 10373 tokens, 68.5% thinking |
| rust/bowling | right | 9 min | 5816 tokens, 78.7% thinking |
| javascript/scale-generator | right, second try | 8 min | 4058 tokens, 67.8% thinking |
| python/react | right, second try | 8 min | 4442 tokens, 72.9% thinking |
| javascript/grade-school | right, second try | 6 min | 1339 tokens, 41.5% thinking |
| rust/react | wrong | 5 min | 4280 tokens, 35.0% thinking |
| javascript/transpose | wrong | 4 min | 2566 tokens, 86.3% thinking |
| python/tree-building | right, second try | 4 min | 1731 tokens, 39.4% thinking |
| python/scale-generator | right, second try | 3 min | 8657 tokens, 84.8% thinking |

