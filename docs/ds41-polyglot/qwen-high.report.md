## Scores

**All exercises: the 225 that all of them have done.**

|  | Qwen, high |
|---|---|
| right on the first try | 105 (46.7%; 40 to 53) |
| right within two | 194 (86.2%; 81 to 90) |
| tokens an exercise: median, mean, nine in ten within | 18974, 20003, 37485 |
| the model's seconds an exercise: median, mean | 290, 306 |
| edits it could not read; tests timed out | 1; 0 |

**Without C++: the 199 that all of them have done.**

|  | Qwen, high |
|---|---|
| right on the first try | 97 (48.7%; 42 to 56) |
| right within two | 170 (85.4%; 80 to 90) |
| tokens an exercise: median, mean, nine in ten within | 19149, 20007, 36479 |
| the model's seconds an exercise: median, mean | 290, 307 |
| edits it could not read; tests timed out | 1; 0 |

**C++ alone: the 26 that all of them have done.**

|  | Qwen, high |
|---|---|
| right on the first try | 8 (30.8%; 17 to 50) |
| right within two | 24 (92.3%; 76 to 98) |
| tokens an exercise: median, mean, nine in ten within | 16691, 19978, 37485 |
| the model's seconds an exercise: median, mean | 268, 297 |
| edits it could not read; tests timed out | 0; 0 |

| within two, by language | Qwen, high |
|---|---|
| cpp (26) | 24 |
| go (39) | 32 |
| java (47) | 41 |
| javascript (49) | 41 |
| python (34) | 31 |
| rust (30) | 25 |

| wrong after two tries: what the tests said last | Qwen, high |
|---|---|
| wrong in all | 31 |
| did not compile | 11 |
| only the exact wording of an exception, which the tests show a try later than the rest | 4 |
| a quarter of the tests or fewer | 8 |
| more of them, or the output does not say how many there are | 8 |
| ran out of time, or not understood | 0 |

## Qwen, high: where the time goes

225 exercises, 19.3 hours of a worker's time; the server worked 19.1 hours of streams on 347 requests.

| of the streams' time | hours | share |
|---|---|---|
| reading, until the first word | 0.21 | 1.1% |
| thinking | 18.08 | 94.6% |
| answering | 0.82 | 4.3% |
| (of all that, Aider's summaries of its own history) | 0.00 | 0.0% |

| request | number | tokens, mean | of them thinking | hours | share of the time |
|---|---|---|---|---|---|
| first request of an exercise | 225 | 15134 | 94.1% | 14.49 | 75.9% |
| what Aider's lint step reports | 1 | 1298 | 78.6% | 0.01 | 0.0% |
| an edit that did not fit | 1 | 25050 | 98.2% | 0.11 | 0.6% |
| failed tests (second try) | 120 | 8911 | 94.0% | 4.50 | 23.6% |

## Qwen, high: speed and drafts

| text | drafts kept a window | tokens a second, a stream |
|---|---|---|
| thinking | 1.01 | 65 |
| answers | 3.14 | 90 |
| answers in cpp | 2.69 | 97 |
| answers in go | 2.04 | 95 |
| answers in java | 3.71 | 89 |
| answers in javascript | 3.10 | 88 |
| answers in python | 7.23 | 84 |
| answers in rust | 2.76 | 90 |

All of it: 2055363 windows, 1.53 drafts offered a window, 1.08 kept (70.1%). Alone on the engine: 0.0% of the tokens, 11.2% of those windows with lookup drafts.

Prompts: 1861080 tokens, 5.7% of them held, 1754584 read (2388 a second), 142040 of those a second time. Writing beside another request's read: 5.2% of the writing time. Longest pause inside a reply: over 2 s in 2.6% of the requests, over 10 s in 0.6%, at most 20 s. Thinking ended by the server: 75 times.

## Qwen, high: the ten slowest exercises

| exercise |  | time | why |
|---|---|---|---|
| go/counter | right, second try | 14 min | 52918 tokens, 93.0% thinking; thinking ended by the server 2 times |
| java/zipper | right, second try | 14 min | 51001 tokens, 96.5% thinking; thinking ended by the server 2 times |
| javascript/react | wrong | 14 min | 51797 tokens, 95.0% thinking; thinking ended by the server 2 times |
| rust/xorcism | wrong | 14 min | 51119 tokens, 96.2% thinking; thinking ended by the server 2 times |
| rust/scale-generator | wrong | 13 min | 52011 tokens, 94.6% thinking; thinking ended by the server 2 times |
| javascript/alphametics | wrong | 13 min | 53156 tokens, 92.6% thinking; thinking ended by the server 2 times |
| java/book-store | right | 13 min | 50472 tokens, 97.5% thinking; 1 edits that did not fit; thinking ended by the server 2 times |
| rust/dot-dsl | wrong | 13 min | 53558 tokens, 91.9% thinking; thinking ended by the server 2 times |
| rust/decimal | right, second try | 12 min | 51189 tokens, 90.7% thinking; thinking ended by the server 1 times |
| cpp/binary-search-tree | wrong | 12 min | 45336 tokens, 91.6% thinking; thinking ended by the server 1 times |

