# A request to the CPU behind one release (`FNX_DS41_ONE_FENCE=1`)

A stage's asking card writes a request into page-locked host memory: the rows, the entries, the head, and last the request's number. The host takes it as soon as it sees the number. So every byte has to be there before the number is.

Until now each thread that wrote some of the request fenced at system scope first, then the router's last block did, then its first thread, and then came the number: up to four waits for the bus in a row. With this setting only the number is released at system scope. This page shows why that is enough. Reviewed by Codex on 24 December 2026: the argument holds for both forms, for windows queued behind each other, and for the answer's way back. The test (`ds41_kern_test order`, `ds41_share_test N fence`) cannot show it: a missing fence need not show on a given machine.

Section numbers are those of chapter 8, "Memory Consistency Model", of NVIDIA's *Parallel Thread Execution ISA* (read on 24 December 2026).

## What is used

| | Rule | Where |
|---|---|---|
| R1 | A thread's operations are in program order, and program order is part of base causality order. | 8.9.1, 8.9.5 |
| R2 | A `bar.sync` synchronizes with every other thread's `bar.sync` on the same barrier. | 8.9.4 |
| R3 | A fence followed by a strong write to M is a release pattern on M, and so is a release operation on M. It covers what comes **before the pattern's first instruction**, also from other threads, by transitivity. | 8.8 with its footnote |
| R4 | A strong read of M followed by a fence is an acquire pattern on M, and so is an acquire operation on M. | 8.8 |
| R5 | A release pattern synchronizes with an acquire pattern if its write comes before the other's read in observation order, and the first operation of the one and the last of the other are morally strong. Observation order goes through atomic read-modify-writes. | 8.9.2, 8.9.4 |
| R6 | Two operations are morally strong if both are strong, each has a scope that includes the other's thread, and, for memory operations, they overlap completely. | 8.7 |
| R7 | Base causality order is transitive ("cumulativity"). It does not matter that its links have different scopes: each link has to be right for its own two threads. | 8.9.5 with its footnote |
| R8 | If a write comes before a read of the same address in base causality order, the read returns that write or a later one. | 8.9.5, 8.10.1, 8.10.6 |
| R9 | On `sm_70` `membar.gl` is a `fence.sc.gpu`. An `atom` without qualifiers is relaxed at the scope of the card. | `membar`, `atom` |

The host is part of the system scope (8.5). It reads the number with an acquire load, 4 aligned bytes as they were written. It reads the request at the same virtual address at which the card wrote it, so no alias is involved.

## The router alone (`k_route`, from three rows on)

96 blocks of 256 threads. Each writes a share of the rows into the slot and makes four experts' logits. The block that counts last goes on alone.

| Step | Block | Thread | Operation | Comes after the step before by |
|---|---|---|---|---|
| 1 | each | each | writes its share of the rows (host memory) and the logits (the card's) | |
| 2 | each | each | `bar.sync` | R1 |
| 3 | each | 0 | `membar.gl` | R2 from every thread of the block, R1 |
| 4 | each | 0 | `atom.add` on the counter | R1. Steps 3 and 4 are a release pattern; its first instruction is **behind** the barrier, so it covers the whole block (R3) |
| 5 | the last | 0 | its own `atom.add`, which finds the count complete, then `membar.gl` | an acquire pattern (R4). The counter's additions are one chain in observation order, so every block's step 4 synchronizes with it. Both ends are fences at the card's scope on the same card (R5, R6) |
| 6 | the last | each | `bar.sync` | R1, R2 |
| 7 | the last | each | picks, jobs; writes the entries and (thread 0) the head to the host | R1, R2 over the barriers between |
| 8 | the last | each | `bar.sync` | R1 |
| 9 | the last | 0 | `st.release.sys` of the number | R2 from every thread of the block, R1. By itself a release pattern at system scope (R3) |
| 10 | the host | | acquire load that returns the number | R5, R6: both strong, both at system scope |
| 11 | the host | | reads head, entries and rows | program order of the host's thread |

By R7 every write of steps 1 and 7 comes before the reads of step 11, and by R8 those see it.

**What the setting leaves out:** the `membar.sys` of each thread that wrote rows (before step 2), that of each thread that wrote entries (before step 8), and thread 0's between steps 8 and 9.

**What it moves:** the block's fence used to be before the barrier, one in each thread. Behind the barrier one is enough. One before the barrier in thread 0 alone would not be: by R3 it would not cover the other threads' writes.

## The layer that the stage's cards share (`k_share`, at one and two rows)

96 working blocks and one for the router's last part. The logits travel as words, and those of the first row of the card's own experts stand for the request's rows as well.

| Step | Block | Thread | Operation | Comes after the step before by |
|---|---|---|---|---|
| 1 | each worker | each | writes its share of the rows (host memory) | |
| 2 | each worker | each | `bar.sync` | R1 |
| 3 | each worker | the card's number | `st.release.sys` of the logit of its first expert, first row, into the card's own memory | R2 from every thread of the block, R1; a release pattern (R3) |
| 4 | the router's | 256 threads by turns | `ld.acquire.sys` of the same word until it is there | R5, R6: 8 aligned bytes, both at system scope |
| 5 | the router's | each | `membar.gl`, `bar.sync` | R1 |
| 6 to 11 | | | steps 6 to 11 above | the same |

**Every worker comes to step 3:** there are 96 of them, and a card has 384 / 4 = 96 or 384 / 2 = 192 experts' logits to make. The source asserts that.

**What the setting leaves out here:** the `membar.sys` of each worker's threads before step 2, and the last two of the table above.

## A card that has flagged an error

Nothing changes there. Whether rows are written, and whether a number goes out at all, still depends on the asking card's own error word (`Publish::err`), read before the first write and once more in the last block. A flagged card releases nothing.

## The slot's next request

A window later the card writes into the same slot again. Two things keep that apart from the request before, and neither depends on the fences left out here:

1. **The wait for the answer.** The host copies the request, computes, and only then releases the answer's number. The card's wait acquires that number before anything behind it in the stream may start. So when the card comes back to the slot, the host is through with it.
2. **The flag that stays.** A card that gives up waiting flags itself in that same launch, before anything behind it starts, and the flag is never cleared for this Engine. A flagged card writes no rows into a slot and releases no number (#69). So after a timeout nobody writes over a request that the host may still be reading.

**The setting therefore needs #69's behaviour.** `route_args` refuses `one_fence` without `Publish::err`, the word that a flagged card is known by.

The host's second look at the number behind its copies (`MbService::serve`) is one more guard, not the reason.

## What the compiler made of it

`k_route<384, 6, true, true>` and `k_share<4, 2>` in the `.ptx`: the barriers, `membar.gl`, the counter's `atom.global.add.u32` and `st.release.sys.u32` stand in the order of the tables. Both ways are in the code, and a flag in the kernel's arguments chooses.

## A false alarm, and what the test does now

On 24 December the order test reported 20,399 of 20,400 requests as incomplete, at one row behind one fence. It had taken the picks of the first request as the pattern for the others, and that first request really had other picks: it was launched right behind the upload of the router's weights, and a `cudaMemcpy` from pageable memory may come back before the last piece has reached the card.

`ds41_kern_test first` tells the two apart. It reads the first request of a new mailbox when its number shows and again when the card is through. On all eight cards, 7,108 mailboxes, half of them behind one fence:

| | in parts when the number showed | other picks than the second request |
|---|---:|---:|
| launched right behind the upload | 0 of 3,578 | 3,361, both forms alike |
| launched after it | 0 of 3,530 | 0 |

The order test now waits for the upload, and its pattern is a request of a card that is through. The engine has always waited.
