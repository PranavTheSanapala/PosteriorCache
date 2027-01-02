# Batches while the gateway is overloaded

Batch requests run when no interactive one waits. That protects chat, but on a gateway that
stays overloaded somebody always waits, and the [soak test](soak.md) left 100 batches unfinished.
How long can they starve, and what does it cost to stop that?

`python benchmarks/batch_overload.py` (a few seconds). **Simulated:** the gateway's own scheduler
on virtual time, 16 slots, fixed call times (a chat answer 0.5 s, a batch line 2 s), chat shed
when it gets no slot within 2 s, and always 64 batch lines waiting or running.

| Chat requests | Batch work has | Chat served | Batch lines done in 15 min | Longest wait of a line |
|---|---|---:|---:|---:|
| 15 a second (half full) | no slot of its own | 100.0% | 3,552 | 19 s |
| 15 a second (half full) | **1 slot after 30 s (default)** | 100.0% | 3,552 | 19 s |
| 15 a second (half full) | 2 slots after 30 s | 100.0% | 3,552 | 19 s |
| 15 a second (half full) | 1 slot at once | 100.0% | 3,550 | 19 s |
| 28 a second (92% full) | no slot of its own | 100.0% | 580 | 142 s |
| 28 a second (92% full) | **1 slot after 30 s (default)** | 99.8% | 590 | 129 s |
| 28 a second (92% full) | 2 slots after 30 s | 95.4% | 882 | 74 s |
| 28 a second (92% full) | 1 slot at once | 99.9% | 588 | 129 s |
| 40 a second (overloaded) | no slot of its own | 76.5% | 16 | 902 s |
| 40 a second (overloaded) | **1 slot after 30 s (default)** | 71.8% | 440 | 158 s |
| 40 a second (overloaded) | 2 slots after 30 s | 67.2% | 864 | 92 s |
| 40 a second (overloaded) | 1 slot at once | 71.7% | 454 | 129 s |
| 12, with bursts of 45 | no slot of its own | 87.2% | 3,421 | 36 s |
| 12, with bursts of 45 | **1 slot after 30 s (default)** | 87.0% | 3,431 | 36 s |
| 12, with bursts of 45 | 2 slots after 30 s | 86.6% | 3,444 | 35 s |
| 12, with bursts of 45 | 1 slot at once | 85.2% | 3,505 | 33 s |

- **Without a slot of their own, batches starve for as long as the overload lasts.** The 16 lines
  that were done had started before chat filled the slots. After that, none.
- **One slot of 16 costs chat 4.7 points while overloaded** (76.5% to 71.8% served), when a
  quarter of chat is being refused anyway. In the other three loads it costs 0.2 points or less.
- **Waiting 30 seconds first** matters in short bursts: giving the slot at once costs chat
  2 points there, waiting costs 0.2.
- **Two slots are not a safe default:** at 92% full they turn a gateway that serves all its chat
  into one that refuses 5%.

So batch work may now hold one slot once its oldest request has waited 30 seconds.
`--batch-min-slots N` changes the number and 0 switches it off. Below 8 slots it is off by
default, because one slot would be more than an eighth of the gateway. An overdue batch request
may also take a slot that `--batch-reserve` keeps for chat.

## On a running gateway

Two gateway processes with 8 slots and the built-in stand-in model, 30 chat requests a second over
HTTP (twice what they can serve), and a batch of 40 lines. **Measured**, one run of each:

| | Before | Now |
|---|---:|---:|
| Batch lines done after 50 s | 0 of 40 | 16 of 40 |
| Cancelling the batch took | not done after 66 s | 20 s |
| Chat served | 52.9% | 51.9% |

The second row was a bug. A batch noticed that it was cancelled, or past its 24 hours, only when
one of its lines got its turn, which under overload never came. Lines in flight now get a
minute to end and are then stopped.

## What to expect

- A batch has 16 lines in flight (`--batch-concurrency`), and under overload each of them waits
  its 30 seconds. So one batch alone gets about 16 lines every 30 seconds through, 46,000 in
  its 24 hours, if they are short enough for one slot.
- `/stats`, `/metrics` (`softmaxx_batch_oldest_wait_seconds`, `softmaxx_batch_overdue_total`) and
  the dashboard show how long the oldest batch request has waited. If that keeps growing, the
  gateway needs more model servers or batches need more slots.
- In front of [a real model](batch-overload-real.md) with 8 slots, the one slot cost chat about 14
  points. There a batch line also slows down the chat answers that run beside it.
