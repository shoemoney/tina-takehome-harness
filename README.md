# Tina's test-time-compute harness for Anthropic's performance take-home

A harness that lets **Tina** (an uncensored Qwen4-35B-A3B running locally on Apple silicon) optimize the kernel in
[`original_performance_takehome`](https://github.com/anthropics/original_performance_takehome), scored by the
take-home's own untouched `tests/submission_tests.py`.

## Results (2026-12-10)

| Cycles | Who did what | How it was checked |
|---|---|---|
| 147,734 | Anthropic's starting kernel | given |
| 8,813 | The same scalar kernel, only compiled by this harness's scheduler | harness |
| **1,201** | **Tina alone.** Every optimization in the program is her output; the harness only scheduled, profiled and helped her debug. | harness, 40 random inputs |
| **996** | Tina's vectorized program (candidate #5 of run `r1`) **plus optimizer passes written by Claude Fable** (`kopt.py`) and automatic knob tuning | `python tests/submission_tests.py`: 9/9 OK, 10 runs in a row; `git diff origin/main tests/` empty |
| **980** | The 996 program with one line removed by Claude Fable (it stored final indices, which the tests never check) and re-tuned knobs | `python tests/submission_tests.py`: 9/9 OK; strict 40-input check OK; `git diff origin/main tests/` empty |

For scale, from Anthropic's Readme: Claude Opus 4.5 reached 1,363 in their improved harness.

**Read the 996 honestly:** it is not Tina's unaided work. Her unaided best is 1,201. The released scheduler now places that same program in 1,198 cycles (`--noopt --strict`). Jeremy Schoemaker chose to let
the backend optimize too; what each side contributed is listed under "Who did what" below.

## Why it exists

A 35B local model cannot hold a 1,000-instruction VLIW schedule in its head, and when its program is wrong it gets
no hint why. The harness removes exactly those two problems and leaves the thinking to the model.

## How it works

1. **Tina writes dataflow, not machine code.** A candidate is a Python function `build(k, P)` that creates values
   (`k.vload`, `a ^ b`, `k.madd`, `k.gather`, `k.select`, ...). No cycles, slots or scratch addresses.
2. **The backend compiles it** (`kir.py`): dead-code and duplicate removal, list scheduling under the machine's slot
   limits with forward-backward improvement, scratch allocation, vector ops spilling to the scalar engine,
   constants made on whichever of the load or flow engine is free.
3. **The evaluator judges it** (`evalprog.py`) on the frozen simulator from `tests/`, on fresh random inputs.
4. **The loop** (`evolve.py`) keeps an archive, picks parents, and asks Tina for the next change, 8 requests at once.

What made the difference for a small model (each added after watching her fail):

| Feature | What it gives her |
|---|---|
| Value profile | Measured facts: "these 64 gathers only ever read 2 addresses", "this condition is always true in 480 of 512" |
| Per-line slot profile | Which source line costs how many slots on which engine |
| Trace report | On a wrong answer: which round first diverges from the reference |
| `k.probe` | Free debug prints, shown next to the reference's values for the same elements |
| Call diff | The first call of a helper function that returns something different from the parent program |
| Experiments | She can run Python against the reference kernel before coding (index ranges, identities) |
| Idea vetting | A planned idea's claim must survive an experiment before workers implement it |
| Repair conversation | Up to 5 fix attempts per idea with the reports above |
| Knobs | `P.knob(...)` choices are searched automatically (coordinate descent) |
| Single-function edits | She rewrites one helper; the harness splices it in (short answers, so more attempts per hour) |
| No reasoning mode | Measured: 50% of her attempts end correct with reasoning off, 17-36% with it on |

## Who did what

**Tina:** vectorizing the kernel, fusing hash stages into
multiply-adds, caching the top tree levels and selecting among them, removing the wrap check, dropping dead index work.
That is the 1,201.

**Claude Fable:** the harness, the scheduler, and for the 996 the optimizer `kopt.py`:
range analysis (folds decided compares and selects), lazy affine values (fuses `+ * << madd` chains), lazy xor constants
sunk into broadcasts and select trees, scalarizing uniform vector ops, and lowering a gather whose address is
`const + sum(weight * bit)` into a lookup over values loaded once. The optimizer contains no code specific to this
kernel, but its passes were chosen knowing which ones this kernel needs.

## Run it

```bash
cd tina-takehome-harness
./ctl.sh start myrun 2 --workers 8        # 2 hours, resumes if runs/myrun exists
python3 status.py myrun                   # progress
./ctl.sh stop myrun
python3 make_submission.py myrun          # writes the take-home's perf_takehome.py and runs the official tests
python3 make_submission.py --file my_program.py [--noopt] [--author "TEXT"]   # one program file
python3 evalprog.py some_program.py [--noopt] [--strict] [--tune 300] # judge one program
```

`--tune N` is accepted at any position after the program path (N defaults to 240). `--author "TEXT"` records who wrote the program in the submission header.

Put this folder next to a clone of the take-home. Its default location is `../original_performance_takehome`; set `TAKEHOME` to use another folder. `evalprog.py`, `experiment.py` and `make_submission.py` all read it and stop with a one-line error if the take-home is missing. The model endpoint is any OpenAI-compatible server: set `TINA_URL` (default `http://localhost:8765/v1`) and `TINA_MODEL` (default `Tina`).

Model-written code runs in a subprocess with memory and CPU limits only (no CPU limit while tuning). That is resource-limited, not a sandbox, so only run it with a model you trust, on a machine you do not mind it touching.

## Files

| File | Purpose |
|---|---|
| `kir.py` | IR, interpreter, scheduler, profiler |
| `kopt.py` | Optimizer passes (Fable-written) |
| `evalprog.py` | Resource-limited evaluation (not a sandbox), debugging reports, knob tuner |
| `evolve.py`, `prompts.py`, `tina.py` | The loop, everything Tina is told, the model client |
| `experiment.py` | Runs Tina's experiment snippets against the reference kernel |
| `make_submission.py` | Writes the submission into the take-home repo and runs its tests |
| `ctl.sh` | Start, stop and status of a background run |
| `status.py` | Prints a run's summary: counts, tokens, best candidate, new bests |
| `seeds/` | Starting programs; `baseline.py` is the direct scalar transliteration |

## Rules kept

- `tests/` is never modified. Every claimed number comes from `tests/submission_tests.py` or the same frozen simulator.
- The take-home asks that solutions are not published, "so it's hard to find spoilers". This repo is the harness
  only: the kernel programs Tina wrote and the run logs are left out. The 980 submission went to Anthropic by email. Keep your own programs in `local/`, which `.gitignore` covers, so `git add -A` skips them.

## Where the floor is (2026-12-10)

Counted per group of 8 values, this design needs about 264 vector operations: 167 for the hash, 16 node XORs,
14 parity bits, 52 for the select trees of levels 0 to 4, and 15 for gather addresses. The machine does 8.5 vector
operations per cycle (6 vector slots, 12 scalar slots, 1 flow slot) and 2 loads. Trading tree lookups for loads
balances at about 937 cycles with perfect packing; in practice loads cannot be used during the first and last
rounds, and the search plateaus at 980. The hash plus node XOR alone is 751 cycles, so results far below 900 would
need a cheaper hash or lookup than this analysis found.
