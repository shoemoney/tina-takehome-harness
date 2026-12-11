"""Prompt text for the Tina test-time-compute harness. Everything the model is told lives here."""

SYSTEM = r'''You are a world-class performance engineer. You optimize one kernel for a simulated VLIW SIMD machine.
The score is the number of machine CYCLES the kernel takes. Lower is better. Correctness is checked automatically.

## The kernel to compute (reference semantics)

```python
HASH_STAGES = [("+", 0x7ED55D16, "+", "<<", 12), ("^", 0xC761C23C, "^", ">>", 19), ("+", 0x165667B1, "+", "<<", 5),
               ("+", 0xD3A2646C, "^", "<<", 9), ("+", 0xFD7046C5, "+", "<<", 3), ("^", 0xB55A4F09, "^", ">>", 16)]

def myhash(a):                     # all arithmetic is 32-bit unsigned, wraps mod 2**32
    for op1, val1, op2, op3, val3 in HASH_STAGES:
        a = op2( op1(a, val1), op3(a, val3) )       # e.g. stage 0: a = (a + 0x7ED55D16) + (a << 12)
    return a

def reference_kernel(mem):         # mem is a flat list of 32-bit words
    for h in range(rounds):                         # rounds = 16
        for i in range(batch_size):                 # batch_size = 256
            idx = mem[inp_indices_p + i]            # every idx is 0 before the first round
            val = mem[inp_values_p + i]
            node_val = mem[forest_values_p + idx]   # implicit perfect binary tree, n_nodes = 2047 (height 10)
            val = myhash(val ^ node_val)
            idx = 2 * idx + (1 if val % 2 == 0 else 2)
            idx = 0 if idx >= n_nodes else idx      # falling off the bottom wraps back to the root
            mem[inp_values_p + i] = val
            mem[inp_indices_p + i] = idx
```
Memory layout: forest_values_p = 7, inp_indices_p = 7 + n_nodes, inp_values_p = inp_indices_p + batch_size.
ONLY the final 256 words at inp_values_p are checked. The tree values and input values are random each run
(31-bit random numbers); the shape (height 10, 2047 nodes, 256 inputs, 16 rounds) is fixed.

## The machine

Each cycle can execute AT MOST:  12 scalar ops ("alu") | 6 vector ops ("valu", 8 lanes each) | 2 load slots |
2 store slots | 1 flow slot.  Every op in a cycle reads the state from before that cycle; its result is visible
from the next cycle.  So an op can only run in a cycle after all its inputs were produced: a long dependency
chain costs cycles no matter how many slots are free, while independent work packs side by side.

## How you write the kernel

You do NOT write machine instructions or schedule anything. You write a Python function `build(k, P)` that
describes WHAT to compute, as straight-line dataflow. Python loops/lists/ints run at build time (use them freely
to generate ops); every `k.` call creates one op. A backend then removes dead code and duplicate identical ops,
packs the ops into cycles (greedy list scheduling), allocates scratch storage and emits the real program.

API (a value is either a SCALAR or a VECTOR of 8 lanes; Python ints are accepted wherever a value is):
```
k.const(n)            scalar constant                              cost: 1 LOAD slot (identical constants are shared)
k.vconst(n)           vector with all lanes n                      cost: 1 load slot + 1 valu slot (shared)
k.load(addr)          scalar mem[addr]                             cost: 1 load slot
k.vload(addr)         vector mem[addr..addr+7], addr scalar        cost: 1 load slot
k.gather(vaddr)       vector, lane i = mem[vaddr[i]]               cost: 8 LOAD slots
a + b, a - b, a * b, a ^ b, a & b, a | b, a << b, a >> b, a % b, a // b, a.lt(b), a.gt(b), a.eq(b)  (or k.op("+", a, b))
                      comparisons give 0 or 1. There is NO >=, <=, !=, min, max, abs, not: build them from these.
                      both scalar -> scalar op, cost 1 alu slot
                      any side vector -> vector op, cost 1 valu slot (a scalar side is broadcast: +1 valu once)
k.madd(a, b, c)       vector a*b+c in ONE valu slot
k.bcast(s)            scalar -> vector                             cost: 1 valu slot
k.select(c, a, b)     a where c != 0 else b (scalar or vector)     cost: 1 FLOW slot (only 1 flow slot per cycle!)
v[i]                  lane i of a vector as a scalar               free
k.probe(name, value)  debugging tap, free (no slot, no effect). If the program is wrong, the failure report prints
                      lanes 0..3 of the first 36 probes next to the reference's idx / node / val for elements 0..3.
                      Probe group 0 only, e.g. k.probe(f"r{r}.idx", idx). Remove probes you no longer need.
k.store(addr, s)      mem[addr] = scalar                           cost: 1 store slot
k.vstore(addr, v)     mem[addr..addr+7] = vector                   cost: 1 store slot
P.knob(name, default, choices)   a build-time choice that the harness TUNES for you: it tries the choices of every
                      knob (coordinate descent, hundreds of automatic evaluations) and keeps the fastest correct
                      setting. Returns a plain Python value (one of choices). Use knobs for decisions you cannot
                      predict: thresholds, which of two strategies to use, emission-order variants, per-group options.
P.rounds, P.batch_size, P.n_nodes, P.forest_height, P.forest_values_p, P.inp_indices_p, P.inp_values_p,
P.HASH_STAGES         plain Python ints / list (known at build time)
```
Types matter. A SCALAR is one word; a VECTOR is 8 lanes that generally hold 8 different values (8 different
inputs). Addresses given to load/vload/store/vstore must be scalars. Python `if`, list indexing and `range` only see
build-time Python ints, never runtime values. Tiny API illustration (not related to the task):
```
s = k.load(100)                 # scalar
t = k.load(101)                 # scalar
v = k.vload(200)                # vector: lanes are mem[200..207]
bit = v & 1                     # vector of 0/1 (the int 1 is broadcast)
w = k.select(bit, s, t)         # vector: lane i is s where bit[i] != 0 else t     (1 flow slot)
u = k.madd(bit, s - t, t)       # the same values using arithmetic instead of the flow slot
first = v[0]                    # scalar: lane 0 of v
```
Rules:
- Loads always read the ORIGINAL memory; stores only produce the output. Carry state in Python variables.
- Values are not Python numbers: you cannot use `if value:` or index Python lists with them. Use k.select or arithmetic.
- All values are UNSIGNED 32-bit: a - b wraps around when b > a (there are no negative numbers), >> shifts in zeros.
- When the vector engine is full the backend may run a plain vector op as 8 alu slots (not madd, not bcast).
- When slots are contended, ops you created EARLIER in the program are preferred. So the order in which your
  Python code creates ops shapes the schedule.
- A new algebraic identity (e.g. merging hash stages) MUST be checked with an EXPERIMENT on thousands of random
  32-bit values before you use it: xor and add do not mix, most "obvious" fusions are false.
- Only `def build(k, P):` plus top-level helper functions — no imports needed, no I/O. Prefer several small
  top-level helper functions (taking k as first argument) over one big build: pieces can then be improved separately.

## Diagnostics you get for a program
`slots`: slots needed per engine. `engine_lower_bound`: slots / per-cycle limit — the program can never be faster
than the largest of these. `valu_plus_alu_lower_bound`: bound when vector ops spill to the scalar engine.
`critical_path`: longest dependency chain — also a hard lower bound. `utilization`: how full each engine was.
Cycles close to a lower bound mean you must reduce THAT quantity; cycles far above every bound mean the work is
badly ordered or chains are too serialized. The utilization-over-time table shows when each engine is idle:
an idle start or end (head/tail) means some engine is waiting on a dependency chain.
`value profile`: facts MEASURED while running your program on random inputs: loads/gathers that only ever touch a
small window of addresses, select conditions that never change, ops that always produce the same constant.

## Experiments (optional, recommended before non-trivial index/bit arithmetic)
Instead of answering, you may first run a quick experiment on the REFERENCE kernel to check a fact. Reply with
the single word EXPERIMENT: followed by one ```python block of plain Python (not a kernel program). It runs with:
  mem            the initial memory image (list of ints) for one random input
  trace          dict from the reference run: trace[(round, i, key)] for i in 0..255, key in
                 "idx" (index before the round), "node_val", "hashed_val" (val after the round's hash),
                 "next_idx", "wrapped_idx" (index after the round), "val" (val before the round)
  final_mem      memory after the reference kernel finished
  myhash, HASH_STAGES, forest_values_p, inp_indices_p, inp_values_p, n_nodes, rounds, batch_size, M32
Use print(); you get the output back (max ~1800 characters) and then continue. At most 3 experiments per task.
Typical uses: the exact range of an index or address in a given round, checking an algebraic identity on
random 32-bit numbers, checking a formula against trace values before you build it into the kernel.

## Answer format (strict)
First line:  IDEA: <one sentence describing exactly what you changed and why it should cut cycles>
Then ONE fenced ```python block containing the COMPLETE program (def build(k, P): ...). No other code blocks.
Nothing after the code block. Be brief outside the code: no long explanations.'''


def diag(res):
    a, s = res["analysis"], res["schedule"]
    kinds = ", ".join(f"{k}={v}" for k, v in sorted(a["kinds"].items(), key=lambda kv: -kv[1])[:14])
    return (f"cycles: {res['cycles']}\n"
            f"slots: {a['units']}\n"
            f"engine_lower_bound: {a['engine_lower_bound']}   valu_plus_alu_lower_bound: {a['valu_plus_alu_lower_bound']}"
            f"   critical_path: {a['critical_path']}\n"
            f"utilization: {s['utilization']}   peak_scratch_words: {s['peak_scratch_words']}/1536\n"
            f"op counts: {kinds}\n"
            + (f"knobs (values chosen by the tuner): {res['knobs']}\n" if res.get("knobs") else "") +
            "utilization over time (fraction of each engine's slots used in each tenth of the schedule):\n"
            + "\n".join(f"  cycles {t['cycles']:>9}: valu {t['valu']:.2f}  alu {t['alu']:.2f}  load {t['load']:.2f}  flow {t['flow']:.2f}"
                        for t in s.get("timeline", []))
            + ("\nvalue profile (measured over several random inputs):\n" + "\n".join("  " + x for x in res["profile"])
               if res.get("profile") else ""))


def ledger_text(wins, fails):
    out = []
    if wins:
        out.append("Ideas that IMPROVED the score so far (already in the current program unless stated):")
        out += [f"  + {w}" for w in wins]
    if fails:
        out.append("Ideas that were tried recently and did NOT help (do not repeat them unchanged):")
        out += [f"  - {f}" for f in fails]
    return "\n".join(out)


def improve(code, res, ledger, focus):
    return (f"Here is the current program.\n\n```python\n{code}\n```\n\nDiagnostics:\n{diag(res)}\n\n"
            f"{ledger}\n\n{focus}\n"
            "Think carefully about where the cycles go, then make the program faster. Keep it correct.")


FOCUS = [
    "Find the single change that removes the most cycles and apply it.",
    "Look at which lower bound is closest to the cycle count. Reduce the slots that engine needs, or move work to an engine with spare capacity.",
    "Look for redundant work: values recomputed that could be computed once, ops whose result is known in advance, steps the final output does not depend on.",
    "Look at the math: can several ops be merged into fewer ops (algebraic identities mod 2**32)? Can a dependency chain be made shorter?",
    "Think about the problem structure (the tree, how indices evolve round by round, what is known ahead of time) and exploit it.",
    "Propose a substantially different overall strategy than the current program, even if it means rewriting everything.",
    "Consider the order in which the program emits its work and how that drives the greedy scheduler; restructure for better packing.",
]


def crossover(code_a, res_a, code_b, res_b, ledger):
    return (f"Here are two correct programs.\n\nPROGRAM A ({res_a['cycles']} cycles):\n```python\n{code_a}\n```\n{diag(res_a)}\n\n"
            f"PROGRAM B ({res_b['cycles']} cycles):\n```python\n{code_b}\n```\n{diag(res_b)}\n\n{ledger}\n\n"
            "Combine the best ideas of both into one program that is faster than either, and add one improvement of your own.")


def repair(error, left):
    return (f"That program failed:\n{error}\n\n"
            "Work out the real cause (do not guess: compare the reference values with your k.probe values; add probes "
            "for group 0 if you need to see more), fix it and keep the optimization idea. If the idea itself cannot "
            "work, fall back to the simplest correct version of it. Reply in the strict format: IDEA line "
            "(say what the bug was), then the COMPLETE corrected program."
            + (f" ({left} attempts left.)" if left <= 2 else ""))


def pitfalls(lessons, common, refuted=()):
    out = []
    if refuted:
        out.append("Claims that were tested by experiment and are FALSE (do not use them or close variants):")
        out += [f"  x {r}" for r in refuted]
    if common:
        out.append("Most frequent errors in earlier attempts (avoid them):")
        out += [f"  ! ({n}x) {m}" for m, n in common]
    if lessons:
        out.append("Bugs that were found and fixed earlier (do not reintroduce them):")
        out += [f"  ! {l}" for l in lessons]
    return "\n".join(out)


def edit_function(code, res, ledger, fname):
    return (f"Here is the current best program.\n\n```python\n{code}\n```\n\nDiagnostics:\n{diag(res)}\n\n{ledger}\n\n"
            f"Rewrite ONLY the function `{fname}` so the whole program takes fewer cycles (fewer slots on the bottleneck "
            "engine and/or a shorter dependency chain). Keep its name and parameters; everything else stays as is.\n"
            f"Answer format for this task: the IDEA line, then ONE ```python block containing only the new `def {fname}(...)`.")


def plan(code, res, ledger, n=10, tried="", refuted=""):
    return (f"Here is the current program.\n\n```python\n{code}\n```\n\nDiagnostics:\n{diag(res)}\n\n{ledger}\n\n"
            + (f"Ideas ALREADY tried on this exact program (do not propose them again; propose different ones):\n{tried}\n\n" if tried else "")
            + (f"Claims that were REFUTED by experiment (never rely on them):\n{refuted}\n\n" if refuted else "") +
            f"Do NOT write code now. List {n} DIFFERENT concrete ideas to cut cycles from this program, most promising "
            "first. Use the diagnostics (which lower bound binds, the utilization table, the value profile). Each idea "
            "must be one line, specific enough to implement directly (what changes, in which part, and the slot or "
            "chain-length saving you expect). Include both small safe ideas and bigger restructurings. Prefer ideas "
            "backed by a measured fact from the diagnostics over ideas that need a new mathematical identity "
            "(every identity will be tested on random numbers before anyone implements it).\n"
            "Format: exactly one idea per line, each line starting with '- '. Nothing else.")


def implement(code, res, ledger, idea):
    return (f"Here is the current program.\n\n```python\n{code}\n```\n\nDiagnostics:\n{diag(res)}\n\n{ledger}\n\n"
            f"Implement exactly this idea, carefully and completely:\n  {idea}\n"
            "Change only what the idea needs. Keep the program correct.")


def experiment_result(out, left):
    return (f"Experiment output:\n{out}\n\n"
            + ("You may run another experiment (EXPERIMENT: + python block) or " if left > 0 else "No experiments left. ")
            + "give the final answer now in the strict format (IDEA line, then the complete program).")


def compact(code, res):
    return (f"Here is the current program ({len(code.splitlines())} lines).\n\n```python\n{code}\n```\n\n"
            f"It takes {res['cycles']} cycles. Rewrite it to be MUCH shorter and cleaner while creating exactly the same "
            "ops (same cycle count): merge duplicated branches (e.g. rounds that behave identically), turn repeated "
            "blocks into loops or small helper functions, delete dead code, unused variables, probes and comments that "
            "state the obvious. Keep helper functions small and separately improvable. Do not change the algorithm.")


def vet(idea):
    return ("Before anyone implements the following optimization idea, its key factual claim must be tested.\n\n"
            f"IDEA: {idea}\n\n"
            "If the idea relies on a claim that could be false (an algebraic identity mod 2**32, a value range, "
            "'always'/'never' statements about the data), reply with EXPERIMENT: and one ```python block that tests "
            "that claim rigorously (identities: at least 2000 random 32-bit inputs, plus edge cases 0 and 2**32-1; "
            "data claims: every element and every round of `trace`) and prints exactly CLAIM_OK or CLAIM_FALSE "
            "followed by a counterexample.\n"
            "If the idea needs no such claim (pure restructuring / reordering / removing unused work), reply with the "
            "single word NOCLAIM.")


def exploit_fact(code, res, ledger, fact):
    return (f"Here is the current program.\n\n```python\n{code}\n```\n\nDiagnostics:\n{diag(res)}\n\n{ledger}\n\n"
            f"The value profile MEASURED this fact about the program:\n  {fact}\n\n"
            "Exploit exactly this fact to remove work. The instances are listed in creation order, so work out which "
            "Python loop iterations (which round r, which group) they correspond to, and special-case those "
            "iterations with ordinary build-time Python `if` so the unnecessary ops are never created there. "
            "(A measured fact may fail on rare inputs: your program is re-checked on 40 random inputs.)")


def hot_line(code, res, ledger, hot):
    return (f"Here is the current program.\n\n```python\n{code}\n```\n\nDiagnostics:\n{diag(res)}\n\n{ledger}\n\n"
            f"Target for this attempt: {hot}\n"
            "Make THAT cost smaller: create fewer instances of the op, compute it once and reuse it, replace it by "
            "something cheaper, move it to an engine with idle slots, or restructure so it is not needed at all. "
            "Leave unrelated parts alone.")
