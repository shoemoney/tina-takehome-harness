"""
Turn the best program of a run into the take-home submission:
  $TAKEHOME/perf_takehome.py   (only build_kernel is replaced)
  $TAKEHOME/tina_kernel.py     (the program + tuned knob values; its header says who wrote it)
  $TAKEHOME/kir.py, kopt.py    (the harness backend, vendored)
The tests/ folder is never touched.

  python3 make_submission.py RUN_NAME [candidate_id] [--noopt] [--author TEXT]
  python3 make_submission.py --file program.py [--noopt] [--author TEXT]
"""
import json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("TAKEHOME") or os.path.join(os.path.dirname(HERE), "original_performance_takehome")
if not os.path.isfile(os.path.join(REPO, "perf_takehome.py")):
    sys.exit(f"take-home not found at {REPO}: set TAKEHOME to the original_performance_takehome folder (needs perf_takehome.py)")

if len(sys.argv) < 2 or sys.argv[-1] == "--author":
    sys.exit(__doc__.strip())
run = sys.argv[1]
OPT = "--noopt" not in sys.argv
AUTHOR = sys.argv[sys.argv.index("--author") + 1] if "--author" in sys.argv else None
if run == "--file":                      # python3 make_submission.py --file program.py [--noopt] [--author TEXT]
    c = {"path": os.path.abspath(sys.argv[2]), "id": os.path.basename(sys.argv[2]), "cycles": "?"}
    SOURCE = f"Source: file {os.path.basename(sys.argv[2])!r}."
    PROVENANCE = AUTHOR or "not stated (use --author to record who wrote it)"
else:
    led = [json.loads(l) for l in open(os.path.join(HERE, "runs", run, "ledger.jsonl"))]
    ok = [c for c in led if c["ok"]]
    args = [a for a in sys.argv[2:] if not a.startswith("--") and a != AUTHOR]
    c = min(ok, key=lambda c: (c["cycles"], c["id"])) if not args else next(x for x in led if x["id"] == int(args[0]))
    c["path"] = os.path.join(HERE, "runs", run, "cands", os.path.basename(c["path"]))  # ledger paths may be stale
    SOURCE = f"Source: {run!r} candidate {c['id']}."
    PROVENANCE = AUTHOR or ("the hand-written seed program" if c.get("op") == "seed" else "Tina's output, verbatim")
src = open(c["path"]).read()
knobs = json.load(open(c["path"] + ".knobs.json")) if os.path.exists(c["path"] + ".knobs.json") else {}

shutil.copy(os.path.join(HERE, "kir.py"), os.path.join(REPO, "kir.py"))
shutil.copy(os.path.join(HERE, "kopt.py"), os.path.join(REPO, "kopt.py"))
open(os.path.join(REPO, "tina_kernel.py"), "w").write(f'''"""
Kernel program from the Tina test-time-compute harness (Tina = Qwen4-35B-A3B, local).
{SOURCE}

Who did what:
  * `build` below: {PROVENANCE}.
  * `kir`  = harness backend written by Claude Fable: scheduler, scratch allocator.
  * `kopt` = optimizer passes written by Claude Fable (range analysis, affine/xor constant folding,
             lowering small-range gathers into lookups).  USE_KOPT = {OPT}.
  * `KNOBS` = values found by the harness knob tuner (automatic search).
"""
import types
import kir

USE_KOPT = {OPT}
KNOBS = {knobs!r}

# ---------------- kernel program ----------------
{src}
# ---------------- end of kernel program ----------------


def build_instrs(forest_height, n_nodes, batch_size, rounds):
    from problem import HASH_STAGES
    P = types.SimpleNamespace(forest_height=forest_height, rounds=rounds, batch_size=batch_size, n_nodes=n_nodes,
                              forest_values_p=7, inp_indices_p=7 + n_nodes, inp_values_p=7 + n_nodes + batch_size,
                              HASH_STAGES=list(HASH_STAGES), VLEN=8)

    def knob(name, default, choices):
        choices = list(choices)
        v = KNOBS.get(str(name), default)
        return v if (v in choices or v == default) else default
    P.knob = knob
    k = kir.K()
    build(k, P)
    if USE_KOPT:
        import kopt
        k = kopt.optimize(k, KNOBS)
    instrs, _ = kir.compile_best(k)
    return instrs
''')
pt = open(os.path.join(REPO, "perf_takehome.py")).read()
a = pt.index("    def build_kernel(")
b = pt.index("BASELINE = 147734")
pt = pt[:a] + '''    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        The kernel is described as dataflow in tina_kernel.py (its header says who wrote it) and
        compiled to machine instructions by the kir backend (scheduling + scratch allocation).
        """
        from tina_kernel import build_instrs

        self.instrs = build_instrs(forest_height, n_nodes, batch_size, rounds)

''' + pt[b:]
open(os.path.join(REPO, "perf_takehome.py"), "w").write(pt)
print(f"submission written from run {run} candidate #{c['id']} ({c['cycles']} cycles)")
print(subprocess.run("git diff --stat origin/main tests/ | tail -1; python3 tests/submission_tests.py 2>&1 | grep -E 'CYCLES|Speedup|Ran|OK|FAILED|Error' | sort | uniq -c",
                     shell=True, cwd=REPO, capture_output=True, text=True).stdout)
