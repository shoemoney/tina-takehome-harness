"""
Evaluate one candidate kernel program (a .py file defining build(k, P)).
Runs in its own process:  python3 evalprog.py candidate.py  -> one JSON object on stdout.

Correctness is ALWAYS judged by the frozen simulator from the take-home's tests/ folder
(read-only, never modified) on fresh random inputs, exactly like tests/submission_tests.py.
"""
import json, os, random, re, sys, time, traceback, types, resource

HERE = os.path.dirname(os.path.abspath(__file__))
TAKEHOME = os.environ.get("TAKEHOME") or os.path.join(os.path.dirname(HERE), "original_performance_takehome")
TESTS = os.path.join(TAKEHOME, "tests")
if not os.path.isfile(os.path.join(TESTS, "frozen_problem.py")):
    sys.exit(f"take-home not found at {TAKEHOME}: set TAKEHOME to the original_performance_takehome folder (needs tests/frozen_problem.py)")
sys.path.insert(0, HERE)
sys.path.insert(0, TESTS)
import kir
import kopt
from frozen_problem import (Machine, build_mem_image, reference_kernel2, Tree, Input, DebugInfo,
                            N_CORES, HASH_STAGES)

STRICT = "--strict" in sys.argv
PARENT = sys.argv[sys.argv.index("--parent") + 1] if "--parent" in sys.argv else None
ONLY = sys.argv[sys.argv.index("--fn") + 1] if "--fn" in sys.argv else None
SHAPE = (10, 16, 256)  # forest_height, rounds, batch_size : the shape the submission tests use
POLICIES = [("order", 0), ("mix", 0.5), ("mix", 1), ("mix", 2), ("mix", 3), ("mix", 5), ("mix", 8), ("height", 0)]


def params(forest_height, rounds, batch_size, knobs=None, declared=None):
    n_nodes = 2 ** (forest_height + 1) - 1
    P = types.SimpleNamespace()
    knobs = knobs or {}

    def knob(name, default, choices):
        """a tunable build-time choice: the harness searches the choices automatically"""
        choices = list(choices)
        if default not in choices:
            choices.insert(0, default)
        if len(choices) > 64:
            raise kir.KError("a knob may have at most 64 choices")
        if declared is not None:
            if len(declared) >= 80 and name not in declared:
                raise kir.KError("at most 80 knobs")
            declared[str(name)] = {"default": default, "choices": choices}
        v = knobs.get(str(name), default)
        return v if v in choices else default
    P.knob = knob
    P.forest_height, P.rounds, P.batch_size, P.n_nodes = forest_height, rounds, batch_size, n_nodes
    P.forest_values_p = 7
    P.inp_indices_p = 7 + n_nodes
    P.inp_values_p = 7 + n_nodes + batch_size
    P.HASH_STAGES = list(HASH_STAGES)
    P.VLEN = 8
    return P


def fresh(seed, shape=SHAPE):
    random.seed(seed)
    forest = Tree.generate(shape[0])
    inp = Input.generate(forest, shape[2], shape[1])
    mem = build_mem_image(forest, inp)
    ref = None
    for ref in reference_kernel2(list(mem)):
        pass
    return mem, ref


def trace_report(k, mem):
    """Which reference intermediate values does the (wrong) program reproduce, round by round?"""
    trace = {}
    for _ in reference_kernel2(list(mem), trace):
        pass
    vals = []
    try:
        kir.interpret(k, list(mem), keep=vals)
    except Exception:
        pass
    vecs = {tuple(v) for v in vals if isinstance(v, list)}
    scal = {v for v in vals if isinstance(v, int)}
    rounds, n = SHAPE[1], SHAPE[2]
    rows, first_bad = [], None
    for key, label in (("node_val", "node value used in the round"), ("hashed_val", "value after the round's hash")):
        cells = []
        for r in range(rounds):
            g = sum(1 for b in range(0, n, 8) if tuple(trace[(r, b + i, key)] for i in range(8)) in vecs)
            if g == 0:
                g = sum(1 for i in range(n) if trace[(r, i, key)] in scal) // 8
            cells.append(g)
            if key == "hashed_val" and g < n // 8 and first_bad is None:
                first_bad = r
        rows.append(f"  {label:<30}: " + " ".join(f"r{r}:{c}" for r, c in enumerate(cells)))
    msg = ("\nDebug aid: how many of the 32 groups of 8 elements have the reference's intermediate value somewhere "
           "in your computation, per round (32 = all correct):\n" + "\n".join(rows))
    fb = first_bad if first_bad is not None else 0
    msg += "\nReference values for elements 0..3 (= group 0, lanes 0..3) on this input:"
    for r in range(max(0, fb - 1), min(rounds, fb + 2)):
        idx = [trace[(r, i, "idx")] for i in range(4)]
        msg += (f"\n  round {r}: idx before round={idx} (address {[x + 7 for x in idx]}), "
                f"node_val={[trace[(r, i, 'node_val')] for i in range(4)]}, "
                f"val after hash={[trace[(r, i, 'hashed_val')] for i in range(4)]}")
    if k.probes:
        msg += "\nYour k.probe values (lanes 0..3), in creation order:"
        for name, vid, lane in k.probes[:36]:
            if vid is None:
                v = f"(python value) {lane!r}"
            else:
                v = vals[vid] if vid < len(vals) else None
                if isinstance(v, list):
                    v = v[lane] if lane is not None else v[:4]
                if v is None:
                    v = "(not computed: program crashed before)"
            msg += f"\n  {name} = {v}"
    else:
        msg += ("\n(No k.probe calls in the program. Add e.g. k.probe(f'r{r}.idx', idx) for group 0 and the "
                "next report will print those values here.)")
    if first_bad is not None:
        prev = "the very first round" if first_bad == 0 else f"rounds 0..{first_bad - 1} look right"
        msg += (f"\n=> the first round whose result is not reproduced is round {first_bad} ({prev}). "
                f"Look at what is special about round {first_bad} in your program "
                "(note: if you keep values in a transformed form on purpose, this table under-reports).")
    return msg


def instrument(src, calls):
    """decorate every function except build with a call recorder (source lines keep their numbers)"""
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    lines = src.splitlines()
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name != "build" and not n.decorator_list:
            ln = n.lineno - 1
            lines[ln] = " " * n.col_offset + f"@__rec__({n.name!r})\n" + lines[ln]
    return "\n".join(lines) + "\n"


def _recorder(calls):
    def rec(name):
        def deco(fn):
            def wrapped(*a, **kw):
                r = fn(*a, **kw)
                if len(calls) < 6000:
                    calls.append((name, a, kw, r))
                return r
            return wrapped
        return deco
    return rec


def load_build(path, calls=None):
    src = open(path).read()
    g = {"__name__": "candidate"}
    if calls is not None:
        g["__rec__"] = _recorder(calls)
        try:
            exec(compile(instrument(src, calls), path, "exec"), g)
            if "build" in g:
                return g["build"]
        except Exception:
            pass
        g = {"__name__": "candidate"}
    exec(compile(src, path, "exec"), g)
    if "build" not in g:
        raise kir.KError("program must define build(k, P)")
    return g["build"]


OPT = "--noopt" not in sys.argv


def build_k(path, shape=SHAPE, knobs=None, declared=None, lines=False, calls=None, opt=None):
    """opt=None: follow the global OPT switch; opt=False: the program exactly as written"""
    k = kir.K()
    if lines:
        k.srcfile = path
    load_build(path, calls)(k, params(*shape, knobs=knobs, declared=declared))
    if OPT if opt is None else opt:
        k.srcfile = None
        try:
            k = kopt.optimize(k, knobs, declared)
        except Exception:
            pass          # optimizer problem: fall back to the program as written
    return k


def _show(x, vals):
    """printable form of a call argument / result given the computed values"""
    if isinstance(x, kir.Val):
        v = vals[x.vid] if x.vid < len(vals) else None
        if v is None:
            return "<not computed>"
        if isinstance(v, list):
            return v[x.lane] if x.lane is not None else list(v)
        return v
    if isinstance(x, (list, tuple)):
        if len(x) > 8:
            return f"<{type(x).__name__} of {len(x)}>"
        return [_show(y, vals) for y in x]
    if isinstance(x, (int, str, bool, type(None))):
        return x
    return f"<{type(x).__name__}>"


def call_diff(path, parent_path, mem, only=None):
    """differential debugging: first call of each helper function whose result differs from the
    same-numbered call of the same-named function in the (correct) parent program"""
    if not parent_path or not os.path.exists(parent_path):
        return ""
    out = []
    try:
        ca, cb = [], []
        ka = build_k(parent_path, knobs=load_knobs(parent_path), calls=ca, opt=False)
        kb = build_k(path, knobs=load_knobs(path), calls=cb, opt=False)
        va, vb = [], []
        kir.interpret(ka, list(mem), keep=va)
        try:
            kir.interpret(kb, list(mem), keep=vb)
        except Exception:
            pass
        names = [n for n in dict.fromkeys(c[0] for c in cb) if any(c[0] == n for c in ca)]
        if only and only in names:
            names = [only] + [n for n in names if n != only]
        downstream = []
        for name in names[:5]:
            A = [c for c in ca if c[0] == name]
            B = [c for c in cb if c[0] == name]
            diff = None
            for i, (x, y) in enumerate(zip(A, B)):
                rx, ry = _show(x[3], va), _show(y[3], vb)
                if rx != ry:
                    diff = (i, x, y, rx, ry)
                    break
            if diff is None:
                note = "" if len(A) == len(B) else f" (but it is called {len(B)} times instead of {len(A)})"
                out.append(f"  {name}: all {min(len(A), len(B))} compared calls return the same values as in the parent program{note}")
                continue
            i, x, y, rx, ry = diff
            ax = [_show(a, va) for a in x[1]] + [f"{k_}={_show(v, va)}" for k_, v in x[2].items()]
            ay = [_show(a, vb) for a in y[1]] + [f"{k_}={_show(v, vb)}" for k_, v in y[2].items()]
            s = (f"  {name}: call #{i} (0-based; the first {i} calls agree) returns a DIFFERENT value than the parent program's {name}.\n"
                 f"      your arguments : {str(ay)[:600]}\n")
            if ax != ay:
                downstream.append(f"  {name}: differs from call #{i} on, but its inputs were already different there (a consequence, not the cause)")
                continue
            s += f"      parent returned: {str(rx)[:400]}\n      you returned   : {str(ry)[:400]}"
            out.append(s)
        out += downstream
    except Exception as ex:
        return ""
    if not out:
        return ""
    return ("\nComparison with the correct parent program, helper function by helper function (same input, calls "
            "matched by order; vectors show all 8 lanes):\n" + "\n".join(out) +
            "\n(If you changed a function's contract on purpose, a difference there is expected.)")


def load_knobs(path):
    side = path + ".knobs.json"
    return json.load(open(side)) if os.path.exists(side) else {}


def _tune_eval(args):
    path, knobs, seed = args
    try:
        k = build_k(path, knobs=knobs)
        mem, ref = fresh(seed)
        vp, n = 7 + 2047 + SHAPE[2], SHAPE[2]
        got = kir.interpret(k, list(mem))
        if got[vp:vp + n] != ref[vp:vp + n]:
            return None
        ins, st = kir.schedule_fbi(k, iters=4, seeds=(("order", 0), ("mix", 2)))
        return st["cycles"]
    except Exception:
        return None


def tune(path, budget=240, procs=12, log=None):
    """coordinate descent over the program's declared knobs; returns (best_knobs, cycles, n_evals)"""
    import multiprocessing as mp
    declared = {}
    cur = load_knobs(path)
    build_k(path, knobs=cur, declared=declared)
    if not declared:
        return cur, None, 0
    seed = random.randrange(1 << 30)
    best = _tune_eval((path, cur, seed))
    evals = 1
    if best is None:
        cur, best = {}, _tune_eval((path, {}, seed))
        if best is None:
            return {}, None, evals
    with mp.Pool(procs) as pool:
        improved = True
        while improved and evals < budget:
            improved = False
            names = list(declared)
            random.shuffle(names)
            for name in names:
                if evals >= budget:
                    break
                d = declared[name]
                now = cur.get(name, d["default"])
                trials = [dict(cur, **{name: c}) for c in d["choices"] if c != now]
                res = pool.map(_tune_eval, [(path, t, seed) for t in trials])
                evals += len(trials)
                for t, r in zip(trials, res):
                    if r is not None and r < best:
                        best, cur, improved = r, t, True
                # knobs may appear/disappear depending on other knobs
                nd = {}
                try:
                    build_k(path, knobs=cur, declared=nd)
                    for kname, v in nd.items():
                        declared.setdefault(kname, v)
                except Exception:
                    pass
    return cur, best, evals


def timeline(instrs, buckets=10):
    """engine utilization over time, in `buckets` equal slices of the schedule"""
    n = len(instrs)
    out = []
    for b in range(buckets):
        seg = instrs[b * n // buckets:(b + 1) * n // buckets]
        if not seg:
            continue
        out.append({"cycles": f"{b * n // buckets}-{(b + 1) * n // buckets}",
                    **{e: round(sum(len(c.get(e, ())) for c in seg) / (kir.LIMITS[e] * len(seg)), 2)
                       for e in ("valu", "alu", "load", "flow")}})
    return out


def best_schedule(k, effort=1):
    best = kir.compile_best(k, effort)
    best[1]["timeline"] = timeline(best[0])
    return best


def run_machine(instrs, mem):
    m = Machine(list(mem), instrs, DebugInfo(scratch_map={}), n_cores=N_CORES)
    m.enable_pause = False
    m.enable_debug = False
    m.run()
    return m


def evaluate(path):
    out = {"ok": False}
    t0 = time.time()
    knobs = load_knobs(path)
    declared = {}
    try:
        k = build_k(path, knobs=knobs, declared=declared, lines=True, opt=False)
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        line = next((f.lineno for f in reversed(tb) if f.filename == path), None)
        out["error"] = f"build error ({type(e).__name__}) at line {line}: {e}"
        return out
    if not any(o.kind in ("store", "vstore") for o in k.ops):
        out["error"] = "program never stores a result to memory"
        return out
    P = params(*SHAPE)
    vp, n = P.inp_values_p, P.batch_size
    # 1. semantic check of the dataflow program on random inputs (many more in strict mode)
    for seed in [random.randrange(1 << 30) for _ in range(40 if STRICT else 4)]:
        mem, ref = fresh(seed)
        try:
            got = kir.interpret(k, list(mem))
        except Exception as e:
            out["error"] = f"runtime error: {type(e).__name__}: {e}" + trace_report(k, mem) \
                           + call_diff(path, PARENT, mem, ONLY)
            return out
        if got[vp:vp + n] != ref[vp:vp + n]:
            bad = [i for i in range(n) if got[vp + i] != ref[vp + i]]
            i = bad[0]
            out["error"] = (f"WRONG OUTPUT: {len(bad)}/{n} final values differ from the reference kernel. "
                            f"First mismatch: element {i}: expected {ref[vp + i]}, got {got[vp + i]}. "
                            "Final values must be stored at P.inp_values_p + i.") + trace_report(k, mem) \
                           + call_diff(path, PARENT, mem, ONLY)
            return out
    # 1b. optimizer passes (kopt); verified separately, with fall-back to the program as written
    if OPT:
        try:
            k.srcfile = None
            ko = kopt.optimize(k, knobs, declared)
            for seed in [random.randrange(1 << 30) for _ in range(12 if STRICT else 3)]:
                mem, ref = fresh(seed)
                if kir.interpret(ko, list(mem))[vp:vp + n] != ref[vp:vp + n]:
                    raise kir.KError("optimized program differs from the reference")
            out["optimizer"] = dict(ko.opt_stats, ops_before=len(kir.live_ops(k)), ops_after=len(kir.live_ops(ko)))
            k = ko
        except Exception as e:
            out["optimizer"] = {"failed": f"{type(e).__name__}: {e}"[:200]}
    out["analysis"] = kir.analyze(k)
    try:
        if out["analysis"]["live_ops"] <= 60000:
            src = open(path).read().splitlines()
            prof = kir.profile(k, [fresh(random.randrange(1 << 30))[0] for _ in range(3)])[:24]

            def named(s):
                m = re.match(r"line (\d+): (.*)", s, re.S)
                ln = int(m.group(1))
                code = src[ln - 1].strip() if 0 < ln <= len(src) else "?"
                return f"at `{code[:90]}`  ->  {m.group(2)}"
            out["profile"] = [named(s) for s in prof]
            # slot usage per source line (where does each engine's work come from?)
            use = {}
            for o in kir.live_ops(k):
                eng = kir.ENGINE[o.kind]
                u = use.setdefault(eng, {})
                u[o.line] = u.get(o.line, 0) + (8 if o.kind == "gather" else 1)
            for eng in ("load", "valu", "flow", "alu"):
                tot = sum(use.get(eng, {}).values())
                if tot < 50:
                    continue
                top = sorted(use[eng].items(), key=lambda kv: -kv[1])[:4 if eng == "valu" else 3]
                out["profile"].append(f"{eng} slots by source line ({tot} total): " + " | ".join(
                    f"{n} from `{(src[ln - 1].strip() if 0 < ln <= len(src) else '?')[:60]}`" for ln, n in top))
    except Exception as e:
        out["profile"] = [f"(profiler failed: {e})"]
    # 2. schedule and verify the real instruction stream on the frozen simulator
    try:
        instrs, st = best_schedule(k)
    except kir.KError as e:
        out["error"] = str(e)
        return out
    for seed in [random.randrange(1 << 30) for _ in range(8 if STRICT else 2)]:
        mem, ref = fresh(seed)
        m = run_machine(instrs, mem)
        if m.mem[vp:vp + n] != ref[vp:vp + n]:
            out["error"] = "INTERNAL: scheduled program disagrees with the reference (backend bug)"
            return out
    out["ok"] = True
    out["knobs"] = {n: knobs.get(n, d["default"]) for n, d in declared.items()}
    out["cycles"] = m.cycle
    out["schedule"] = st
    out["seconds"] = round(time.time() - t0, 2)
    return out


if __name__ == "__main__":
    tuning = "--tune" in sys.argv
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
    if not tuning:
        resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
    try:
        path = os.path.abspath(sys.argv[1])
        if tuning:
            i = sys.argv.index("--tune") + 1
            kn, cyc, n = tune(path, budget=int(sys.argv[i]) if i < len(sys.argv) and sys.argv[i].isdigit() else 240)
            if kn:
                json.dump(kn, open(path + ".knobs.json", "w"))
            res = evaluate(path)
            res["tune_evals"] = n
        else:
            res = evaluate(path)
    except Exception as e:
        res = {"ok": False, "error": f"evaluator crash: {type(e).__name__}: {e}"}
    print(json.dumps(res))
