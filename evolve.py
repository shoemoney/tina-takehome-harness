"""
Test-time-compute harness: Tina proposes kernel programs, the backend compiles and scores them,
an evolutionary archive + idea ledger carries what was learned between (stateless) model calls.

  python3 evolve.py RUN_NAME [--hours H] [--workers N] [--seed seeds/baseline.py]
"""
import argparse, ast, concurrent.futures as cf, json, os, random, re, subprocess, sys, threading, time

import prompts, tina

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("TAKEHOME"):          # children run with another cwd: a relative path must not move
    os.environ["TAKEHOME"] = os.path.abspath(os.environ["TAKEHOME"])


def evaluate(path, timeout=240, extra=()):
    try:
        p = subprocess.run([sys.executable, os.path.join(HERE, "evalprog.py"), path, *extra], capture_output=True,
                           text=True, timeout=timeout, cwd=os.path.dirname(path))
        return json.loads(p.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"evaluation timed out after {timeout}s (program generates too many ops?)"}
    except Exception as e:
        return {"ok": False, "error": f"evaluator produced no result: {type(e).__name__}"}


def functions(code):
    """every function except build (top-level or nested): name -> (first_line, last_line, indent)"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name != "build" and n.end_lineno - n.lineno >= 2:
            out[n.name] = (n.lineno, n.end_lineno, n.col_offset)
    return out


def splice(code, fname, new_src):
    """replace function fname in code by the definition found in new_src (re-indented)"""
    import textwrap
    fs = functions(code)
    try:
        tree = ast.parse(textwrap.dedent(new_src))
    except SyntaxError:
        return None
    nf = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fname]
    if fname not in fs or not nf:
        return None
    a, b, ind = fs[fname]
    n = nf[0]
    body = textwrap.dedent(new_src).splitlines()[n.lineno - 1:n.end_lineno]
    body = textwrap.dedent("\n".join(body)).splitlines()
    new_lines = [(" " * ind + l) if l.strip() else l for l in body]
    lines = code.splitlines()
    return "\n".join(lines[:a - 1] + new_lines + lines[b:]) + "\n"


def hot_targets(res):
    """the biggest slot consumers on engines that are under pressure, as prompt-ready sentences"""
    out = []
    lb = res["analysis"]["engine_lower_bound"]
    cyc = res["cycles"]
    for line in res.get("profile") or []:
        m = re.match(r"(\w+) slots by source line \((\d+) total\): (.*)", line)
        if not m:
            continue
        eng, tot = m.group(1), int(m.group(2))
        pressure = lb.get(eng, 0) / max(1, cyc)
        if eng == "valu":
            pressure = max(pressure, res["analysis"]["valu_plus_alu_lower_bound"] / max(1, cyc))
        if pressure < 0.6:
            continue
        for part in m.group(3).split(" | "):
            mm = re.match(r"(\d+) from `(.*)`", part)
            if mm and int(mm.group(1)) >= 0.03 * tot:
                out.append(f"the line `{mm.group(2)}` creates {mm.group(1)} of the {tot} {eng} slots "
                           f"(the {eng} engine needs at least {lb.get(eng)} cycles; the program takes {cyc}).")
    return out


def run_experiment(run, code):
    with run.lock:
        run.nexp = getattr(run, "nexp", 0) + 1
        n = run.nexp
    d = os.path.join(run.dir, "experiments")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{int(time.time())}_{n}.py")
    open(path, "w").write(code)
    try:
        p = subprocess.run([sys.executable, os.path.join(HERE, "experiment.py"), path], capture_output=True,
                           text=True, timeout=40, cwd=d)
        out = (p.stdout or "") + (("\n[stderr] " + p.stderr[-300:]) if p.returncode != 0 and p.stderr else "")
    except subprocess.TimeoutExpired:
        out = "[experiment timed out after 40s]"
    out = out.strip()[:2000] or "[no output]"
    open(path[:-3] + ".out", "w").write(out)
    return out


def parse(text):
    idea = ""
    m = re.search(r"IDEA:\s*(.+)", text)
    if m:
        idea = m.group(1).strip()[:400]
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    full = [b for b in blocks if "def build" in b]
    if full:
        return idea, max(full, key=len)
    return idea, (max(blocks, key=len) if blocks else None)


def score(c):
    """parent-selection objective: cycles, plus a small reward for needing less total work on every engine
    (so a change that removes work from a not-yet-binding engine is kept as a stepping stone)"""
    a = c["res"]["analysis"]
    lb = a["engine_lower_bound"]
    return c["cycles"] + 0.12 * (a["valu_plus_alu_lower_bound"] + lb["flow"] + lb["load"])


class Run:
    def __init__(self, name):
        self.dir = os.path.join(HERE, "runs", name)
        os.makedirs(os.path.join(self.dir, "cands"), exist_ok=True)
        self.lock = threading.Lock()
        self.cands = []          # dicts: id, cycles, ok, idea, parent, op, path
        self.n = 0
        self.tokens = 0
        self.plans = {}          # parent id -> list of [idea, tries]  (None while being generated)
        self.ledger_path = os.path.join(self.dir, "ledger.jsonl")
        if os.path.exists(self.ledger_path):
            for line in open(self.ledger_path):
                c = json.loads(line)
                c["path"] = os.path.join(self.dir, "cands", os.path.basename(c["path"]))  # run folder may have moved
                self.cands.append(c)
                self.n = max(self.n, c["id"] + 1)
                self.tokens += c.get("tokens", 0)

    def new_id(self):
        with self.lock:
            i = self.n
            self.n += 1
            return i

    def path(self, i):
        return os.path.join(self.dir, "cands", f"{i:05d}.py")

    def record(self, c):
        with self.lock:
            self.cands.append(c)
            self.tokens += c.get("tokens", 0)
            with open(self.ledger_path, "a") as f:
                f.write(json.dumps(c) + "\n")
            ok = [x for x in self.cands if x["ok"]]
            if c["ok"] and c["cycles"] == min(x["cycles"] for x in ok):
                open(os.path.join(self.dir, "best.py"), "w").write(open(c["path"]).read())

    def ok(self):
        with self.lock:
            return sorted((c for c in self.cands if c["ok"]), key=lambda c: (round(score(c), 1), c.get("lines", 10**6), c["id"]))

    def best(self):
        """fewest cycles (the submission candidate)"""
        with self.lock:
            o = [c for c in self.cands if c["ok"]]
        return min(o, key=lambda c: (c["cycles"], c.get("lines", 10**6), c["id"])) if o else None

    def pick_parent(self):
        o = self.ok()
        # distinct cycle counts only, favour the front strongly but keep diversity alive
        seen, uniq = set(), []
        for c in o:
            key = round(score(c), 1)
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        if random.random() < 0.55 or len(uniq) == 1:
            return uniq[0]
        top = [c for c in uniq[:8] if c["cycles"] <= 1.06 * uniq[0]["cycles"]]
        w = [1.0 / (r + 1) for r in range(len(top))]
        return random.choices(top, w)[0]

    def refuted(self):
        path = os.path.join(self.dir, "refuted.jsonl")
        if not os.path.exists(path):
            return []
        return [json.loads(l) for l in open(path)][-10:]

    def vet(self, idea):
        """True = keep the idea. The model writes a falsification test for the idea's claim; we run it."""
        try:
            resp = tina.chat([{"role": "system", "content": prompts.SYSTEM},
                              {"role": "user", "content": prompts.vet(idea)}], think=0, max_tokens=900, temperature=0.3)
        except Exception:
            return True
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", resp["content"], re.S)
        if "EXPERIMENT" not in resp["content"] or not blocks:
            return True
        out = run_experiment(self, blocks[0])
        if "CLAIM_FALSE" in out:
            with self.lock:
                with open(os.path.join(self.dir, "refuted.jsonl"), "a") as f:
                    f.write(json.dumps({"idea": idea[:300], "evidence": out[:200]}) + "\n")
            return False
        return True

    def planned_idea(self, parent):
        """an idea from the parent's plan (least tried first); (re)plans when the plan is used up"""
        pid = parent["id"]
        with self.lock:
            if pid in self.plans:
                pl = self.plans[pid]
                if pl is None:
                    return None          # someone else is planning right now
                pl.sort(key=lambda x: x[1])
                if pl and pl[0][1] < 2:
                    pl[0][1] += 1
                    return pl[0][0]
            self.plans[pid] = None       # (re)plan
            cs = list(self.cands)
        ideas = []
        try:
            code = open(parent["path"]).read()
            seen, tried = set(), []
            for c in cs:
                if c.get("parent") == pid and c.get("idea") and c["idea"][:80] not in seen:
                    seen.add(c["idea"][:80])
                    kids = [x for x in cs if x.get("parent") == pid and x.get("idea", "")[:80] == c["idea"][:80]]
                    best = min((x["cycles"] for x in kids if x["ok"]), default=None)
                    res = f"correct, {best} cycles (no gain)" if best is not None else f"{len(kids)} attempts, never correct"
                    tried.append(f"  - {c['idea'][:230]}  => {res}")
            ref = "\n".join(f"  - {r['idea'][:200]}  => {r['evidence'][:120]}" for r in self.refuted())
            resp = tina.chat([{"role": "system", "content": prompts.SYSTEM},
                              {"role": "user", "content": prompts.plan(code, parent["res"], self.ledger(parent),
                                                                       tried="\n".join(tried[-25:]), refuted=ref)}],
                             think=2500, max_tokens=1500, temperature=0.8)
            ideas = [l.strip()[2:].strip() for l in resp["content"].splitlines() if l.strip().startswith("- ")]
            ideas = [i[:500] for i in ideas if len(i) > 20][:12]
            with cf.ThreadPoolExecutor(4) as ex:
                keep = list(ex.map(self.vet, ideas))
            open(os.path.join(self.dir, "plans.txt"), "a").write(
                f"## plan for #{pid} ({parent['cycles']} cycles)\n"
                + "\n".join(("- " if k_ else "- [REFUTED] ") + i for i, k_ in zip(ideas, keep)) + "\n\n")
            ideas = [[i, 0] for i, k_ in zip(ideas, keep) if k_]
        except Exception as e:
            print("  planner error:", type(e).__name__, e, flush=True)
            ideas = []
        with self.lock:
            self.plans[pid] = ideas
        if ideas:
            ideas[0][1] += 1
            return ideas[0][0]
        return None

    def pitfalls(self):
        with self.lock:
            cs = list(self.cands)
        lessons, seen = [], set()
        for c in reversed(cs):
            if c["ok"] and c.get("fix") and c["fix"][:60] not in seen:
                seen.add(c["fix"][:60])
                lessons.append(c["fix"][:300])
                if len(lessons) >= 8:
                    break
        cnt = {}
        for c in cs[-150:]:
            e = c.get("error") or ""
            if e.startswith("build error"):
                m = re.sub(r"at line \d+", "", e)[:150]
                cnt[m] = cnt.get(m, 0) + 1
        common = [(m, n) for m, n in sorted(cnt.items(), key=lambda x: -x[1])[:4] if n >= 3]
        ref = [f"{r['idea'][:170]}  (counterexample: {r['evidence'][:90]})" for r in self.refuted()[-6:]]
        return prompts.pitfalls(lessons, common, ref)

    def ledger(self, parent):
        with self.lock:
            cs = list(self.cands)
        byid = {c["id"]: c for c in cs}
        # lineage of the parent = ideas that are in the program
        wins, cur = [], parent
        while cur is not None and cur.get("parent") is not None:
            p = byid.get(cur["parent"])
            if p and cur.get("idea"):
                wins.append(f"{cur['idea']}  ({p.get('cycles', '?')} -> {cur['cycles']} cycles)")
            cur = p
        wins = wins[:12][::-1]
        fails = []
        for c in reversed(cs):
            if len(fails) >= 14:
                break
            if not c.get("idea") or c.get("parent") is None:
                continue
            p = byid.get(c["parent"])
            if not c["ok"]:
                continue  # failed implementations say nothing about the idea itself
            elif p and p.get("ok") and c["cycles"] >= p["cycles"]:
                fails.append(f"{c['idea'][:260]}  -> no gain ({p['cycles']} -> {c['cycles']})")
        return prompts.ledger_text(wins, fails)


def attempt(run, think_levels=(0, 0, 0, 0, 0, 1500)):
    parent = run.pick_parent()
    code = open(parent["path"]).read()
    splice_into = None
    r = random.random()
    o = run.ok()
    nlines = len(code.splitlines())
    if random.random() < (0.12 if nlines > 90 else 0.03):
        user = prompts.compact(code, parent["res"])
        opname = "compact"
    elif r < 0.05 and (partners := [c for c in o[:10] if c["cycles"] != parent["cycles"]]):
        other = random.choice(partners)
        user = prompts.crossover(code, parent["res"], open(other["path"]).read(), other["res"], run.ledger(parent))
        opname = "crossover"
    elif r < 0.20 and (facts := [x for x in (parent["res"].get("profile") or []) if x.startswith("at `")]):
        user = prompts.exploit_fact(code, parent["res"], run.ledger(parent), random.choice(facts))
        opname = "fact"
    elif r < 0.33 and (hots := hot_targets(parent["res"])):
        user = prompts.hot_line(code, parent["res"], run.ledger(parent), random.choice(hots))
        opname = "hot"
    elif r < 0.55 and (planned := run.planned_idea(parent)):
        user = prompts.implement(code, parent["res"], run.ledger(parent), planned)
        opname = "plan"
    elif r < 0.85 and len(functions(code)) >= 1:
        fs = functions(code)
        # larger functions are picked more often
        fname = random.choices(list(fs), [fs[f][1] - fs[f][0] + 1 for f in fs])[0]
        user = prompts.edit_function(code, parent["res"], run.ledger(parent), fname)
        opname = f"fn:{fname}"[:18]
        splice_into = fname
    else:
        fi = random.randrange(len(prompts.FOCUS))
        user = prompts.improve(code, parent["res"], run.ledger(parent), prompts.FOCUS[fi])
        opname = f"improve{fi}"
    think = random.choice(think_levels)
    pit = run.pitfalls()
    if pit:
        user += "\n\n" + pit
    msgs = [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": user}]
    toks = 0
    idea0 = ""
    for step in range(MAX_STEPS):   # first try + repairs, as one growing conversation
        try:
            resp = tina.chat(msgs, think=think if step == 0 else 0, max_tokens=4500,
                             temperature=random.choice([0.4, 0.6, 0.8]) if step == 0 else 0.4)
        except Exception as e:
            print("  tina error:", e, flush=True)
            time.sleep(20)
            return
        toks += resp["usage"].get("total_tokens", 0)
        # --- optional experiments against the reference kernel (tool use) ---
        nexp = 0
        while "EXPERIMENT:" in resp["content"] and "def build" not in resp["content"] and nexp < 3:
            blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", resp["content"], re.S)
            if not blocks:
                break
            nexp += 1
            out = run_experiment(run, blocks[0])
            msgs = msgs + [{"role": "assistant", "content": resp["content"][-5000:]},
                           {"role": "user", "content": prompts.experiment_result(out, 3 - nexp)}]
            try:
                resp = tina.chat(msgs, think=0, max_tokens=4500, temperature=0.4)
            except Exception as e:
                print("  tina error:", e, flush=True)
                return
            toks += resp["usage"].get("total_tokens", 0)
        idea, prog = parse(resp["content"])
        if step == 0:
            idea0 = idea
        if prog is not None and splice_into and "def build" not in prog:
            prog = splice(code, splice_into, prog)
        cid = run.new_id()
        path = run.path(cid)
        open(path[:-3] + ".txt", "w").write(f"### think={think} finish={resp['finish']} secs={resp['seconds']} usage={resp['usage']}\n"
                                            f"### REASONING\n{resp['reasoning']}\n### CONTENT\n{resp['content']}\n")
        if prog is None:
            res = {"ok": False, "error": "no ```python block with a complete program (def build(k, P)) found in the answer"
                                         + (" (answer was cut off: too long)" if resp["finish"] == "length" else "")}
            open(path, "w").write("# unparsable answer\n")
        else:
            open(path, "w").write(prog)
            if os.path.exists(parent["path"] + ".knobs.json"):     # start from the parent's tuned knob values
                open(path + ".knobs.json", "w").write(open(parent["path"] + ".knobs.json").read())
            res = evaluate(path, extra=["--parent", parent["path"]] + (["--fn", splice_into] if splice_into else []))
            b0 = run.best()
            if res["ok"] and res.get("knobs") and (b0 is None or res["cycles"] <= 1.02 * b0["cycles"]):
                tuned = evaluate(path, timeout=900, extra=["--tune", "160"])
                if tuned.get("ok") and tuned["cycles"] <= res["cycles"]:
                    res = tuned
            b0 = run.best()
            top = run.ok()
            if res["ok"] and (b0 is None or res["cycles"] <= b0["cycles"]
                              or score({"res": res, "cycles": res["cycles"]}) <= score(top[0])):
                # a would-be best must survive 40 random inputs (rare-input bugs are common)
                strict = evaluate(path, timeout=600, extra=["--strict"])
                if not strict.get("ok"):
                    strict["error"] = "RARE-INPUT BUG (passes most random inputs but not all): " + (strict.get("error") or "")
                    res = strict
        c = {"id": cid, "ok": res["ok"], "cycles": res.get("cycles"), "idea": idea0 or idea,
             "fix": idea if step > 0 else "",
             "parent": parent["id"], "op": opname + ("" if step == 0 else f"+repair{step}"), "think": think,
             "path": path, "tokens": toks, "error": res.get("error"), "res": res if res["ok"] else None,
             "lines": len(prog.splitlines()) if prog else 0, "t": time.time()}
        toks = 0
        run.record(c)
        b = run.best()
        tag = f"{res['cycles']}" if res["ok"] else "FAIL " + (res.get("error") or "")[:70]
        star = " ***NEW BEST***" if res["ok"] and b and b["id"] == cid else ""
        print(f"[{time.strftime('%H:%M:%S')}] #{cid} {c['op']:<18} t{think:<5} {resp['seconds']:>5.0f}s parent {parent['cycles']:>6} -> {tag}{star} | {(idea or idea0)[:110]}", flush=True)
        if res["ok"]:
            return
        msgs += [{"role": "assistant", "content": resp["content"][-9000:]},
                 {"role": "user", "content": prompts.repair(res["error"], MAX_STEPS - 1 - step)}]
        if len(msgs) > 6:       # keep the task + the last two failed attempts (bounded context)
            msgs = msgs[:2] + msgs[-4:]


MAX_STEPS = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", default=os.path.join(HERE, "seeds", "baseline.py"))
    a = ap.parse_args()
    run = Run(a.name)
    if not run.ok():
        cid = run.new_id()
        path = run.path(cid)
        open(path, "w").write(open(a.seed).read())
        if os.path.exists(a.seed + ".knobs.json"):
            open(path + ".knobs.json", "w").write(open(a.seed + ".knobs.json").read())
        res = evaluate(path)
        assert res["ok"], res
        run.record({"id": cid, "ok": True, "cycles": res["cycles"], "idea": "seed program", "parent": None,
                    "op": "seed", "path": path, "tokens": 0, "error": None, "res": res, "t": time.time()})
        print(f"seed: {res['cycles']} cycles", flush=True)
    deadline = time.time() + a.hours * 3600

    def worker():
        while time.time() < deadline and not os.path.exists(os.path.join(run.dir, "STOP")):
            try:
                attempt(run)
            except Exception as e:
                print("  worker error:", type(e).__name__, e, flush=True)
                time.sleep(5)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for _ in range(a.workers):
            ex.submit(worker)
    b = run.best()
    print(f"DONE. best {b['cycles']} cycles (#{b['id']}), {run.n} candidates, {run.tokens} tokens", flush=True)


if __name__ == "__main__":
    main()
