import json, collections, os, sys, time
if len(sys.argv) < 2: sys.exit("usage: status.py RUN [SINCE_ID]")
run = sys.argv[1]; since = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ledger = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', run, 'ledger.jsonl')
if not os.path.exists(ledger): sys.exit(f"no ledger for run '{run}': {ledger}")
cs = [json.loads(l) for l in open(ledger)]
new = [c for c in cs if c['id'] >= since]
ok = [c for c in cs if c['ok']]
best = min(ok, key=lambda c: c['cycles'])
print(time.strftime('%H:%M:%S'), "total", len(cs), "| since", since, ":", len(new), "ok", sum(c['ok'] for c in new),
      "| tokens", sum(c.get('tokens', 0) for c in cs), "| BEST", best['id'], best['cycles'])
print(" ok by op:", dict(collections.Counter(c['op'].split('+')[0][:8] for c in new if c['ok'])),
      " all by op:", dict(collections.Counter(c['op'].split('+')[0][:8] for c in new)))
run_best = 10**9
for c in cs:
    if c['ok'] and c['cycles'] < run_best:
        run_best = c['cycles']
        if c['id'] >= since: print("  NEW BEST", c['id'], c['op'], c['cycles'], '|', c['idea'][:260])
