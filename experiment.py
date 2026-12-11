"""Run one model-written experiment snippet against the reference kernel (subprocess with CPU/memory limits only, not a sandbox).
   python3 experiment.py snippet.py   -> prints the snippet's stdout (truncated)"""
import io, os, random, sys, contextlib, resource, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
TAKEHOME = os.environ.get("TAKEHOME") or os.path.join(os.path.dirname(HERE), "original_performance_takehome")
TESTS = os.path.join(TAKEHOME, "tests")
if not os.path.isfile(os.path.join(TESTS, "frozen_problem.py")):
    sys.exit(f"take-home not found at {TAKEHOME}: set TAKEHOME to the original_performance_takehome folder (needs tests/frozen_problem.py)")
sys.path.insert(0, TESTS)
from frozen_problem import Tree, Input, build_mem_image, reference_kernel2, myhash, HASH_STAGES

resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 12345)
forest = Tree.generate(10)
inp = Input.generate(forest, 256, 16)
mem = build_mem_image(forest, inp)
trace = {}
final = None
for final in reference_kernel2(list(mem), trace):
    pass
env = {"mem": list(mem), "final_mem": final, "trace": trace, "myhash": myhash, "HASH_STAGES": list(HASH_STAGES),
       "forest_values_p": 7, "inp_indices_p": 7 + 2047, "inp_values_p": 7 + 2047 + 256, "n_nodes": 2047,
       "rounds": 16, "batch_size": 256, "forest_height": 10, "M32": 0xFFFFFFFF, "random": random}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(open(sys.argv[1]).read(), "experiment", "exec"), env)
except Exception as e:
    tb = traceback.extract_tb(e.__traceback__)
    line = next((f.lineno for f in reversed(tb) if f.filename == "experiment"), "?")
    buf.write(f"\n[experiment raised {type(e).__name__} at line {line}: {e}]")
out = buf.getvalue()
print(out[:1800] + ("\n[output truncated]" if len(out) > 1800 else "") if out.strip() else "[experiment printed nothing: use print()]")
