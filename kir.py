"""
kir: a tiny dataflow IR + VLIW auto-scheduler for the performance take-home machine.

A kernel program is a Python function `build(k, P)` that creates SSA values with
the `K` builder.  It never deals with cycles, slots or scratch addresses: the
backend (schedule) packs the ops into cycles under the per-engine slot limits,
allocates scratch storage by liveness, and emits real machine instructions.

Backend facts (all mechanical, no knowledge of the problem being solved):
  * dead code elimination, common-subexpression elimination, constant folding
  * list scheduling under SLOT_LIMITS with a pluggable priority
  * a vector op may run as 8 scalar ALU slots when the vector engine is full
  * scratch allocation with reuse (1536 words)
"""
import heapq
import sys

LIMITS = {"alu": 12, "valu": 6, "load": 2, "store": 2, "flow": 1}
SCRATCH = 1536
VLEN = 8
M32 = 0xFFFFFFFF
BINOPS = {"+", "-", "*", "//", "^", "&", "|", "<<", ">>", "%", "<", "=="}
COMM = {"+", "*", "^", "&", "|", "=="}


class KError(Exception):
    pass


def _alu(op, a, b):
    if op == "+": r = a + b
    elif op == "-": r = a - b
    elif op == "*": r = a * b
    elif op == "//": r = a // b
    elif op == "^": r = a ^ b
    elif op == "&": r = a & b
    elif op == "|": r = a | b
    elif op == "<<": r = a << b
    elif op == ">>": r = a >> b
    elif op == "%": r = a % b
    elif op == "<": r = int(a < b)
    elif op == "==": r = int(a == b)
    else: raise KError(f"unknown op {op}")
    return r & M32


class Val:
    """Handle to an SSA value. w == 8: vector; w == 1: scalar (possibly one lane of a vector)."""
    __slots__ = ("k", "vid", "w", "lane")

    def __init__(self, k, vid, w, lane=None):
        self.k, self.vid, self.w, self.lane = k, vid, w, lane

    @property
    def is_vec(self):
        return self.w == VLEN and self.lane is None

    def __getitem__(self, i):
        if not self.is_vec:
            raise KError("only vectors can be indexed by lane")
        if isinstance(i, Val):
            raise KError("v[i] needs a Python int i in 0..7 known at build time; a runtime value cannot index. "
                         "A data-dependent choice must be built from k.select(cond, a, b) or arithmetic.")
        if not (isinstance(i, int) and 0 <= i < VLEN):
            raise KError(f"lane index must be a Python int 0..7 (a vector has exactly 8 lanes), got {i!r}")
        return Val(self.k, self.vid, 1, i)

    def __index__(self):
        raise KError("a Val cannot be used as a Python index / shift count / range bound: its value only exists "
                     "when the machine runs. A data-dependent table lookup must be built from k.select(cond, a, b) "
                     "(or arithmetic) over the candidate values, or done in memory with k.gather.")

    def __bool__(self):
        raise KError("a Val has no Python truth value: the program is straight-line dataflow; "
                     "use k.select(cond, a, b) or arithmetic instead of Python if/else on values")

    def __add__(s, o): return s.k.op("+", s, o)
    def __radd__(s, o): return s.k.op("+", o, s)
    def __sub__(s, o): return s.k.op("-", s, o)
    def __rsub__(s, o): return s.k.op("-", o, s)
    def __mul__(s, o): return s.k.op("*", s, o)
    def __rmul__(s, o): return s.k.op("*", o, s)
    def __xor__(s, o): return s.k.op("^", s, o)
    def __rxor__(s, o): return s.k.op("^", o, s)
    def __and__(s, o): return s.k.op("&", s, o)
    def __rand__(s, o): return s.k.op("&", o, s)
    def __or__(s, o): return s.k.op("|", s, o)
    def __ror__(s, o): return s.k.op("|", o, s)
    def __lshift__(s, o): return s.k.op("<<", s, o)
    def __rshift__(s, o): return s.k.op(">>", s, o)
    def __mod__(s, o): return s.k.op("%", s, o)
    def __floordiv__(s, o): return s.k.op("//", s, o)
    def lt(s, o): return s.k.op("<", s, o)
    def gt(s, o): return s.k.op("<", o, s)
    def eq(s, o): return s.k.op("==", s, o)
    def __lt__(s, o): return s.k.op("<", s, o)
    def __gt__(s, o): return s.k.op("<", o, s)
    def __neg__(s): return s.k.op("-", 0, s)
    def _nocmp(s, o):
        raise KError("only a.lt(b), a.gt(b) and a.eq(b) exist (each ONE op, result 0/1). "
                     "For >=, <= or != build them yourself, e.g. a >= b  is  1 - a.lt(b)  or  a.lt(b).eq(0)")
    __ge__ = __le__ = _nocmp
    def __eq__(s, o):
        raise KError("`==` on values is not available (Python would silently give a bool): use a.eq(b), ONE op, result 0/1")
    def __ne__(s, o):
        raise KError("`!=` does not exist and `==` is not available on values: use a.eq(b) (result 0/1); "
                     "a != b  is  a.eq(b).eq(0)  or  1 - a.eq(b)")
    __hash__ = object.__hash__
    def ge(s, o): s._nocmp(o)
    def le(s, o): s._nocmp(o)
    def ne(s, o): s._nocmp(o)


class Op:
    __slots__ = ("i", "kind", "op", "dst", "srcs", "imm", "line")

    def __init__(self, i, kind, op, dst, srcs, imm, line=0):
        self.i, self.kind, self.op, self.dst, self.srcs, self.imm, self.line = i, kind, op, dst, srcs, imm, line


ENGINE = {"const": "const", "load": "load", "vload": "load", "gather": "load",
          "alu": "alu", "valu": "valu", "madd": "valu", "bcast": "valu", "fsel": "fsel",
          "sel": "flow", "vsel": "flow", "store": "store", "vstore": "store"}
# "const": a constant is made by the load engine OR by the flow engine (add_imm on a zero word)
# "fsel" : a 0/1-conditioned select between two broadcasts runs on the flow engine (vselect)
#          OR on the vector engine (multiply_add with the pre-broadcast difference)
HEAPS = ("alu", "valu", "load", "store", "flow", "const", "fsel")
MAX_OPS = 400_000


class K:
    def __init__(self):
        self.ops = []
        self.width = []
        self.cval = {}       # vid -> known constant (scalar const or all-lanes-equal vector const)
        self._cse = {}
        self.srcfile = None  # when set, every op remembers the line of this file that created it
        self.probes = []     # (name, vid, lane) debugging taps; cost nothing

    # ---- construction helpers -------------------------------------------------
    def _new(self, w):
        self.width.append(w)
        return len(self.width) - 1

    def _emit(self, kind, op, srcs, w, imm=None):
        if kind in ("alu", "valu") and op in COMM:
            srcs = tuple(sorted(srcs, key=lambda s: (s[0], -1 if s[1] is None else s[1])))
        key = (kind, op, tuple(srcs), imm)
        if w and key in self._cse:
            return self._cse[key]
        if len(self.ops) >= MAX_OPS:
            raise KError(f"program too large (> {MAX_OPS} ops)")
        dst = self._new(w) if w else None
        line = getattr(self, "_line", 0)
        if self.srcfile:
            f = sys._getframe(1)
            while f is not None and f.f_code.co_filename != self.srcfile:
                f = f.f_back
            line = f.f_lineno if f is not None else 0
        self.ops.append(Op(len(self.ops), kind, op, dst, tuple(srcs), imm, line))
        if w:
            v = Val(self, dst, w)
            self._cse[key] = v
            return v
        return None

    def _own(self, x):
        if isinstance(x, Val) and x.k is not self:
            raise KError("value from a different builder")

    def _s(self, x):
        """operand as a scalar reference (vid, lane)"""
        if isinstance(x, bool):
            x = int(x)
        if isinstance(x, int):
            x = self.const(x)
        if not isinstance(x, Val):
            raise KError(f"expected a scalar value or int, got {type(x).__name__}")
        self._own(x)
        if x.is_vec:
            raise KError("expected a SCALAR here but got a VECTOR (8 lanes with possibly different values). "
                         "k.load / k.vload / k.store / k.vstore take ONE scalar address, so they cannot use a per-lane "
                         "address: per-lane memory reads are only possible with k.gather(vector_of_addresses). "
                         "To pick, per lane, between values that are already loaded, use k.select(cond_vector, a, b) "
                         "or arithmetic on vectors (scalars a, b are broadcast automatically).")
        return (x.vid, x.lane if x.lane is not None else 0)

    def _v(self, x):
        """operand as a whole vector (vid, None); ints and scalars are broadcast"""
        if isinstance(x, bool):
            x = int(x)
        if isinstance(x, int):
            x = self.vconst(x)
        if not isinstance(x, Val):
            raise KError(f"expected a vector, scalar or int, got {type(x).__name__}")
        self._own(x)
        if not x.is_vec:
            x = self.bcast(x)
        return (x.vid, None)

    def _isvec(self, x):
        return isinstance(x, Val) and x.is_vec

    # ---- public API -----------------------------------------------------------
    def probe(self, name, value):
        """debugging tap: free, no op. Shown in failure reports."""
        if isinstance(value, Val) and value.k is self and len(self.probes) < 400:
            self.probes.append((str(name)[:40], value.vid, value.lane))
        elif not isinstance(value, Val) and len(self.probes) < 400:
            self.probes.append((str(name)[:40], None, value))
        return value

    def const(self, value):
        """scalar constant (costs one load-engine slot, deduplicated)"""
        if not isinstance(value, int):
            raise KError("const needs a Python int")
        value &= M32
        v = self._emit("const", None, (), 1, value)
        self.cval[v.vid] = value
        return v

    def vconst(self, value):
        """vector with every lane == value (one const + one vector-engine broadcast, deduplicated)"""
        v = self.bcast(self.const(value))
        self.cval[v.vid] = value & M32
        return v

    def bcast(self, s):
        """broadcast a scalar to a vector (one vector-engine slot)"""
        if self._isvec(s):
            return s
        return self._emit("bcast", None, (self._s(s),), VLEN)

    def op(self, o, a, b):
        """binary op; vector if either side is a vector (the other side is broadcast), else scalar"""
        if o == ">":
            o, a, b = "<", b, a
        if o not in BINOPS:
            raise KError(f"unknown op {o!r}; allowed: {sorted(BINOPS)} (and '>'). "
                         "A HASH_STAGES entry is (op1, const1, op2, op3, shift): a = op2(op1(a, const1), op3(a, shift))")
        if not isinstance(a, Val) and not isinstance(b, Val):
            raise KError("at least one operand must be a Val (use plain Python for int-int math)")
        vec = self._isvec(a) or self._isvec(b)
        ca = a if isinstance(a, int) else self.cval.get(a.vid) if (a.lane is None) else None
        cb = b if isinstance(b, int) else self.cval.get(b.vid) if (b.lane is None) else None
        known = None
        if ca is not None and cb is not None:  # track known values (analysis only, no folding)
            try:
                known = _alu(o, ca & M32, cb & M32)
            except ZeroDivisionError:
                raise KError("constant division by zero")
        if vec:
            r = self._emit("valu", o, (self._v(a), self._v(b)), VLEN)
        else:
            r = self._emit("alu", o, (self._s(a), self._s(b)), 1)
        if known is not None:
            self.cval[r.vid] = known
        return r

    def madd(self, a, b, c):
        """vector a*b+c in ONE vector-engine slot (mod 2**32). Vector only."""
        return self._emit("madd", None, (self._v(a), self._v(b), self._v(c)), VLEN)

    def select(self, cond, a, b):
        """a where cond != 0 else b. One FLOW-engine slot (only 1 flow slot per cycle!)."""
        if self._isvec(cond) or self._isvec(a) or self._isvec(b):
            return self._emit("vsel", None, (self._v(cond), self._v(a), self._v(b)), VLEN)
        return self._emit("sel", None, (self._s(cond), self._s(a), self._s(b)), 1)

    def fsel(self, cond, a, b, diff):
        """backend-internal: a where cond else b, with cond in {0,1} and diff == a - b (all vectors).
        The scheduler runs it on the flow engine or, when that is busy, as multiply_add(cond, diff, b)."""
        return self._emit("fsel", None, (self._v(cond), self._v(a), self._v(b), self._v(diff)), VLEN)

    def load(self, addr):
        """scalar = mem[addr] (one load slot)"""
        return self._emit("load", None, (self._s(addr),), 1)

    def vload(self, addr):
        """vector = mem[addr .. addr+7], addr is a scalar (one load slot)"""
        return self._emit("vload", None, (self._s(addr),), VLEN)

    def gather(self, vaddr):
        """vector whose lane i = mem[vaddr[i]]. Costs EIGHT load slots."""
        if not self._isvec(vaddr):
            raise KError("gather needs a vector of addresses")
        return self._emit("gather", None, (self._v(vaddr),), VLEN)

    def store(self, addr, s):
        """mem[addr] = scalar (one store slot)"""
        self._emit("store", None, (self._s(addr), self._s(s)), 0)

    def vstore(self, addr, v):
        """mem[addr .. addr+7] = vector, addr is a scalar (one store slot)"""
        if not self._isvec(v):
            raise KError("vstore needs a vector")
        self._emit("vstore", None, (self._s(addr), self._v(v)), 0)


# ------------------------------------------------------------------------------
def interpret(k, mem, keep=None):
    """Reference semantics of the dataflow program (no scheduling). Mutates mem.
    keep: optional list that receives every computed value (for debugging reports)."""
    val = [None] * len(k.width)
    if keep is not None:      # filled progressively so a crash still leaves the values computed so far
        keep.extend(val)
        val = keep
    out = mem
    mem = list(mem)   # loads always observe the ORIGINAL memory image; stores are outputs

    def S(ref):
        v = val[ref[0]]
        return v[ref[1]] if isinstance(v, list) else v

    def V(ref):
        return val[ref[0]]

    n = len(mem)
    for o in k.ops:
        kd = o.kind
        if kd == "const":
            val[o.dst] = o.imm
        elif kd == "valu":
            a, b = V(o.srcs[0]), V(o.srcs[1])
            op = o.op
            val[o.dst] = [_alu(op, a[i], b[i]) for i in range(VLEN)]
        elif kd == "madd":
            a, b, c = V(o.srcs[0]), V(o.srcs[1]), V(o.srcs[2])
            val[o.dst] = [(a[i] * b[i] + c[i]) & M32 for i in range(VLEN)]
        elif kd == "alu":
            val[o.dst] = _alu(o.op, S(o.srcs[0]), S(o.srcs[1]))
        elif kd == "bcast":
            val[o.dst] = [S(o.srcs[0])] * VLEN
        elif kd == "gather":
            a = V(o.srcs[0])
            for x in a:
                if x >= n: raise KError(f"gather address {x} out of memory bounds")
            val[o.dst] = [mem[x] for x in a]
        elif kd == "load":
            a = S(o.srcs[0])
            if a >= n: raise KError(f"load address {a} out of memory bounds")
            val[o.dst] = mem[a]
        elif kd == "vload":
            a = S(o.srcs[0])
            if a + VLEN > n: raise KError(f"vload address {a} out of memory bounds")
            val[o.dst] = mem[a:a + VLEN]
        elif kd == "vsel":
            c, a, b = V(o.srcs[0]), V(o.srcs[1]), V(o.srcs[2])
            val[o.dst] = [a[i] if c[i] != 0 else b[i] for i in range(VLEN)]
        elif kd == "fsel":
            c, a, b, d = (V(x) for x in o.srcs)
            for i in range(VLEN):
                if c[i] > 1 or (b[i] + d[i]) & M32 != a[i]:
                    raise KError("fsel contract violated (cond not 0/1 or diff != a-b)")
            val[o.dst] = [a[i] if c[i] else b[i] for i in range(VLEN)]
        elif kd == "sel":
            val[o.dst] = S(o.srcs[1]) if S(o.srcs[0]) != 0 else S(o.srcs[2])
        elif kd == "store":
            a = S(o.srcs[0])
            if a >= n: raise KError(f"store address {a} out of memory bounds")
            out[a] = S(o.srcs[1])
        elif kd == "vstore":
            a = S(o.srcs[0])
            if a + VLEN > n: raise KError(f"vstore address {a} out of memory bounds")
            out[a:a + VLEN] = V(o.srcs[1])
    return out


# ------------------------------------------------------------------------------
def live_ops(k):
    """ops that (transitively) feed a store, in program order"""
    prod = {}
    for o in k.ops:
        if o.dst is not None:
            prod[o.dst] = o
    need = [False] * len(k.ops)
    stack = [o for o in k.ops if o.kind in ("store", "vstore")]
    for o in stack:
        need[o.i] = True
    while stack:
        o = stack.pop()
        for (vid, _) in o.srcs:
            p = prod[vid]
            if not need[p.i]:
                need[p.i] = True
                stack.append(p)
    return [o for o in k.ops if need[o.i]]


def analyze(k):
    """op counts, per-engine lower bounds and dependency depth of the live program"""
    ops = live_ops(k)
    units = {e: 0 for e in LIMITS}
    units["const(load|flow)"] = 0
    units["fsel(flow|valu)"] = 0
    kinds = {}
    depth = {}
    cp = 0
    for o in ops:
        e = {"const": "const(load|flow)", "fsel": "fsel(flow|valu)"}.get(ENGINE[o.kind], ENGINE[o.kind])
        units[e] += 8 if o.kind == "gather" else 1
        kn = o.kind if o.kind not in ("alu", "valu") else f"{o.kind}:{o.op}"
        kinds[kn] = kinds.get(kn, 0) + 1
        d = 1 + max([depth[v] for (v, _) in o.srcs], default=0)
        if o.dst is not None:
            depth[o.dst] = d
        cp = max(cp, d)
    lb = {e: -(-units[e] // LIMITS[e]) for e in LIMITS}
    # vector ops may spill to the scalar engine: 8 alu slots each
    comb = -(-(units["valu"] * 8 + units["alu"]) // (LIMITS["valu"] * 8 + LIMITS["alu"]))
    return {"live_ops": len(ops), "dead_ops": len(k.ops) - len(ops), "units": units, "kinds": kinds,
            "engine_lower_bound": lb, "valu_plus_alu_lower_bound": comb, "critical_path": cp}


def priorities(k, ops, mode="order", alpha=0.0):
    """lower = more urgent.
    order : program order (earlier created ops first)
    height: longest remaining dependency chain first (ties: program order)
    mix   : program order rank minus alpha * height
    """
    n = len(ops)
    rank = {o.i: r for r, o in enumerate(ops)}
    if mode == "order":
        return {o.i: (rank[o.i],) for o in ops}
    users = {}
    for o in ops:
        for (v, _) in o.srcs:
            users.setdefault(v, []).append(o)
    h = {}
    for o in reversed(ops):
        w = 4 if o.kind == "gather" else 1
        best = 0
        if o.dst is not None:
            for u in users.get(o.dst, ()):
                if h[u.i] > best: best = h[u.i]
        h[o.i] = w + best
    if mode == "height":
        return {o.i: (-h[o.i], rank[o.i]) for o in ops}
    return {o.i: (rank[o.i] - alpha * h[o.i] * n / 1000.0, rank[o.i]) for o in ops}


class SchedError(KError):
    pass


def schedule(k, mode="order", alpha=0.0, limits=LIMITS, scratch=SCRATCH, max_cycles=400_000, scalarize=True,
             prio=None, reserve=6):
    ops = live_ops(k)
    if not ops:
        return [], {"cycles": 0}
    if prio is None:
        prio = priorities(k, ops, mode, alpha)
    width = k.width
    users = {}
    nuse = {}
    for o in ops:
        seen = set()
        for (v, _) in o.srcs:
            if v not in seen:
                seen.add(v)
                users.setdefault(v, []).append(o)
        nuse[o.i] = None
    remaining_users = {v: len(us) for v, us in users.items()}
    ndeps = {o.i: len({v for (v, _) in o.srcs}) for o in ops}

    # memory model: loads observe the original image, so every store waits until all
    # loads are placed.  Two stores are ordered only if their address ranges may overlap.
    loads = [o for o in ops if o.kind in ("load", "vload", "gather")]
    stores = [o for o in ops if ENGINE[o.kind] == "store"]
    loads_left = len(loads)
    store_dep = {}
    rng = []
    for o in stores:
        a0 = k.cval.get(o.srcs[0][0]) if o.srcs[0][1] in (0, None) and k.width[o.srcs[0][0]] == 1 else None
        r = None if a0 is None else (a0, a0 + (VLEN if o.kind == "vstore" else 1))
        store_dep[o.i] = [p.i for p, pr in rng if r is None or pr is None or (r[0] < pr[1] and pr[0] < r[1])]
        rng.append((o, r))
    store_cyc = {}

    # scratch allocator
    nblocks = scratch // VLEN
    free_blocks = list(range(nblocks - 1, -1, -1))
    free_scalars = []
    addr = {}
    peak = 0
    used_words = 0

    def alloc(vid):
        nonlocal used_words, peak
        if width[vid] == VLEN:
            if not free_blocks:
                return False
            addr[vid] = free_blocks.pop() * VLEN
            used_words += VLEN
        else:
            if not free_scalars:
                if not free_blocks:
                    return False
                b = free_blocks.pop() * VLEN
                free_scalars.extend(range(b + VLEN - 1, b - 1, -1))
            addr[vid] = free_scalars.pop()
            used_words += 1
        if used_words > peak:
            peak = used_words
        return True

    def release(vid):
        nonlocal used_words
        if width[vid] == VLEN:
            free_blocks.append(addr[vid] // VLEN)
            used_words -= VLEN
        else:
            free_scalars.append(addr[vid])
            used_words -= 1

    heaps = {e: [] for e in HEAPS}
    future = {}
    for o in ops:
        if ndeps[o.i] == 0:
            heapq.heappush(heaps[ENGINE[o.kind]], (prio[o.i], o.i, o))
    # one scratch word that stays zero forever: lets the flow engine make constants (add_imm zero, K)
    _zb = free_blocks.pop() * VLEN
    free_scalars.extend(range(_zb + VLEN - 1, _zb, -1))
    zero_addr = _zb
    used_words += 1
    rem = {}                # op.i -> remaining lanes for multi-unit ops in progress
    alu_partial = []        # scalarized vector ops in progress
    instrs = []
    nleft = len(ops)
    t = 0
    used = {e: 0 for e in limits}
    scalarized = 0
    idle_guard = 0

    def ref(r):
        return addr[r[0]] + (r[1] or 0)

    when = {}

    def finish(o, t):
        """all units of o placed in cycle t: release operands, wake users"""
        nonlocal nleft
        nleft -= 1
        when[o.i] = t
        for v in {v for (v, _) in o.srcs}:
            remaining_users[v] -= 1
            if remaining_users[v] == 0:
                release(v)
        if o.dst is not None:
            for u in users.get(o.dst, ()):
                ndeps[u.i] -= 1
                if ndeps[u.i] == 0:
                    future.setdefault(t + 1, []).append(u)

    def consume_then_alloc(o):
        """single-unit op: operands that die here may donate their storage to the result"""
        dying = [v for v in {v for (v, _) in o.srcs} if remaining_users[v] == 1]
        if o.dst is None:
            return True
        if len(free_blocks) < reserve:
            return "inplace" if any(width[v] == width[o.dst] for v in dying) else False
        # try in-place reuse of a dying operand of matching width (reads happen before writes)
        if width[o.dst] == VLEN and not free_blocks:
            for v in dying:
                if width[v] == VLEN:
                    return "inplace"
            return False
        if width[o.dst] == 1 and not free_scalars and not free_blocks:
            for v in dying:
                if width[v] == 1:
                    return "inplace"
            return False
        return True

    while nleft > 0:
        if t >= max_cycles:
            raise SchedError(f"schedule exceeds {max_cycles} cycles")
        for o in future.pop(t, ()):
            heapq.heappush(heaps[ENGINE[o.kind]], (prio[o.i], o.i, o))
        cyc = {}
        cap = dict(limits)
        progressed = False
        srcrefs = {}

        def place(o, eng, slot):
            cyc.setdefault(eng, []).append(slot)
            cap[eng] -= 1
            used[eng] += 1

        def do_single(o, eng):
            """place a single-unit op; returns False if no storage"""
            ok = consume_then_alloc(o)
            if ok is False:
                return False
            s = [ref(r) for r in o.srcs]
            # release dying operands first so the result can reuse them (read-before-write)
            nonlocal nleft
            nleft -= 1
            when[o.i] = t
            for v in {v for (v, _) in o.srcs}:
                remaining_users[v] -= 1
                if remaining_users[v] == 0:
                    release(v)
            if o.dst is not None:
                if not alloc(o.dst):
                    raise SchedError("internal: allocation failed after in-place check")
                d = addr[o.dst]
                for u in users.get(o.dst, ()):
                    ndeps[u.i] -= 1
                    if ndeps[u.i] == 0:
                        future.setdefault(t + 1, []).append(u)
            kd = o.kind
            if kd == "const": slot = ("const", d, o.imm) if eng == "load" else ("add_imm", d, zero_addr, o.imm)
            elif kd == "fsel":
                slot = ("vselect", d, s[0], s[1], s[2]) if eng == "flow" else ("multiply_add", d, s[0], s[3], s[2])
            elif kd == "load": slot = ("load", d, s[0])
            elif kd == "vload": slot = ("vload", d, s[0])
            elif kd == "alu": slot = (o.op, d, s[0], s[1])
            elif kd == "valu": slot = (o.op, d, s[0], s[1])
            elif kd == "madd": slot = ("multiply_add", d, s[0], s[1], s[2])
            elif kd == "bcast": slot = ("vbroadcast", d, s[0])
            elif kd == "sel": slot = ("select", d, s[0], s[1], s[2])
            elif kd == "vsel": slot = ("vselect", d, s[0], s[1], s[2])
            elif kd == "store": slot = ("store", s[0], s[1])
            elif kd == "vstore": slot = ("vstore", s[0], s[1])
            place(o, eng, slot)
            return True

        # ---- flow: real selects first, then a constant, then a flexible select ----
        h = heaps["flow"]
        aside = []
        while cap["flow"] > 0 and h:
            item = heapq.heappop(h)
            if do_single(item[2], "flow"):
                progressed = True
            else:
                aside.append(item)
        for item in aside:
            heapq.heappush(h, item)
        for alt in ("const", "fsel"):
            h = heaps[alt]
            if cap["flow"] > 0 and h:
                item = heapq.heappop(h)
                if do_single(item[2], "flow"):
                    progressed = True
                else:
                    heapq.heappush(h, item)

        # ---- loads (constants compete by priority) ----
        h, hc = heaps["load"], heaps["const"]
        aside = []
        while cap["load"] > 0 and (h or hc):
            if hc and (not h or hc[0][:2] < h[0][:2]):
                item = heapq.heappop(hc)
                if do_single(item[2], "load"):
                    progressed = True
                else:
                    aside.append(item)
                continue
            item = heapq.heappop(h)
            o = item[2]
            if o.kind == "gather":
                if o.i not in rem:
                    if not alloc(o.dst):
                        aside.append(item)
                        continue
                    rem[o.i] = VLEN
                a, d = addr[o.srcs[0][0]], addr[o.dst]
                while cap["load"] > 0 and rem[o.i] > 0:
                    ln = VLEN - rem[o.i]
                    place(o, "load", ("load_offset", d, a, ln))
                    rem[o.i] -= 1
                if rem[o.i] == 0:
                    del rem[o.i]
                    loads_left -= 1
                    finish(o, t)
                else:
                    aside.append(item)
                progressed = True
            else:
                if do_single(o, "load"):
                    progressed = True
                    loads_left -= 1
                else:
                    aside.append(item)
        for item in aside:
            heapq.heappush(heaps[ENGINE[item[2].kind]], item)

        # ---- vector engine (+ spill to scalar engine) ----
        for o in alu_partial[:]:
            a0, a1, d = addr[o.srcs[0][0]], addr[o.srcs[1][0]], addr[o.dst]
            while cap["alu"] > 0 and rem[o.i] > 0:
                ln = VLEN - rem[o.i]
                place(o, "alu", (o.op, d + ln, a0 + ln, a1 + ln))
                rem[o.i] -= 1
            if rem[o.i] == 0:
                del rem[o.i]
                alu_partial.remove(o)
                finish(o, t)
            progressed = True
        hv, ha = heaps["valu"], heaps["alu"]
        # true scalar ops first claim the scalar engine by priority against spilled vector ops
        cand = []
        want = cap["valu"] + (cap["alu"] // VLEN + 1 if scalarize else 0)
        aside = []
        hf = heaps["fsel"]
        while (hv or hf) and len(cand) < want:
            cand.append(heapq.heappop(hf if hf and (not hv or hf[0][:2] < hv[0][:2]) else hv))
        # non-scalarizable ops get vector slots first, then the rest by priority
        fixed = [c for c in cand if c[2].kind != "valu"]
        flex = [c for c in cand if c[2].kind == "valu"]
        order = fixed[:cap["valu"]]
        rest = fixed[cap["valu"]:]
        room = cap["valu"] - len(order)
        order += flex[:room]
        spill = flex[room:]
        for item in order:
            if do_single(item[2], "valu"):
                progressed = True
            else:
                aside.append(item)
        aside.extend(rest)
        # scalar engine: real scalar ops and spilled vector ops, by priority
        aside_a = []
        spill.reverse()
        while cap["alu"] > 0 and (ha or spill):
            take_scalar = bool(ha) and (not spill or ha[0][:2] < spill[-1][:2])
            if take_scalar:
                item = heapq.heappop(ha)
                if do_single(item[2], "alu"):
                    progressed = True
                else:
                    aside_a.append(item)
            else:
                item = spill.pop()
                o = item[2]
                if cap["alu"] < 4 or not alloc(o.dst):
                    aside.append(item)
                    continue
                scalarized += 1
                rem[o.i] = VLEN
                a0, a1, d = addr[o.srcs[0][0]], addr[o.srcs[1][0]], addr[o.dst]
                while cap["alu"] > 0 and rem[o.i] > 0:
                    ln = VLEN - rem[o.i]
                    place(o, "alu", (o.op, d + ln, a0 + ln, a1 + ln))
                    rem[o.i] -= 1
                if rem[o.i] == 0:
                    del rem[o.i]
                    finish(o, t)
                else:
                    alu_partial.append(o)
                progressed = True
        for item in spill:
            aside.append(item)
        for item in aside:
            heapq.heappush(heaps[ENGINE[item[2].kind]] if item[2].kind == "fsel" else hv, item)
        for item in aside_a:
            heapq.heappush(ha, item)

        # ---- stores (only once every load has been placed) ----
        h = heaps["store"]
        aside = []
        while loads_left == 0 and cap["store"] > 0 and h:
            item = heapq.heappop(h)
            o = item[2]
            if any(d not in store_cyc for d in store_dep[o.i]):
                aside.append(item)
                continue
            do_single(o, "store")
            store_cyc[o.i] = t
            progressed = True
        for item in aside:
            heapq.heappush(h, item)

        if cyc:
            instrs.append(cyc)
            idle_guard = 0
        else:
            idle_guard += 1
            if not future and idle_guard > 2:
                raise SchedError("deadlock: scratch memory exhausted (too many values alive at once; "
                                 f"{used_words}/{scratch} words in use)")
            if future or idle_guard <= 2:
                instrs.append({})  # placeholder, removed below if empty at the end
        t += 1

    instrs = [c for c in instrs if c]
    stats = {"cycles": len(instrs), "slots_used": used, "peak_scratch_words": peak,
             "vector_ops_run_on_scalar_engine": scalarized,
             "utilization": {e: round(used[e] / (limits[e] * max(1, len(instrs))), 3) for e in limits}}
    stats["_when"] = when
    return instrs, stats


def backward_times(k, ops, key, limits=LIMITS):
    """Resource-constrained list scheduling of the REVERSED dependency graph (storage ignored).
    key[op.i]: smaller = placed earlier in reversed time.  Returns {op.i: reversed completion cycle}.
    Used to derive latest-start priorities for the forward pass (forward-backward improvement)."""
    users = {}
    for o in ops:
        for v in {v for (v, _) in o.srcs}:
            users.setdefault(v, []).append(o)
    prod = {o.dst: o for o in ops if o.dst is not None}
    npred = {o.i: (len(users.get(o.dst, ())) if o.dst is not None else 0) for o in ops}
    heaps = {e: [] for e in HEAPS}
    for o in ops:
        if npred[o.i] == 0:
            heapq.heappush(heaps[ENGINE[o.kind]], (key[o.i], o.i, o))
    future, rem, partial, done = {}, {}, [], {}
    nleft, t = len(ops), 0

    def fin(o):
        nonlocal nleft
        nleft -= 1
        done[o.i] = t
        for v in {v for (v, _) in o.srcs}:
            p = prod[v]
            npred[p.i] -= 1
            if npred[p.i] == 0:
                future.setdefault(t + 1, []).append(p)

    while nleft > 0:
        for o in future.pop(t, ()):
            heapq.heappush(heaps[ENGINE[o.kind]], (key[o.i], o.i, o))
        cap = dict(limits)
        for e in ("flow", "const", "fsel"):          # flow slot: real selects, else a constant, else a flexible select
            h = heaps[e]
            while cap["flow"] > 0 and h:
                cap["flow"] -= 1
                fin(heapq.heappop(h)[2])
        h, hc = heaps["load"], heaps["const"]
        while cap["load"] > 0 and (h or hc):
            if hc and (not h or hc[0][:2] < h[0][:2]):
                cap["load"] -= 1
                fin(heapq.heappop(hc)[2])
                continue
            o = h[0][2]
            if o.kind == "gather":
                r = rem.get(o.i, VLEN)
                n = min(r, cap["load"])
                cap["load"] -= n
                if r - n == 0:
                    rem.pop(o.i, None)
                    heapq.heappop(h)
                    fin(o)
                else:
                    rem[o.i] = r - n
            else:
                heapq.heappop(h)
                cap["load"] -= 1
                fin(o)
        for e in ("store",):
            h = heaps[e]
            while cap[e] > 0 and h:
                cap[e] -= 1
                fin(heapq.heappop(h)[2])
        for o in partial[:]:
            n = min(rem[o.i], cap["alu"])
            cap["alu"] -= n
            rem[o.i] -= n
            if rem[o.i] == 0:
                del rem[o.i]
                partial.remove(o)
                fin(o)
        hv, ha = heaps["valu"], heaps["alu"]
        cand = []
        hf = heaps["fsel"]
        while (hv or hf) and len(cand) < cap["valu"] + cap["alu"] // VLEN + 1:
            cand.append(heapq.heappop(hf if hf and (not hv or hf[0][:2] < hv[0][:2]) else hv))
        fixed = [c for c in cand if c[2].kind != "valu"]
        flex = [c for c in cand if c[2].kind == "valu"]
        order = fixed[:cap["valu"]]
        back = fixed[cap["valu"]:]
        room = cap["valu"] - len(order)
        order += flex[:room]
        spill = flex[room:][::-1]
        for c in order:
            fin(c[2])
        while cap["alu"] > 0 and (ha or spill):
            if ha and (not spill or ha[0][:2] < spill[-1][:2]):
                cap["alu"] -= 1
                fin(heapq.heappop(ha)[2])
            else:
                c = spill.pop()
                o = c[2]
                if cap["alu"] < 4:
                    back.append(c)
                    continue
                n = min(VLEN, cap["alu"])
                cap["alu"] -= n
                if n == VLEN:
                    fin(o)
                else:
                    rem[o.i] = VLEN - n
                    partial.append(o)
        for c in spill + back:
            heapq.heappush(heaps["fsel"] if c[2].kind == "fsel" else hv, c)
        t += 1
    return done


def schedule_fbi(k, iters=8, seeds=(("order", 0), ("mix", 2)), jitter=0.0, rng=None, **kw):
    """Forward-backward improvement: alternate a reversed pass (gives every op a latest-start
    time) with a real forward pass that uses those times as priorities.  Keeps the best."""
    ops = live_ops(k)
    rank = {o.i: r for r, o in enumerate(ops)}
    best = None
    for mode, alpha in seeds:
        try:
            ins, st = schedule(k, mode, alpha, **kw)
        except SchedError:
            continue
        cur = (ins, st)
        if best is None or st["cycles"] < best[1]["cycles"]:
            best = cur
        for it in range(iters):
            when = cur[1]["_when"]
            key = {o.i: (-when[o.i], -rank[o.i]) for o in ops}
            done = backward_times(k, ops, key)
            if jitter and rng:
                prio = {o.i: (-done[o.i] + rng.uniform(-jitter, jitter), rank[o.i]) for o in ops}
            else:
                prio = {o.i: (-done[o.i], rank[o.i]) for o in ops}
            try:
                ins, st = schedule(k, prio=prio, **kw)
            except SchedError:
                break
            cur = (ins, st)
            if st["cycles"] < best[1]["cycles"]:
                best = cur
    if best is None:
        raise SchedError("scheduling failed (scratch memory exhausted under every policy)")
    return best


POLICIES = (("order", 0), ("mix", 0.5), ("mix", 1), ("mix", 2), ("mix", 3), ("mix", 5), ("mix", 8), ("height", 0))


def compile_best(k, effort=1, policies=POLICIES):
    """Deterministic: try every greedy policy, then forward-backward improvement; return the shortest."""
    best = None
    errs = []
    for mode, alpha in policies:
        try:
            ins, st = schedule(k, mode, alpha)
        except KError as e:
            errs.append(f"{mode}/{alpha}: {e}")
            continue
        if best is None or st["cycles"] < best[1]["cycles"]:
            st["policy"] = [mode, alpha]
            best = (ins, st)
    if best is None:
        raise KError("scheduling failed: " + "; ".join(errs[:2]))
    if effort and len(live_ops(k)) <= 40000:
        try:
            ins, st = schedule_fbi(k, iters=10 * effort, seeds=(tuple(best[1]["policy"]), ("order", 0)))
            if st["cycles"] < best[1]["cycles"]:
                st["policy"] = ["fbi"]
                best = (ins, st)
        except KError:
            pass
    best[1].pop("_when", None)
    return best


def profile(k, mems):
    """Value profile of the LIVE program over several memory images (plain measurement, like a
    profiler): per source line, which loads always hit few addresses, which select conditions
    never change, which ops always produce the same value."""
    live = {o.i for o in live_ops(k)}
    addr_rng, cond, const = {}, {}, {}
    for mem in mems:
        val = [None] * len(k.width)
        mem0 = list(mem)
        for o in k.ops:
            kd = o.kind
            S = lambda r: (val[r[0]][r[1]] if isinstance(val[r[0]], list) else val[r[0]])
            if kd == "const": r = o.imm
            elif kd == "valu":
                a, b = val[o.srcs[0][0]], val[o.srcs[1][0]]
                r = [_alu(o.op, a[i], b[i]) for i in range(VLEN)]
            elif kd == "madd":
                a, b, c = (val[x[0]] for x in o.srcs)
                r = [(a[i] * b[i] + c[i]) & M32 for i in range(VLEN)]
            elif kd == "alu": r = _alu(o.op, S(o.srcs[0]), S(o.srcs[1]))
            elif kd == "bcast": r = [S(o.srcs[0])] * VLEN
            elif kd == "gather":
                a = val[o.srcs[0][0]]
                r = [mem0[x] for x in a]
                lo, hi = addr_rng.get(o.i, (1 << 40, -1))
                addr_rng[o.i] = (min(lo, min(a)), max(hi, max(a)))
            elif kd == "load":
                a = S(o.srcs[0]); r = mem0[a]
                lo, hi = addr_rng.get(o.i, (1 << 40, -1))
                addr_rng[o.i] = (min(lo, a), max(hi, a))
            elif kd == "vload":
                a = S(o.srcs[0]); r = mem0[a:a + VLEN]
            elif kd == "vsel":
                c, a, b = (val[x[0]] for x in o.srcs)
                r = [a[i] if c[i] != 0 else b[i] for i in range(VLEN)]
                t = cond.setdefault(o.i, [0, 0])
                for x in c: t[1 if x != 0 else 0] += 1
            elif kd == "fsel":
                c, a, b = (val[x[0]] for x in o.srcs[:3])
                r = [a[i] if c[i] != 0 else b[i] for i in range(VLEN)]
            elif kd == "sel":
                c = S(o.srcs[0]); r = S(o.srcs[1]) if c != 0 else S(o.srcs[2])
                cond.setdefault(o.i, [0, 0])[1 if c != 0 else 0] += 1
            else:
                continue
            val[o.dst] = r
            if o.i in live and kd in ("valu", "madd", "alu", "vsel", "sel", "gather", "load"):
                flat = r if isinstance(r, list) else [r]
                c0 = const.get(o.i, flat[0])
                const[o.i] = c0 if (c0 is not None and all(x == c0 for x in flat)) else None
    def describe(seq):
        """compress a per-instance label sequence (creation order): smallest period + run lengths"""
        n = len(seq)
        per = n
        for p in range(1, n // 2 + 1):
            if n % p == 0 and all(seq[i] == seq[i % p] for i in range(n)):
                per = p
                break
        runs, i = [], 0
        while i < per:
            j = i
            while j + 1 < per and seq[j + 1] == seq[i]:
                j += 1
            runs.append((f"#{i}" if i == j else f"#{i}-{j}") + f": {seq[i]}")
            i = j + 1
        if len(runs) > 14:
            return ""
        head = (f"in creation order the {n} instances repeat with period {per}; within one period: "
                if per < n else f"in creation order over the {n} instances: ")
        return head + ", ".join(runs)

    lines = {}
    for o in k.ops:
        if o.i not in live or not o.line:
            continue
        L = lines.setdefault((o.line, o.kind if o.kind not in ("alu", "valu") else o.op), {"n": 0, "span": {}, "ctrue": 0, "cfalse": 0, "const": 0, "ex": {}, "seq": []})
        L["n"] += 1
        if o.i in cond:
            f_, t_ = cond[o.i]
            L["seq"].append("always true" if f_ == 0 else "always false" if t_ == 0 else "varies")
        elif o.i in addr_rng and o.kind == "gather":
            lo_, hi_ = addr_rng[o.i]
            sp_ = 1
            while sp_ < hi_ - lo_ + 1: sp_ *= 2
            L["seq"].append(f"window<={sp_}")
        if o.i in addr_rng and o.kind in ("gather", "load") and (o.kind == "gather" or o.srcs[0][0] not in k.cval):
            lo, hi = addr_rng[o.i]
            sp = 1
            while sp < hi - lo + 1: sp *= 2
            L["span"][sp] = L["span"].get(sp, 0) + 1
            L["ex"].setdefault(sp, (lo, hi))
        if o.i in cond:
            f, t = cond[o.i]
            if f == 0: L["ctrue"] += 1
            if t == 0: L["cfalse"] += 1
        if const.get(o.i) is not None and o.kind != "load" and o.dst not in k.cval:
            L["const"] += 1
    out = []
    for (line, kind), L in sorted(lines.items()):
        n = L["n"]
        if L["span"] and min(L["span"]) <= 64:
            parts = [f"{c} of them only ever read addresses within a window of {sp} (e.g. {L['ex'][sp][0]}..{L['ex'][sp][1]})"
                     for sp, c in sorted(L["span"].items()) if sp <= 64]
            d = describe(L["seq"]) if kind == "gather" else ""
            out.append(f"line {line}: {kind} x{n}: " + "; ".join(parts) + (f" ({d})" if d else ""))
        if L["ctrue"] or L["cfalse"]:
            d = describe(L["seq"])
            out.append(f"line {line}: select x{n}: condition was ALWAYS true in {L['ctrue']} of them, ALWAYS false in {L['cfalse']} of them"
                       + (f" ({d})" if d else ""))
        if L["const"] and kind not in ("sel", "vsel"):
            out.append(f"line {line}: '{kind}' x{n}: {L['const']} of them produced the same constant in every lane and every run")
    return out
