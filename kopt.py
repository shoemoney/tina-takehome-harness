"""
kopt: optimizer passes for kir programs (written by Fable, not by the model).

Input: a correct kir.K program.  Output: a new kir.K computing the same stores with fewer / cheaper ops.

Passes (all generic compiler transformations, no knowledge of the kernel being compiled):
  1. range analysis        intervals per value (mod 2**32); folds comparisons and selects that are decided
  2. linear-form analysis  value = const + sum(coeff * base); recognises addresses built from 0/1 values
  3. lazy affine values    m*rep + d is only materialised when a non-affine op needs it (fuses + * << madd chains)
  4. lazy xor constants    rep ^ K is carried symbolically and sunk into broadcasts / select trees for free
  5. uniform scalarisation a vector op whose operands are all broadcasts runs once on the scalar engine
  6. gather lowering       a gather whose address is const + sum(w_i * bit_i) over few 0/1 values becomes a
                           table lookup (select tree / arithmetic blend) over values loaded once
The lowering choices are knobs ("opt.*") searched by the harness tuner.
"""
import kir
from kir import M32, VLEN

W = 1 << 32
FULL = (0, W - 1)


def norm(r):
    """interval in Z -> true unsigned interval, or FULL if it may wrap"""
    lo, hi = r
    if hi - lo >= W:
        return FULL
    q = lo // W
    if hi // W != q:
        return FULL
    return (lo - q * W, hi - q * W)


class Analysis:
    def __init__(self, k):
        self.k = k
        n = len(k.width)
        self.rng = [FULL] * n       # interval in Z (congruent mod 2**32); use norm() for the true range
        self.lc = [None] * n        # ({base_vid: coeff}, const)
        self.depth = [0] * n
        self.opdepth = {}
        for o in k.ops:
            d = 1 + max([self.depth[v] for (v, _) in o.srcs], default=0)
            self.opdepth[o.i] = d
            if o.dst is None:
                continue
            self.depth[o.dst] = d
            self.rng[o.dst] = self._range(o)
            self.lc[o.dst] = self._lc(o)
            pt = norm(self.rng[o.dst])
            if pt[0] == pt[1] and k.width[o.dst] == VLEN:
                self.lc[o.dst] = ({}, pt[0])      # value is a known constant

    # -- ranges ---------------------------------------------------------------
    def R(self, ref):
        return self.rng[ref[0]]

    def _range(self, o):
        kd = o.kind
        if kd == "const":
            return (o.imm, o.imm)
        if kd == "bcast":
            return self.R(o.srcs[0])
        if kd in ("load", "vload", "gather"):
            return FULL
        if kd in ("sel", "vsel"):
            c = norm(self.R(o.srcs[0]))
            if c[0] > 0:
                return self.R(o.srcs[1])
            if c[1] == 0:
                return self.R(o.srcs[2])
            a, b = norm(self.R(o.srcs[1])), norm(self.R(o.srcs[2]))
            return (min(a[0], b[0]), max(a[1], b[1]))
        if kd == "madd":
            a, b, c = (self.R(s) for s in o.srcs)
            p = self._mul(a, b)
            return FULL if p is None else self._clip((p[0] + c[0], p[1] + c[1]))
        a, b = self.R(o.srcs[0]), self.R(o.srcs[1])
        op = o.op
        if op == "+":
            return self._clip((a[0] + b[0], a[1] + b[1]))
        if op == "-":
            return self._clip((a[0] - b[1], a[1] - b[0]))
        if op == "*":
            p = self._mul(a, b)
            return FULL if p is None else self._clip(p)
        na, nb = norm(a), norm(b)
        if op == "<<":
            if nb[0] == nb[1] and nb[0] < 32:
                return self._clip((a[0] << nb[0], a[1] << nb[0]))
            return FULL
        if op == ">>":
            if nb[0] == nb[1]:
                return (na[0] >> nb[0], na[1] >> nb[0])
            return (0, na[1])
        if op == "&":
            return (0, min(na[1], nb[1]))
        if op == "%":
            return (0, min(na[1], nb[1] - 1)) if nb[0] > 0 else FULL
        if op == "//":
            return (na[0] // nb[1], na[1] // nb[0]) if nb[0] > 0 else FULL
        if op in ("|", "^"):
            bits = max(na[1].bit_length(), nb[1].bit_length())
            return (0, (1 << bits) - 1)
        if op == "<":
            if na[1] < nb[0]:
                return (1, 1)
            if na[0] >= nb[1]:
                return (0, 0)
            return (0, 1)
        if op == "==":
            if na[0] == na[1] == nb[0] == nb[1]:
                return (1, 1)
            if na[1] < nb[0] or nb[1] < na[0]:
                return (0, 0)
            return (0, 1)
        return FULL

    @staticmethod
    def _clip(r):
        return r if r[1] - r[0] < W else FULL

    @staticmethod
    def _mul(a, b):
        if a[0] == a[1]:
            a, b = b, a
        if b[0] != b[1]:
            return None
        m = b[0]
        if m >= W // 2:      # treat as a negative multiplier
            m -= W
        x, y = a[0] * m, a[1] * m
        return (min(x, y), max(x, y))

    # -- linear forms -----------------------------------------------------------
    def _lc(self, o):
        kd = o.kind
        me = ({o.dst: 1}, 0)
        if kd == "const":
            return ({}, o.imm)
        if self.k.width[o.dst] != VLEN:
            return me
        if kd == "bcast":
            c = self.k.cval.get(o.srcs[0][0]) if o.srcs[0][1] in (0, None) and self.k.width[o.srcs[0][0]] == 1 else None
            return ({}, c) if c is not None else me

        def L(ref):
            return self.lc[ref[0]]

        def cst(ref):
            t, c = self.lc[ref[0]]
            return c if not t else None

        def add(x, y, s=1):
            t = dict(x[0])
            for b, w in y[0].items():
                t[b] = (t.get(b, 0) + s * w) & M32
                if t[b] == 0:
                    del t[b]
            return (t, (x[1] + s * y[1]) & M32) if len(t) <= 8 else None

        def scale(x, m):
            t = {b: (w * m) & M32 for b, w in x[0].items()}
            return ({b: w for b, w in t.items() if w}, (x[1] * m) & M32)

        r = None
        if kd == "valu":
            a, b = o.srcs
            if o.op == "+":
                r = add(L(a), L(b))
            elif o.op == "-":
                r = add(L(a), L(b), -1)
            elif o.op == "*":
                if cst(b) is not None:
                    r = scale(L(a), cst(b))
                elif cst(a) is not None:
                    r = scale(L(b), cst(a))
            elif o.op == "<<" and cst(b) is not None and cst(b) < 32:
                r = scale(L(a), 1 << cst(b))
        elif kd == "madd":
            a, b, c = o.srcs
            if cst(b) is not None:
                r = add(scale(L(a), cst(b)), L(c))
            elif cst(a) is not None:
                r = add(scale(L(b), cst(a)), L(c))
        elif kd == "vsel":
            c = norm(self.R(o.srcs[0]))
            if c[0] > 0:
                r = L(o.srcs[1])
            elif c[1] == 0:
                r = L(o.srcs[2])
            else:
                ka, kb = cst(o.srcs[1]), cst(o.srcs[2])
                cb = norm(self.R(o.srcs[0]))
                if ka is not None and kb is not None and cb == (0, 1):
                    # kb + cond*(ka-kb)
                    r = add(({}, kb), scale(L(o.srcs[0]), (ka - kb) & M32))
        return r if r is not None else me

    def is_bit(self, vid):
        return norm(self.rng[vid]) in ((0, 1), (0, 0), (1, 1))


class Optimizer:
    def __init__(self, k, knobs=None, declared=None):
        self.k = k
        self.A = Analysis(k)
        self.knobs = knobs or {}
        self.declared = declared
        self.nk = kir.K()
        self.D = [None] * len(k.width)
        self.nhi = {}                 # new vid -> known upper bound
        self._vl = {}
        self.stats = {"gathers_lowered": 0, "gathers_kept": 0, "selects_folded": 0, "compares_folded": 0}
        self.flex = self.knob("flexsel", True, [True, False])
        self._classes = self._classify()

    # -- knobs ------------------------------------------------------------------
    def knob(self, name, default, choices):
        name = "opt." + name
        if self.declared is not None:
            self.declared[name] = {"default": default, "choices": list(choices)}
        v = self.knobs.get(name, default)
        return v if v in choices else default

    # -- gather classes -----------------------------------------------------------
    def _bits_of(self, vid):
        """address vid -> (const, [(base_vid, weight)]) if it is const + sum(weight * bit), else None"""
        lc = self.A.lc[vid]
        if lc is None:
            return None
        terms, c = lc
        if any(not self.A.is_bit(b) for b in terms):
            return None
        return c, sorted(terms.items())

    def _classify(self):
        """eligible gathers grouped by (number of address bits, dependency depth) in program order"""
        live = {o.i for o in kir.live_ops(self.k)}
        groups = {}
        for o in self.k.ops:
            if o.kind == "gather" and o.i in live:
                b = self._bits_of(o.srcs[0][0])
                if b is not None and 1 <= len(b[1]) <= 6:
                    groups.setdefault(len(b[1]), {}).setdefault(self.A.opdepth[o.i], []).append(o.i)
        cls = {}
        for n, byd in groups.items():
            for j, d in enumerate(sorted(byd)):
                ids = byd[d]
                name = f"n{n}p{j}"
                frac = self.knob(f"{name}.frac", 1.0 if n <= 3 else 0.0, [i / 16 for i in range(17)])
                rev = self.knob(f"{name}.from", "start", ["start", "end"])
                first = self.knob(f"{name}.first", "blend", ["blend", "sel"])
                rest = self.knob(f"{name}.rest", "sel", ["sel", "blend2"])
                cnt = int(round(frac * len(ids)))
                chosen = set(ids[:cnt] if rev == "start" else ids[len(ids) - cnt:])
                for i in ids:
                    cls[i] = (i in chosen, first, rest)
        return cls

    # -- descriptor helpers ---------------------------------------------------------
    def vconst(self, v):
        return self.nk.vconst(v & M32)

    def constv(self, d):
        if d[0] == "uni":
            s = d[1]
            if s.lane is None:
                return self.nk.cval.get(s.vid)
        return None

    def inv32(self, m):
        return pow(m, -1, W)

    def force(self, d):
        nk = self.nk
        t = d[0]
        if t == "val":
            return d[1]
        if t == "aff":
            _, rep, m, c = d
            if m == 1:
                return rep if c == 0 else rep + self.vconst(c)
            if m == M32:
                return self.vconst(c) - rep
            return nk.madd(rep, self.vconst(m), self.vconst(c))
        if t == "xor":
            return d[1] if d[2] == 0 else d[1] ^ self.vconst(d[2])
        if t == "uni":
            return nk.bcast(d[1])
        if t == "sel":
            _, c, a, b = d
            return nk.select(c, self.force(a), self.force(b))
        if t == "blend":
            _, c, s1, s0 = d
            if self.flex:
                return nk.fsel(c, nk.bcast(s1), nk.bcast(s0), nk.bcast(nk.op("-", s1, s0)))
            return nk.madd(c, nk.bcast(nk.op("-", s1, s0)), nk.bcast(s0))
        if t == "blend2":
            _, c, a, b = d
            fa, fb = self.force(a), self.force(b)
            return nk.madd(c, fa - fb, fb)
        raise kir.KError("bad descriptor")

    def sinkable(self, d):
        t = d[0]
        if t in ("uni", "blend"):
            return True
        if t in ("sel", "blend2"):
            return self.sinkable(d[2]) and self.sinkable(d[3])
        return False

    def push_xor(self, d, kap):
        """descriptor for d ^ kap with the constant pushed into uniform leaves (no vector op)"""
        if kap == 0:
            return d
        t = d[0]
        if t == "uni":
            return ("uni", self.nk.op("^", d[1], kap))
        if t == "blend":
            return ("blend", d[1], self.nk.op("^", d[2], kap), self.nk.op("^", d[3], kap))
        if t in ("sel", "blend2"):
            return (t, d[1], self.push_xor(d[2], kap), self.push_xor(d[3], kap))
        raise kir.KError("not sinkable")

    def as_xor(self, d):
        if d[0] == "xor":
            return d[1], d[2]
        return self.force(d), 0

    def as_aff(self, d):
        t = d[0]
        if t == "aff":
            return d[1], d[2], d[3]
        if t == "xor" and d[2] != 0:
            kap = d[2]
            hi = self.nhi.get(d[1].vid)
            if hi is not None and hi <= kap and (kap & (kap + 1)) == 0:
                return d[1], M32, kap          # (2**j - 1) - rep
        return self.force(d), 1, 0

    def as_cond(self, d, bit):
        """(rep, inverted): value != 0  <=>  (rep != 0) xor inverted.  Only for 0/1 values when bit."""
        if bit:
            if d[0] == "xor" and d[2] == 1 and self.nhi.get(d[1].vid, W) <= 1:
                return d[1], True
            if d[0] == "aff" and d[2] == M32 and d[3] == 1 and self.nhi.get(d[1].vid, W) <= 1:
                return d[1], True
        return self.force(d), False

    def lin2(self, ra, ma, rb, mb, c):
        """descriptor for ma*ra + mb*rb + c using one vector op"""
        nk = self.nk
        ma &= M32
        mb &= M32
        if ma == 1 and mb == 1:
            return ("aff", ra + rb, 1, c & M32)
        if mb & 1:
            f = (ma * self.inv32(mb)) & M32
            rep = ra + rb if f == 1 else nk.madd(ra, self.vconst(f), rb)
            return ("aff", rep, mb, c & M32)
        if ma & 1:
            f = (mb * self.inv32(ma)) & M32
            rep = ra + rb if f == 1 else nk.madd(rb, self.vconst(f), ra)
            return ("aff", rep, ma, c & M32)
        fb = self.force(("aff", rb, mb, 0))
        return ("aff", nk.madd(ra, self.vconst(ma), fb), 1, c & M32)

    def scale(self, d, m):
        k = self.constv(d)
        if k is not None:
            return ("uni", self.nk.const((k * m) & M32))
        rep, ma, c = self.as_aff(d)
        return ("aff", rep, (ma * m) & M32, (c * m) & M32)

    def add(self, da, db, sign=1):
        nk = self.nk
        if da[0] == "uni" and db[0] == "uni":
            return ("uni", nk.op("+" if sign == 1 else "-", da[1], db[1]))
        ka, kb = self.constv(da), self.constv(db)
        if kb is not None:
            rep, m, c = self.as_aff(da)
            return ("aff", rep, m, (c + sign * kb) & M32)
        if ka is not None:
            rep, m, c = self.as_aff(db)
            return ("aff", rep, (sign * m) & M32, (ka + sign * c) & M32)
        ra, ma, ca = self.as_aff(da)
        rb, mb, cb = self.as_aff(db)
        return self.lin2(ra, ma, rb, sign * mb, ca + sign * cb)

    # -- scalar refs ---------------------------------------------------------------
    def S(self, ref):
        vid, lane = ref
        d = self.D[vid]
        if self.k.width[vid] == 1:
            return d[1]
        return self.force(d)[lane]

    # -- main ------------------------------------------------------------------------
    def run(self):
        k, nk, A = self.k, self.nk, self.A
        live = {o.i for o in kir.live_ops(k)}
        for o in k.ops:
            if o.i not in live:
                continue
            nk._line = o.line
            kd = o.kind
            if kd == "const":
                self.D[o.dst] = ("val", nk.const(o.imm))
            elif kd == "load":
                self.D[o.dst] = ("val", nk.load(self.S(o.srcs[0])))
            elif kd == "vload":
                self.D[o.dst] = ("val", nk.vload(self.S(o.srcs[0])))
            elif kd == "alu":
                self.D[o.dst] = ("val", nk.op(o.op, self.S(o.srcs[0]), self.S(o.srcs[1])))
            elif kd == "sel":
                self.D[o.dst] = ("val", nk.select(self.S(o.srcs[0]), self.S(o.srcs[1]), self.S(o.srcs[2])))
            elif kd == "store":
                nk.store(self.S(o.srcs[0]), self.S(o.srcs[1]))
            elif kd == "vstore":
                nk.vstore(self.S(o.srcs[0]), self.force(self.D[o.srcs[1][0]]))
            elif kd == "bcast":
                self.D[o.dst] = ("uni", self.S(o.srcs[0]))
            elif kd == "valu":
                self.D[o.dst] = self.valu(o)
            elif kd == "madd":
                self.D[o.dst] = self.madd(o)
            elif kd == "vsel":
                self.D[o.dst] = self.vsel(o)
            elif kd == "gather":
                self.D[o.dst] = self.gather(o)
        nk._line = 0
        nk.probes = []
        return nk

    def emit(self, op, a, b, hi=None):
        r = self.nk.op(op, a, b)
        if hi is not None:
            self.nhi[r.vid] = hi
        return r

    def valu(self, o):
        nk, A = self.nk, self.A
        op = o.op
        da, db = self.D[o.srcs[0][0]], self.D[o.srcs[1][0]]
        r = norm(A.rng[o.dst])
        if op in ("<", "==") and r[0] == r[1]:
            self.stats["compares_folded"] += 1
            return ("uni", nk.const(r[0]))
        if da[0] == "uni" and db[0] == "uni":
            return ("uni", nk.op(op, da[1], db[1]))
        ka, kb = self.constv(da), self.constv(db)
        if op == "+":
            return self.add(da, db)
        if op == "-":
            return self.add(da, db, -1)
        if op == "*":
            if kb is not None:
                return self.scale(da, kb)
            if ka is not None:
                return self.scale(db, ka)
        if op == "<<" and kb is not None and kb < 32:
            return self.scale(da, 1 << kb)
        if op == "%" and kb is not None and kb > 0 and (kb & (kb - 1)) == 0:
            op, kb = "&", kb - 1
            db = ("uni", nk.const(kb))
        if op == "^":
            if kb is not None or ka is not None:
                d, kc = (da, kb) if kb is not None else (db, ka)
                if self.sinkable(d):
                    return self.push_xor(d, kc)
                rep, kap = self.as_xor(d)
                return ("xor", rep, kap ^ kc)
            sa, sb = self.sinkable(da), self.sinkable(db)
            if sb and not sa:
                rep, kap = self.as_xor(da)
                return ("xor", rep ^ self.force(self.push_xor(db, kap)), 0)
            if sa and not sb:
                rep, kap = self.as_xor(db)
                return ("xor", rep ^ self.force(self.push_xor(da, kap)), 0)
            ra, xa = self.as_xor(da)
            rb, xb = self.as_xor(db)
            return ("xor", ra ^ rb, xa ^ xb)
        if op == "&" and (kb is not None or ka is not None):
            d, kc = (da, kb) if kb is not None else (db, ka)
            rep, kap = self.as_xor(d)
            return ("xor", self.emit("&", rep, self.vconst(kc), hi=kc), kap & kc)
        if op == "==" and kb == 0 and A.is_bit(o.srcs[0][0]):
            rep, inv = self.as_cond(da, True)            # logical not of a 0/1 value
            self.nhi.setdefault(rep.vid, 1)
            return ("val", rep) if inv else ("xor", rep, 1)
        fa, fb = self.force(da), self.force(db)
        hi = None
        if op in ("<", "=="):
            hi = 1
        elif op == ">>" and kb is not None:
            hi = M32 >> kb
        elif op == "&":
            hi = min(norm(A.R(o.srcs[0]))[1], norm(A.R(o.srcs[1]))[1])
        return ("val", self.emit(op, fa, fb, hi=hi))

    def madd(self, o):
        nk = self.nk
        da, db, dc = (self.D[s[0]] for s in o.srcs)
        ka, kb = self.constv(da), self.constv(db)
        if kb is None and ka is not None:
            da, db, ka, kb = db, da, kb, ka
        if kb is not None:
            return self.add(self.scale(da, kb), dc)
        if db[0] != "uni" and da[0] == "uni":
            da, db = db, da
        if db[0] == "uni":
            s = db[1]
            ra, ma, ca = self.as_aff(da)
            if ca != 0 and dc[0] != "uni":
                ra, ma, ca = self.force(da), 1, 0
            s2 = s if ma == 1 else nk.op("*", s, ma)
            if dc[0] == "uni":
                t = dc[1] if ca == 0 else nk.op("+", dc[1], nk.op("*", s, ca))
                return ("val", nk.madd(ra, nk.bcast(s2), nk.bcast(t)))
            rc, mc, cc = self.as_aff(dc)
            if mc == 1:
                return ("aff", nk.madd(ra, nk.bcast(s2), rc), 1, cc)
            return ("val", nk.madd(ra, nk.bcast(s2), self.force(dc)))
        return ("val", nk.madd(self.force(da), self.force(db), self.force(dc)))

    def vsel(self, o):
        A = self.A
        c, a, b = (s[0] for s in o.srcs)
        rc = norm(A.rng[c])
        if rc[0] > 0:
            self.stats["selects_folded"] += 1
            return self.D[a]
        if rc[1] == 0:
            self.stats["selects_folded"] += 1
            return self.D[b]
        bit = A.is_bit(c)
        rep, inv = self.as_cond(self.D[c], bit)
        da, db = self.D[a], self.D[b]
        if inv:
            da, db = db, da
        ka, kb = self.constv(da), self.constv(db)
        if bit and ka is not None and kb is not None:
            return ("aff", rep, (ka - kb) & M32, kb)          # kb + bit*(ka-kb), no flow slot
        return ("sel", rep, da, db)

    def leaf(self, addr):
        """scalar mem[addr] for a build-time address, loaded through shared vloads"""
        base = addr - (addr % VLEN)
        if base not in self._vl:
            self._vl[base] = self.nk.vload(self.nk.const(base))
        return self._vl[base][addr - base]

    def gather(self, o):
        nk = self.nk
        vid = o.srcs[0][0]
        bits = self._bits_of(vid)
        if bits is not None and not bits[1]:
            return ("uni", self.leaf(bits[0]))                # address is a build-time constant
        pol = self._classes.get(o.i)
        if bits is None or pol is None or not pol[0]:
            self.stats["gathers_kept"] += 1
            return ("val", nk.gather(self.force(self.D[vid])))
        self.stats["gathers_lowered"] += 1
        c, terms = bits
        sel = []
        for base, w in terms:                                 # earliest-created bit first
            rep, inv = self.as_cond(self.D[base], True)
            if inv:                                           # bit = 1 - rep
                c = (c + w) & M32
                w = (-w) & M32
            sel.append((rep, w))
        _, first, rest = pol

        def build(i, addr):
            if i < 0:
                return ("uni", self.leaf(addr & M32))
            rep, w = sel[i]
            hi, lo = build(i - 1, addr + w), build(i - 1, addr)
            if i == 0:
                return ("blend", rep, hi[1], lo[1]) if first == "blend" else ("sel", rep, hi, lo)
            return ("sel" if rest == "sel" else "blend2", rep, hi, lo)

        return build(len(sel) - 1, c)


def optimize(k, knobs=None, declared=None):
    opt = Optimizer(k, knobs, declared)
    nk = opt.run()
    nk.opt_stats = opt.stats
    return nk
