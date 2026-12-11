# Baseline: direct scalar transliteration of the reference kernel (one element at a time).
def build(k, P):
    stages = P.HASH_STAGES
    for i in range(P.batch_size):
        idx = k.load(P.inp_indices_p + i)
        val = k.load(P.inp_values_p + i)
        for r in range(P.rounds):
            node = k.load(idx + P.forest_values_p)
            val = val ^ node
            for (op1, c1, op2, op3, c3) in stages:
                t1 = k.op(op1, val, c1)
                t2 = k.op(op3, val, c3)
                val = k.op(op2, t1, t2)
            parity = val % 2
            step = k.select(parity.eq(0), 1, 2)
            idx = idx * 2 + step
            idx = k.select(idx.lt(P.n_nodes), idx, 0)
        k.store(P.inp_values_p + i, val)
        k.store(P.inp_indices_p + i, idx)
