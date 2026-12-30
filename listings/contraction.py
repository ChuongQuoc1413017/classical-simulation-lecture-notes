def plan(labels, rng=None, temperature=0.0):
    """Greedy order: always merge the pair whose result adds least memory.
    Returns the pairs, log2 of the largest tensor, and log2 of the number of multiplications."""
    live = {i: frozenset(l) for i, l in enumerate(labels)}
    path, width, work, new = [], 0, 0.0, len(live)
    while len(live) > 1:
        owner, pairs = {}, set()
        for i, l in live.items():
            for k in l:
                if k in owner: pairs.add((owner[k], i))
                owner[k] = i
        if not pairs:                                          # only disconnected pieces are left
            pairs = {tuple(list(live)[:2])}
        def score(p):
            a, b = live[p[0]], live[p[1]]
            noise = temperature * rng.gumbel() * 2.0 ** max(len(a), len(b)) if temperature else 0.0
            return 2.0 ** len(a ^ b) - 2.0 ** len(a) - 2.0 ** len(b) - noise
        i, j = min(sorted(pairs), key=score)
        a, b = live.pop(i), live.pop(j)
        live[new] = a ^ b                                      # shared indices are summed
        path.append((i, j)); new += 1
        width, work = max(width, len(a ^ b)), work + 2.0 ** len(a | b)
    return path, width, np.log2(work)

def best_plan(labels, tries=20, seed=0):
    """Repeat the greedy search with some randomness and keep the cheapest plan."""
    rng = np.random.default_rng(seed)
    plans = (plan(labels, rng, t) for t in [0.0] + [0.3] * (tries - 1))
    return min(plans, key=lambda p: (p[1], p[2]))

def contract(tensors, labels, path, fixed={}):
    """Carry out a plan. Indices in `fixed` are set to 0 or 1 instead of being summed (slicing)."""
    pool = {}
    for i, (t, l) in enumerate(zip(tensors, labels)):
        for k in [k for k in l if k in fixed]:
            t, l = np.take(t, fixed[k], axis=l.index(k)), tuple(m for m in l if m != k)
        pool[i] = (t, l)
    for new, (i, j) in enumerate(path, len(pool)):
        (a, la), (b, lb) = pool.pop(i), pool.pop(j)
        shared = [k for k in la if k in lb]
        axes = [la.index(k) for k in shared], [lb.index(k) for k in shared]
        pool[new] = np.tensordot(a, b, axes), tuple(k for k in la + lb if k not in shared)
    return complex(pool.popitem()[1][0])
