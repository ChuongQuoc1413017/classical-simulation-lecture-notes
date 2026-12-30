# %% [markdown]
# # 10. Complexity: what an amplitude can count, and how costs grow
# First we turn a counting problem into a single amplitude. Then we compare how the memory of four methods grows on the same family of circuits, at fixed depth and at depth $n$.

# %%
import itertools
import numpy as np
from common import *
from simulators import *

# %% [markdown]
# ### An amplitude counts solutions
# Let $f$ be a cubic polynomial over bits, modulo 2. A layer of Hadamards, the gates $Z$, $CZ$, $CCZ$ for the terms of $f$, and Hadamards again give
# $\langle0^n|U|0^n\rangle=1-2\,\#f/2^n$, where $\#f$ is the number of inputs with $f=1$.

# %%
# [snippet: counting]
def counting_circuit(terms, n):
    """terms: tuples of 1 to 3 variables. Example: (0,), (1, 2) means f = x0 + x1 x2."""
    phase = lambda k: np.diag([1] * (2**k - 1) + [-1]).astype(complex)      # Z, CZ or CCZ
    layer = [(H, [q]) for q in range(n)]
    return layer + [(phase(len(t)), list(t)) for t in terms] + layer

def count_solutions(terms, n):
    """The number of x with f(x) = 1, read off from one amplitude."""
    zero = {q: np.array([1, 0]) for q in range(n)}
    t, l = network(counting_circuit(terms, n), zero, zero)
    return round((1 - contract(t, l, best_plan(l)[0]).real) * 2**n / 2)
# [end]

rng = np.random.default_rng(0); rows = []
for n in (6, 8, 10, 12):
    terms = [t for t in (tuple(sorted(rng.choice(n, k, replace=False).tolist())) for k in rng.integers(1, 4, 2*n))]
    brute = sum(sum(all(x[i] for i in t) for t in terms) % 2 for x in itertools.product((0, 1), repeat=n)); rows.append((n, len(terms), brute, count_solutions(terms, n)))
    print("n=%d, %d terms: brute force %d, from the amplitude %d" % rows[-1])

# %% [markdown]
# ### Growth of memory
# Chain with generic angles, as in notebook 9. We count complex (or real) numbers stored by each exact method.

# %%
phi, theta, gamma = 0.9, 0.7, 0.4; zz = np.kron(Z, Z); plus = np.ones(2) / np.sqrt(2)
def costs(n, rounds, pauli=True):
    m = MPS([plus] * n, chi=10**6, cutoff=1e-10); size = 0
    for _ in range(rounds):
        for i in range(n-1): m.gate2(rotation(zz, phi), i)
        for q in range(n): m.gate1(rotation(Z, gamma) @ rotation(X, theta), q)
        size = max(size, sum(A.size for A in m.A))
    circuit = [g for _ in range(rounds) for g in [(rotation(zz, phi), [i, i+1]) for i in range(n-1)] + [(rotation(Z, gamma) @ rotation(X, theta), [q]) for q in range(n)]]
    ends = {q: plus for q in range(n)}; width = best_plan(network(circuit, ends, ends)[1], 6)[1]; words = None
    if pauli:
        o, words = PauliSum(1 << n//2, 0), 1
        for _ in range(rounds):
            for k in range(n): o.rotate(0, 1 << k, gamma); o.rotate(1 << k, 0, theta)
            for i in range(n-1): o.rotate(0, 3 << i, phi)
            words = max(words, len(o.c))
    return dict(state=2**n, mps=size, network=2**width, pauli=words)
fixed_n, deep_n = [4, 6, 8, 10, 12, 16, 20, 24], [4, 5, 6, 7, 8, 9, 10, 11, 12]
fixed = [costs(n, 3) for n in fixed_n]; deep = [costs(n, n, n <= 9) for n in deep_n]
print("depth 3:", dict(zip(fixed_n, fixed))); print("depth n:", dict(zip(deep_n, deep)))
rate = {k: np.exp(np.polyfit([n for n, d in zip(deep_n, deep) if d[k] and n >= 6], [np.log(d[k]) for n, d in zip(deep_n, deep) if d[k] and n >= 6], 1)[0]) for k in deep[0]}
print("growth factor per qubit at depth n:", {k: round(float(v), 2) for k, v in rate.items()})

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
for a, x, d, title in ((ax[0], fixed_n, fixed, "depth 3"), (ax[1], deep_n, deep, "depth $n$")):
    for key, c, m, lab in (("state", "k", "o", "state vector"), ("mps", BLUE, "s", "MPS"), ("network", GREEN, "v", "largest tensor"), ("pauli", RED, "^", "Pauli words")):
        pts = [(n, v[key]) for n, v in zip(x, d) if v[key]]; a.semilogy(*zip(*pts), m + "-", color=c, ms=4, lw=1, label=lab)
    a.set(xlabel="qubits $n$", title=title)
ax[0].set_ylabel("numbers stored"); ax[0].legend(fontsize=7); fig.tight_layout(); save_figure(fig, "exp-complexity")
save_results("complexity", rows=rows, fixed_n=fixed_n, fixed=fixed, deep_n=deep_n, deep=deep, rate=rate)
