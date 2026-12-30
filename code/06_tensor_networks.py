# %% [markdown]
# # 6. Tensor networks: the order decides the cost
# Any circuit is a network of small tensors, and an amplitude is the number obtained by contracting all of it. The result does not depend on the order. The cost does.

# %%
import time
import numpy as np
from joblib import Parallel, delayed
from common import *
from simulators import *

# %%
def grid_circuit(rows, cols, depth, rng):
    """Random two-qubit gates on a square grid. Four layers touch every bond once."""
    site = lambda r, c: r * cols + c
    layers = [[(site(r, c), site(r, c+1)) for r in range(rows) for c in range(0, cols-1, 2)], [(site(r, c), site(r+1, c)) for r in range(0, rows-1, 2) for c in range(cols)],
              [(site(r, c), site(r, c+1)) for r in range(rows) for c in range(1, cols-1, 2)], [(site(r, c), site(r+1, c)) for r in range(1, rows-1, 2) for c in range(cols)]]
    return [(random_unitary(4, rng), list(b)) for d in range(depth) for b in layers[d % 4]]

def amplitude_network(circuit, n):
    zero = {q: np.array([1, 0]) for q in range(n)}
    return network(circuit, zero, zero)

# %% [markdown]
# ### Check on 16 qubits, and two contraction orders

# %%
rng = np.random.default_rng(0); n = 16; circuit = grid_circuit(4, 4, 6, rng); psi = zero_state(n)
for U, q in circuit: psi = apply_gate(psi, U, q)
t, l = amplitude_network(circuit, n); path, width, work = best_plan(l); value = contract(t, l, path)
def in_time_order(labels, n):
    """State-vector order: first combine all input qubits, then apply the gates one by one."""
    state, width, work = frozenset(), 0, 0.0
    for l in labels: new = state ^ frozenset(l); work += 2.0 ** len(state | frozenset(l)); state = new; width = max(width, len(state))
    return width, np.log2(work)
time_width, time_work = in_time_order(l, n)
print(f"amplitude: contraction {value:.8f}, state vector {psi[0]:.8f}"); print(f"time order: largest tensor 2^{time_width}, work 2^{time_work:.1f}; greedy order: 2^{width}, work 2^{work:.1f}")

# %% [markdown]
# ### One hundred qubits
# A shallow circuit on a $10\times10$ grid: the state vector would need $2^{100}$ numbers.

# %%
circuit = grid_circuit(10, 10, 4, rng); t, l = amplitude_network(circuit, 100); t0 = time.perf_counter(); path, w100, work100 = best_plan(l, 10); value100 = contract(t, l, path); seconds = time.perf_counter() - t0
print(f"100 qubits, depth 4, {len(circuit)} gates: |amplitude|^2 = {abs(value100)**2:.3e}, largest tensor 2^{w100}, {seconds:.1f} s")

# %% [markdown]
# ### Depth is what hurts
# Now we only plan the contraction and record the size of the largest tensor. The state vector gives the ceiling $2^n$.

# %%
def width_of(L, depth, seed): return best_plan(amplitude_network(grid_circuit(L, L, depth, np.random.default_rng(seed)), L*L)[1], 12, seed)[1]
depths, sides = [2, 4, 6, 8, 10, 12], [3, 4, 5, 6]
jobs = [(L, d) for L in sides for d in depths]
found = dict(zip(jobs, Parallel(n_jobs=4)(delayed(width_of)(L, d, 0) for L, d in jobs)))
widths = {L: [found[L, d] for d in depths] for L in sides}
for L, v in widths.items(): print(f"{L*L:3d} qubits, depths {depths}: log2 of largest tensor {v}")

# %% [markdown]
# ### Slicing: trade memory for time
# Fixing the value of $k$ indices gives $2^k$ independent, smaller contractions. Their sum is the exact result, and they can run in parallel.

# %%
rng = np.random.default_rng(3); circuit = grid_circuit(4, 5, 6, rng); t, l = amplitude_network(circuit, 20); path, w0, work0 = best_plan(l); exact = contract(t, l, path)
def sliced_cost(labels, path, removed):
    """Width and work of the same plan when some indices are fixed."""
    live = {i: frozenset(x) - removed for i, x in enumerate(labels)}; w, c = 0, 0.0
    for new, (i, j) in enumerate(path, len(live)): a, b = live.pop(i), live.pop(j); live[new] = a ^ b; w = max(w, len(a ^ b)); c += 2.0 ** len(a | b)
    return w, c
removed, trade = frozenset(), [(0, w0, work0)]
for k in range(1, 7):                                     # greedily pick the index that helps most
    candidates = set().union(*map(set, l)) - removed; removed |= {min(sorted(candidates), key=lambda i: sliced_cost(l, path, removed | {i}))}
    w, c = sliced_cost(l, path, removed); trade.append((k, w, np.log2(c) + k))
    if k == 3: total = sum(contract(t, l, path, dict(zip(sorted(removed), map(int, format(v, "03b"))))) for v in range(8)); slice_gap = abs(total - exact)
print("sliced indices, log2 memory, log2 total work:", [(k, w, round(float(c), 1)) for k, w, c in trade]); print(f"8 slices added up: deviation {slice_gap:.1e}")

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
for (L, v), c, m in zip(widths.items(), (GREY, GREEN, VIOLET, RED), "ovs^"): ax[0].plot(depths, v, m + "-", color=c, ms=4, lw=1); ax[0].text(12.4, v[-1], f"{L*L} qubits", color=c, fontsize=8, va="center"); ax[0].plot([2, 12], [L*L, L*L], color=c, lw=.7, ls=":")
ax[0].set(xlabel="depth", ylabel=r"$\log_2$(largest tensor)", title="contraction on a square grid", xlim=(1.5, 15.5), xticks=depths)
k, w, c = zip(*trade); ax[1].plot(k, w, "o-", color=BLUE, ms=4, lw=1, label=r"$\log_2$ memory"); ax[1].plot(k, c, "s-", color=RED, ms=4, lw=1, label=r"$\log_2$ work"); ax[1].set(xlabel="sliced indices", title="20 qubits, depth 6"); ax[1].legend(fontsize=8)
fig.tight_layout(); save_figure(fig, "exp-network")
save_results("network", gap=abs(value - psi[0]), time_width=time_width, time_work=time_work, width=width, work=work, w100=w100, seconds=seconds, gates100=len(grid_circuit(10, 10, 4, rng)), p100=abs(value100)**2, depths=depths, widths={str(L*L): v for L, v in widths.items()}, trade=np.array(trade, float), slice_gap=slice_gap)
