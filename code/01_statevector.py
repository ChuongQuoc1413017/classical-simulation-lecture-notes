# %% [markdown]
# # 1. The state vector, and trading memory for time
# A state of $n$ qubits is a list of $2^n$ complex numbers, and a gate updates it in place. We measure how the cost grows. Then we
# compute an amplitude the opposite way, as a sum over paths, which needs almost no memory but very many steps.

# %%
import time
import numpy as np
from common import *
from simulators import *

# %%
rng = np.random.default_rng(0)
bell = apply_gate(apply_gate(zero_state(2), H, [0]), CNOT, [0, 1])
print("Bell state:", np.round(bell, 3)); print("10 samples:", [format(b, "02b") for b in sample(bell, 10, rng)])

# %% [markdown]
# ### Time per gate

# %%
def best_time(f, repeats=5):
    times = []
    for _ in range(repeats):
        t = time.perf_counter(); f(); times.append(time.perf_counter() - t)
    return min(times)

ns = np.arange(6, 25, 2)
U = random_unitary(4, rng)
gate_time = [best_time(lambda: apply_gate(psi, U, [1, n - 2])) for n in ns for psi in [np.full(2**n, 2**(-n/2), complex)]]
for n, t in zip(ns, gate_time): print(f"n={n:2d}  memory {16*2.0**n/2**20:9.3f} MiB   {t*1e3:9.3f} ms per two-qubit gate")
growth = (gate_time[-1] / gate_time[-4]) ** (1 / (ns[-1] - ns[-4])); print(f"growth per qubit for large n: {growth:.2f}")

# %% [markdown]
# ### Sum over paths
# Layers of Hadamard gates (each doubles the number of paths) and CZ gates (which do not).

# %%
n = 3
def layered(depth):
    circuit = []
    for _ in range(depth):
        circuit += [(H, [q], n) for q in range(n)] + [(CZ, [q, q+1], n) for q in range(n-1)] + [(T, [q], n) for q in range(n)]
    return circuit
paths, path_time, gap = [], [], 0
for depth in range(1, 7):
    c = layered(depth); t = time.perf_counter(); a, p = amplitude(c, 0); path_time.append(time.perf_counter() - t); paths.append(p)
    psi = zero_state(n)
    for gate, q, _ in c: psi = apply_gate(psi, gate, q)
    gap = max(gap, abs(a - psi[0])); print(f"depth {depth}: {p:7d} paths, {path_time[-1]:.4f} s, amplitude {a:.4f}, state vector {psi[0]:.4f}")

# %%
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
ax[0].semilogy(ns, np.array(gate_time)*1e3, "o", color=BLUE, ms=4); ax[0].semilogy(ns[4:], gate_time[-1]*1e3*2.0**(ns[4:]-ns[-1]), color=GREY, lw=1, label=r"$\propto 2^n$")
ax[0].set(xlabel="qubits $n$", ylabel="ms per gate", title="state vector"); ax[0].legend()
ax[1].semilogy(range(1, 7), paths, "s-", color=RED, ms=4, lw=1, label="paths, 3 qubits"); ax[1].axhline(2**n, color=BLUE, lw=1, ls="--", label="amplitudes stored: 8")
ax[1].set(xlabel="circuit depth", ylabel="count", title="sum over paths"); ax[1].legend(fontsize=8); fig.tight_layout(); save_figure(fig, "exp-statevector")
save_results("statevector", ns=ns, gate_ms=np.array(gate_time)*1e3, growth=growth, paths=paths, gap=gap)
