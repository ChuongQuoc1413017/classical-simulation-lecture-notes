# %% [markdown]
# # 4. Clifford circuits: a thousand entangled qubits in seconds
# The tableau stores $2n$ Pauli words instead of $2^n$ amplitudes. Entanglement costs nothing; $T$ gates are what costs.

# %%
import time
import numpy as np
from common import *
from simulators import *

# %%
rng = np.random.default_rng(0); n = 1000
t0 = time.perf_counter(); ghz = Stabilizer(n); ghz.h(0)
for q in range(n - 1): ghz.cnot(q, q + 1)
first, was_random = ghz.measure(0, rng); others = [ghz.measure(q, rng) for q in range(1, n)]; ghz_time = time.perf_counter() - t0
print(f"GHZ state of {n} qubits: first outcome {first} (random: {was_random}); all others equal: {all(o == (first, False) for o in others)}; {ghz_time:.2f} s")

# %% [markdown]
# ### Random Clifford circuits with $10n$ gates, all qubits measured

# %%
def random_clifford(n, gates, rng):
    tab = Stabilizer(n)
    for _ in range(gates):
        a, b = rng.choice(n, 2, replace=False); g = rng.integers(3)
        tab.h(a) if g == 0 else tab.s(a) if g == 1 else tab.cnot(a, b)
    return tab
sizes, times = [16, 32, 64, 128, 256, 512], []
for m in sizes:
    t0 = time.perf_counter(); tab = random_clifford(m, 10 * m, rng); [tab.measure(q, rng) for q in range(m)]; times.append(time.perf_counter() - t0)
print({m: round(s, 3) for m, s in zip(sizes, times)})

# %% [markdown]
# ### Adding T gates
# We follow one Pauli observable backwards through random circuits on 10 qubits. Clifford gates map a Pauli word to a Pauli word. Each $T$ gate can split words in two.

# %%
def words_after(t_count, seed, n=10, cliffords_between=30):
    r = np.random.default_rng(seed); o = PauliSum(1, 0); counts = [1]
    for _ in range(t_count):
        for _ in range(cliffords_between):                                    # Clifford rotations by pi/2
            a, b = r.choice(n, 2, replace=False); k = r.integers(3)
            px, pz = [(1 << int(a), 0), (0, 1 << int(a)), (0, 1 << int(a) | 1 << int(b))][k]; o.rotate(px, pz, np.pi/2)
        o.rotate(0, 1 << int(r.integers(n)), np.pi/4); counts.append(len(o.c))                                # T = R_Z(pi/4) up to a phase
    return counts
ts = np.arange(29); runs = np.array([words_after(28, s) for s in range(12)]); mean = np.exp(np.log(runs).mean(0))
print("geometric mean number of words after 0, 7, 14, 21, 28 T gates:", mean[::7].round(1))

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
ax[0].loglog(sizes, times, "o-", color=BLUE, ms=4, lw=1); ax[0].set(xlabel="qubits $n$", ylabel="seconds", title="Clifford circuit, $10n$ gates")
ax[1].semilogy(ts, runs.T, color=GREY, lw=.5, alpha=.5); ax[1].semilogy(ts, mean, color=RED, lw=1.8, label="typical"); ax[1].semilogy(ts, 2.0**ts, "k--", lw=1, label="$2^t$"); ax[1].axhline(4**10, color=BLUE, lw=1, ls=":", label="$4^{10}$")
ax[1].set(xlabel="$T$ gates $t$", ylabel="Pauli words", title="10 qubits, Clifford + $T$", ylim=(.8, 1e8)); ax[1].legend(fontsize=8); fig.tight_layout(); save_figure(fig, "exp-clifford")
save_results("clifford", ghz_n=n, ghz_seconds=ghz_time, sizes=sizes, times=times, words=mean, words_max=int(runs.max()))
