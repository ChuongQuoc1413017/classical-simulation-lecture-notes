# %% [markdown]
# # 8. Pauli propagation: follow the observable, forget the small terms
# Kicked Ising model on a $3\times4$ grid: five rounds of $R_X(\theta)$ on every qubit and $R_{ZZ}(-\pi/2)$ on every bond. We compute $\langle Z\rangle$ of
# one qubit backwards in time, drop words with small coefficients, and compare with the state vector.

# %%
import numpy as np
from joblib import Parallel, delayed
from common import *
from simulators import *

# %%
rows, cols, rounds = 3, 4, 5; n = rows * cols
site = lambda r, c: r * cols + c
bonds = [(site(r, c), site(r, c+1)) for r in range(rows) for c in range(cols-1)] + [(site(r, c), site(r+1, c)) for r in range(rows-1) for c in range(cols)]
target = site(1, 1); parity = np.ones(2**n, complex)
idx = np.arange(2**n); spin = [1 - 2 * (idx >> (n-1-q) & 1) for q in range(n)]
for a, b in bonds: parity = parity * np.exp(1j * np.pi/4 * spin[a] * spin[b])                        # all R_ZZ(-pi/2) at once

def exact(theta):
    psi = zero_state(n)
    for _ in range(rounds):
        for q in range(n): psi = apply_gate(psi, rotation(X, theta), [q])
        psi = parity * psi
    return expectation(psi, Z, [target])

def propagate(theta, tol=1e-12, max_weight=64, p=0.0):
    o, largest = PauliSum(0, 1 << target, tol=tol, max_weight=max_weight), 1
    for _ in range(rounds):                                                  # last gate first
        if p: o.depolarize(p)
        for a, b in bonds: o.rotate(0, 1 << a | 1 << b, -np.pi/2)
        for q in range(n): o.rotate(1 << q, 0, theta)
        largest = max(largest, len(o.c))
    return o.on_zeros(), largest

# %%
thetas = np.linspace(0, np.pi/2, 13); ref = np.array([exact(t) for t in thetas]); tols = [1e-2, 1e-3, 1e-4]
curves = {tol: np.array([propagate(t, tol) for t in thetas]) for tol in tols}
full = propagate(0.6); print(f"no truncation at theta=0.6: {full[0]:.10f}, state vector {exact(0.6):.10f}, words {full[1]}")
for tol, c in curves.items(): print(f"cutoff {tol:.0e}: largest error {np.abs(c[:, 0]-ref).max():.4f}, up to {int(c[:, 1].max())} words")

# %% [markdown]
# ### Noise helps the classical computer
# With depolarizing noise of strength $p$ per qubit and round, a word of weight $w$ is damped by $(1-p)^w$. We keep only words of weight at most $w_{max}$ and compare with
# the noisy result without this restriction.

# %%
weights, angles = [2, 3, 4, 5, 6, 7, 8, 9], np.linspace(0.3, 1.3, 6)
def errors(p):
    """Root-mean-square error over six angles, relative to the root-mean-square signal."""
    signal = np.array([propagate(t, 1e-5, p=p)[0] if p else exact(t) for t in angles])
    cut = np.array([[propagate(t, 1e-5, w, p)[0] for t in angles] for w in weights])
    return np.sqrt(np.mean((cut - signal) ** 2, axis=1) / np.mean(signal ** 2))
noise = dict(zip((0.0, 0.1, 0.2), Parallel(n_jobs=3)(delayed(errors)(p) for p in (0.0, 0.1, 0.2))))
for p, e in noise.items(): print(f"p={p}: relative error for w_max = 2...9:", e.round(3))

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
fine = np.linspace(0, np.pi/2, 60); ax[0].plot(fine, [exact(t) for t in fine], color="k", lw=1, label="exact")
for (tol, c), col, m in zip(curves.items(), (RED, VIOLET, BLUE), "ovs"): ax[0].plot(thetas, c[:, 0], m, color=col, ms=4, label=rf"cutoff $10^{{{int(np.log10(tol))}}}$")
ax[0].set(xlabel=r"angle $\theta$", ylabel=r"$\langle Z\rangle$"); ax[0].legend(fontsize=8)
for (p, e), col in zip(noise.items(), (RED, VIOLET, BLUE)): ax[1].semilogy(weights, e, "o-", color=col, ms=4, lw=1, label=f"$p={p}$")
ax[1].set(xlabel=r"largest weight kept", ylabel="relative error"); ax[1].legend(fontsize=8); fig.tight_layout(); save_figure(fig, "exp-pauli")
save_results("pauli", full=full[0], reference=exact(0.6), words_full=full[1], errors={str(t): np.abs(c[:, 0]-ref).max() for t, c in curves.items()}, words={str(t): int(c[:, 1].max()) for t, c in curves.items()}, noise={str(k): v for k, v in noise.items()}, weights=weights)
