# %% [markdown]
# # 2. Noise: density matrix or random jumps?
# A density matrix is exact and needs $4^n$ numbers. Quantum trajectories need only $2^n$ numbers, but the answer carries a statistical error.

# %%
import numpy as np
from common import *
from simulators import *

# %%
n, g, layers = 5, 0.08, 4
rng = np.random.default_rng(0)
angles = rng.uniform(0, np.pi, (layers, n)); kraus = damping(g)

def run(state, gate, noise):
    """The same noisy circuit for both representations."""
    for layer in angles:
        for q in range(n): state = gate(state, rotation(Y, layer[q]), [q])
        for q in range(n - 1): state = gate(state, CZ, [q, q + 1])
        for q in range(n): state = noise(state, [q])
    return state

both = lambda rho, U, q: apply_gate(apply_gate(rho, U, q), U.conj(), [a + n for a in q])
rho = run(zero_state(2 * n), both, lambda r, q: apply_channel(r, kraus, q)).reshape(2**n, 2**n)
diag = np.diag(rho).real; exact = sum(diag[i] * (1 - 2 * (i >> (n-1) & 1)) for i in range(2**n))          # <Z> on qubit 0
print(f"trace {np.trace(rho).real:.12f}, purity {np.trace(rho @ rho).real:.3f}, exact <Z_0> = {exact:.4f}")

# %%
K = 6000
values = np.array([expectation(run(zero_state(n), apply_gate, lambda s, q: quantum_jump(s, kraus, q, rng)), Z, [0]) for _ in range(K)])
counts = np.array([10, 30, 100, 300, 1000, 3000])
rms = [np.sqrt(np.mean((rng.choice(values, (400, k)).mean(1) - values.mean()) ** 2)) for k in counts]
z = (values.mean() - exact) / (values.std(ddof=1) / np.sqrt(K))
print(f"{K} trajectories: {values.mean():.4f} +- {values.std(ddof=1)/np.sqrt(K):.4f}; deviation from exact value: {z:.1f} standard errors")

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
ax[0].hist(values, 40, color=BLUE, alpha=.7); ax[0].axvline(exact, color=RED, lw=1.5, label="exact average"); ax[0].set(xlabel=r"$\langle Z_1\rangle$ of one trajectory", ylabel="count"); ax[0].legend(fontsize=8, loc="upper right")
ax[1].loglog(counts, rms, "o", color=BLUE, ms=4); ax[1].loglog(counts, values.std() / np.sqrt(counts), color=GREY, lw=1, label=r"$\sigma/\sqrt{K}$"); ax[1].set(xlabel="trajectories $K$", ylabel="typical error"); ax[1].legend()
fig.tight_layout(); save_figure(fig, "exp-noise")
save_results("noise", exact=exact, mean=values.mean(), error=values.std(ddof=1)/np.sqrt(K), z=z, sigma=values.std(ddof=1), K=K)
