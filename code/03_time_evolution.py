# %% [markdown]
# # 3. Time evolution under a Hamiltonian
# We evolve an Ising chain with a transverse and a longitudinal field, $H=-J\sum Z_jZ_{j+1}-h\sum X_j-g\sum Z_j$, and compare two product
# formulas and the Lanczos method with the exact answer.

# %%
import numpy as np
from common import *
from simulators import *

# %%
n, J, h, g, t = 8, 1.0, 1.05, 0.5, 2.0
bits = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)[::-1]) & 1)                      # Z eigenvalues, qubit 0 first
diagonal = -J * (bits[:, :-1] * bits[:, 1:]).sum(1) - g * bits.sum(1)

def apply_h(psi):
    """H psi without ever storing H."""
    out = diagonal * psi
    for q in range(n): out = out - h * apply_gate(psi, X, [q])
    return out

dense = np.array([apply_h(e) for e in np.eye(2**n, dtype=complex)]).T
E, V = np.linalg.eigh(dense); start = zero_state(n)
exact = V @ (np.exp(-1j * E * t) * (V.conj().T @ start))

# %%
# [snippet: trotter]
def trotter(psi, steps, order):
    """First- or second-order product formula. Diagonal and transverse parts alternate."""
    dt = t / steps
    kick = lambda psi, a: np.exp(-1j * a * diagonal) * psi            # Z terms commute
    def flip(psi, a):                                                 # X terms commute
        for q in range(n):
            psi = apply_gate(psi, rotation(X, -2 * h * a), [q])
        return psi
    for _ in range(steps):
        if order == 1:
            psi = kick(flip(psi, dt), dt)                             # X terms first, as in the text
        else:
            psi = kick(flip(kick(psi, dt / 2), dt), dt / 2)
    return psi

def lanczos(psi, m):
    """exp(-iHt) psi from the Krylov space spanned by psi, H psi, ..., H^(m-1) psi."""
    Q, a, b = [psi / np.linalg.norm(psi)], [], []
    for j in range(m):
        w = apply_h(Q[j])
        a.append(np.vdot(Q[j], w).real)
        for q in Q:                                                   # stay orthogonal
            w = w - np.vdot(q, w) * q
        b.append(np.linalg.norm(w))
        if j == m - 1 or b[j] < 1e-10:                                # done, or nothing new: exact
            break
        Q.append(w / b[j])
    e, v = np.linalg.eigh(np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1))
    return np.linalg.norm(psi) * (np.array(Q).T @ (v @ (np.exp(-1j * e * t) * v[0])))
# [end]

# %%
steps = np.array([4, 8, 16, 32, 64, 128, 256])
err = {o: [np.linalg.norm(trotter(start, s, o) - exact) for s in steps] for o in (1, 2)}
slope = {o: np.polyfit(np.log(steps[-4:]), np.log(err[o][-4:]), 1)[0] for o in err}
ms = np.arange(4, 41, 3); kry = [np.linalg.norm(lanczos(start, m) - exact) for m in ms]
print("measured slopes:", slope); print("steps 64:", err[1][4], err[2][4]); print("Lanczos:", dict(zip(ms.tolist(), np.array(kry).round(12))))
A = np.diag(diagonal); B = dense - A; bound = t**2 / (2 * 64) * np.linalg.norm(A @ B - B @ A, 2); print(f"upper bound of the theorem for 64 steps: {bound:.2f}")
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
for o, c, m in ((1, RED, "o"), (2, BLUE, "s")): ax[0].loglog(steps, err[o], m + "-", color=c, ms=4, lw=1, label=f"order {o}")
ax[0].set(xlabel="time steps $r$", ylabel="error of the state", title="product formulas"); ax[0].legend()
ax[1].semilogy(ms, kry, "^-", color=VIOLET, ms=4, lw=1); ax[1].set(xlabel=r"multiplications by $H$", title="Lanczos"); fig.tight_layout(); save_figure(fig, "exp-evolution")
save_results("evolution", bound64=bound, slope1=slope[1], slope2=slope[2], err1=dict(zip(steps.tolist(), err[1])), err2=dict(zip(steps.tolist(), err[2])), lanczos=dict(zip(ms.tolist(), kry)))
