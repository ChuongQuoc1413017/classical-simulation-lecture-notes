# %% [markdown]
# # 5. Matrix product states: entanglement is the cost
# (a) How fast does entanglement grow? (b) What does truncation do to the state? (c) Is a large simulation right? We check a 60-qubit run against the exact
# free-fermion solution, which no state vector could provide.

# %%
import numpy as np
from common import *
from simulators import *

# %%
def brickwork(n, depth, strength, rng, chi, record=None):
    """Random two-qubit gates in a brick pattern. strength=1: Haar random, small: close to the identity."""
    m = MPS([[1, 0]] * n, chi=chi); S_mid = [0.0]
    for d in range(depth):
        for i in range(d % 2, n - 1, 2):
            if strength == 1: U = random_unitary(4, rng)
            else:
                A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)); e, v = np.linalg.eigh(A + A.conj().T); U = v @ np.diag(np.exp(-1j * strength * e)) @ v.conj().T
            m.gate2(U, i)
            if record is not None: record.append((U, i))
        S_mid.append(entropy(m.schmidt(n // 2 - 1)))
    return m, S_mid

rng = np.random.default_rng(0); n, depth = 14, 16
growth = {s: np.mean([brickwork(n, depth, s, rng, 2**(n//2))[1] for _ in range(4)], axis=0) for s in (1, 0.15, 0.05)}
for s, v in growth.items(): print(f"strength {s}: entropy at depth 4, 8, 16 = {v[4]:.2f}, {v[8]:.2f}, {v[16]:.2f} bits; bond dimension needed at least {2**v[16]:.0f}")

# %% [markdown]
# ### Truncation: predicted and true fidelity

# %%
chis, true_f, predicted = [4, 8, 16, 32, 64, 128], [], []
gates = []; brickwork(n, 12, 1, np.random.default_rng(1), 2**(n//2), gates); psi = zero_state(n)
for U, i in gates: psi = apply_gate(psi, U, [i, i+1])
for chi in chis:
    m, p = MPS([[1, 0]] * n, chi=chi), 1.0
    for U, i in gates:
        before = m.discarded; m.gate2(U, i); p *= 1 - (m.discarded - before)
    true_f.append(abs(np.vdot(m.vector(), psi)) ** 2); predicted.append(p)
print("chi, true fidelity, product of kept weights:"); [print(f"  {c:4d}  {a:.4f}  {b:.4f}") for c, a, b in zip(chis, true_f, predicted)]

# %% [markdown]
# ### Sixty qubits, checked against free fermions
# Quench of the transverse-field Ising chain from $|{+}\cdots{+}\rangle$, second-order product formula. Both methods use the same gates.

# %%
def quench(n, steps, dt, J, h, chis):
    zz, plus = np.kron(Z, Z), np.ones(2) / np.sqrt(2)
    f = FreeFermions(n); states = {c: MPS([plus] * n, chi=c) for c in chis}; mid = n // 2; error = {c: [0.0] for c in chis}; S_mid = [0.0]
    ux, uz = rotation(X, -h * dt), rotation(zz, -2 * J * dt)
    for _ in range(steps):
        for m in states.values():
            for q in range(n): m.gate1(ux, q)
            for i in range(n - 1): m.gate2(uz, i)
            for q in range(n): m.gate1(ux, q)
        for q in range(n): f.rx(q, -h * dt)
        for i in range(n - 1): f.rzz(i, -2 * J * dt)
        for q in range(n): f.rx(q, -h * dt)
        for c, m in states.items(): error[c].append(abs(m.expectation(X, mid) - f.x(mid)))
        S_mid.append(entropy(states[max(chis)].schmidt(mid - 1)))
    return error, S_mid
dt = 0.1; error, S_mid = quench(60, 60, dt, 1.0, 0.5, [4, 8, 16, 32]); time_axis = dt * np.arange(61)
for c, e in error.items(): print(f"chi={c:2d}: error of <X> at t=2, 4, 6: {e[20]:.1e}, {e[40]:.1e}, {e[60]:.1e}")

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for (s, v), c, lab in zip(growth.items(), (RED, VIOLET, BLUE), ("random", "weak", "very weak")):
    ax[0].plot(v, color=c); ax[0].text(depth + .5, v[-1], lab, color=c, fontsize=8, va="center")          # label at the end of the line
ax[0].plot([0, depth], [n/2, n/2], color=GREY, lw=.8, ls=":"); ax[0].text(0, n/2 + .15, "maximum", color=GREY, fontsize=8, va="bottom"); ax[0].set(xlabel="depth", ylabel="entropy (bits)", title="14 qubits", xlim=(-.5, 24), ylim=(-.3, 8), xticks=[0, 8, 16])
ax[1].semilogx(chis, true_f, "o", color=BLUE, ms=5, label="true"); ax[1].semilogx(chis, predicted, "x", color=RED, ms=5, label="predicted"); ax[1].set(xlabel=r"bond dimension $\chi$", ylabel="fidelity", title="depth 12"); ax[1].legend(fontsize=8)
for (c, e), col in zip(error.items(), (RED, "#c77f2a", VIOLET, BLUE)): ax[2].semilogy(time_axis[1:], np.maximum(e[1:], 1e-13), color=col, lw=1.1, label=rf"$\chi={c}$")
ax[2].set(xlabel="time", ylabel=r"error of $\langle X\rangle$", title="60 qubits"); ax[2].legend(fontsize=7, loc="lower right"); fig.tight_layout(w_pad=.6); save_figure(fig, "exp-mps")
save_results("mps", growth={str(k): v for k, v in growth.items()}, chis=chis, true=true_f, predicted=predicted, error={str(k): v for k, v in error.items()}, S_mid=S_mid)
