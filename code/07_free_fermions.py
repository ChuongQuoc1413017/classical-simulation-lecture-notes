# %% [markdown]
# # 7. Free fermions: watching a light cone in 201 qubits
# Start with all spins along $x$, flip the middle one, and evolve with the critical Ising chain. The state is described by a $402\times402$ real matrix.

# %%
import time
import numpy as np
from joblib import Parallel, delayed
from common import *
from simulators import *

# %%
def evolve_change(n, steps, dt, J, h, flip):
    """Change of <X_j> caused by flipping one spin of |+...+>. The matrix G evolves linearly, so we can evolve the difference of two matrices directly."""
    f = FreeFermions(n); f.G[:] = 0; f.G[2*flip, 2*flip+1], f.G[2*flip+1, 2*flip] = -2, 2; rows = []
    for _ in range(steps + 1):
        rows.append([f.x(j) for j in range(n)])
        for q in range(n): f.rx(q, -h * dt)
        for i in range(n - 1): f.rzz(i, -2 * J * dt)
        for q in range(n): f.rx(q, -h * dt)
    return np.array(rows)

def exact_change(n, steps, dt, J, h, flip):
    """The same without time-step error: G(t) = R(t) G R(t)^T with R = exp(At), from the eigenvectors of the Hermitian matrix iA."""
    A = np.zeros((2*n, 2*n)); k = np.arange(2*n - 1); rate = np.where(k % 2 == 0, -2.0 * h, -2.0 * J); A[k, k+1], A[k+1, k] = rate, -rate
    e, v = np.linalg.eigh(1j * A); R = (v @ np.diag(np.exp(-1j * e * dt)) @ v.conj().T).real
    G = np.zeros((2*n, 2*n)); G[2*flip, 2*flip+1], G[2*flip+1, 2*flip] = -2, 2; rows = []; q = np.arange(n)
    for _ in range(steps + 1): rows.append(G[2*q, 2*q+1].copy()); G = R @ G @ R.T
    return np.array(rows)

def front_speed(signal, dt, threshold, start=0.25):
    """Slope of a straight line through the position of the front, fitted from start * total time to the end."""
    steps, n = signal.shape[0] - 1, signal.shape[1]; first = int(start * steps); r = np.abs(np.arange(n) - n//2); times = dt * np.arange(steps + 1)
    front = [r[np.abs(row) > threshold * np.abs(row).max()].max() for row in signal]; return np.polyfit(times[first:], front[first:], 1)[0]

n, dt, steps = 201, 0.1, 400; t0 = time.perf_counter()
signal, larger = Parallel(n_jobs=2)(delayed(evolve_change)(m, s, dt, 1, 1, m//2) for m, s in ((n, steps), (2*n - 1, 2*steps))); seconds = time.perf_counter() - t0
r = np.abs(np.arange(n) - n//2); times = dt * np.arange(steps + 1); thresholds = (0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0001)
speeds, speeds_larger = ({th: front_speed(a, dt, th) for th in thresholds} for a in (signal, larger))
print(f"{seconds:.1f} s. Speed of the front for several thresholds, {n} qubits: { {k: round(float(v), 2) for k, v in speeds.items()} } (theory: 2)"); print(f"a chain and a time twice as long: { {k: round(float(v), 2) for k, v in speeds_larger.items()} }")
continuous = {th: front_speed(exact_change(n, steps, dt, 1, 1, n//2), dt, th) for th in (0.01, 0.0001)}; windows = {s: front_speed(signal, dt, 0.0001, s) for s in (0.125, 0.25, 0.5)}
print("without time-step error:", {k: round(float(v), 3) for k, v in continuous.items()}, " threshold 0.01%, fit from", {s*steps*dt: round(float(v), 3) for s, v in windows.items()})
outside = max(np.abs(signal[k][r > 2*times[k] + 10]).max() for k in range(1, steps + 1) if (r > 2*times[k] + 10).any()); print(f"largest signal more than 10 sites outside the cone: {outside:.1e}")

fig, ax = plt.subplots(figsize=(3.9, 2.8))
im = ax.imshow(np.abs(signal) + 1e-6, aspect="auto", origin="lower", extent=[-100, 100, 0, steps*dt], norm=matplotlib.colors.LogNorm(1e-3, 1), cmap="Purples")
for s in (1, -1): ax.plot([0, s*2*steps*dt], [0, steps*dt], "--", color=RED, lw=1)
ax.set(xlabel="distance from the flipped spin", ylabel="time", xlim=(-100, 100)); fig.colorbar(im, label=r"$|$change of $\langle X_j\rangle|$"); save_figure(fig, "exp-lightcone")
save_results("fermions", n=n, seconds=seconds, speeds={str(k): v for k, v in speeds.items()}, speeds_larger={str(k): v for k, v in speeds_larger.items()}, continuous={str(k): v for k, v in continuous.items()}, windows={str(k): v for k, v in windows.items()}, outside=outside)
