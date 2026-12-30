# %% [markdown]
# # 7. Free fermions: watching a light cone in 201 qubits
# Start with all spins along $x$, flip the middle one, and evolve with the critical Ising chain. The state is described by a $402\times402$ real matrix.

# %%
import time
import numpy as np
from common import *
from simulators import *

# %%
def evolve(n, steps, dt, J, h, flip=None):
    f = FreeFermions(n); rows = []
    if flip is not None: f.G[[2*flip, 2*flip+1]] *= -1; f.G[2*flip+1, 2*flip], f.G[2*flip, 2*flip+1] = 1, -1
    for _ in range(steps + 1):
        rows.append([f.x(j) for j in range(n)])
        for q in range(n): f.rx(q, -h * dt)
        for i in range(n - 1): f.rzz(i, -2 * J * dt)
        for q in range(n): f.rx(q, -h * dt)
    return np.array(rows)

n, dt, steps = 201, 0.1, 400
t0 = time.perf_counter(); signal = evolve(n, steps, dt, 1, 1, flip=n//2) - evolve(n, steps, dt, 1, 1); seconds = time.perf_counter() - t0
r = np.abs(np.arange(n) - n//2); times = dt * np.arange(steps + 1)
# where is the front? The answer depends on the threshold, so we try several
def front_speed(threshold): front = [r[np.abs(row) > threshold * np.abs(row).max()].max() for row in signal]; return np.polyfit(times[steps//4:], front[steps//4:], 1)[0]
speeds = {th: front_speed(th) for th in (0.3, 0.1, 0.03, 0.01)}
print(f"{n} qubits, {steps} steps, twice: {seconds:.1f} s. Speed of the front for several thresholds: { {k: round(v, 2) for k, v in speeds.items()} } (theory: 2)")
outside = max(np.abs(signal[k][r > 2*times[k] + 10]).max() for k in range(1, steps + 1) if (r > 2*times[k] + 10).any()); print(f"largest signal more than 10 sites outside the cone: {outside:.1e}")

fig, ax = plt.subplots(figsize=(3.9, 2.8))
im = ax.imshow(np.abs(signal) + 1e-6, aspect="auto", origin="lower", extent=[-100, 100, 0, steps*dt], norm=matplotlib.colors.LogNorm(1e-3, 1), cmap="Purples")
for s in (1, -1): ax.plot([0, s*2*steps*dt], [0, steps*dt], "--", color=RED, lw=1)
ax.set(xlabel="distance from the flipped spin", ylabel="time", xlim=(-100, 100)); fig.colorbar(im, label=r"change of $|\langle X_j\rangle|$"); save_figure(fig, "exp-lightcone")
save_results("fermions", n=n, seconds=seconds, speeds={str(k): v for k, v in speeds.items()}, outside=outside)
