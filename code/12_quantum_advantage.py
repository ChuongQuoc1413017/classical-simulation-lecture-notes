# %% [markdown]
# # 12. Quantum advantage: two experiments
# (a) Simon's problem, where the advantage in the number of questions can be proved. (b) A simulated random-circuit experiment: how a score computed from samples
# reveals the quality of a noisy device, and how good a classical imitation must be to reach the same score.

# %%
import numpy as np
from joblib import Parallel, delayed
from common import *
from simulators import *

# %% [markdown]
# ### Simon's problem
# A function satisfies $f(x)=f(x')$ exactly if $x'=x$ or $x'=x\oplus s$. Find $s$. We count how often $f$ is evaluated.
# Up to $n=5$ the whole quantum circuit is simulated. For larger $n$ we draw $y$ directly from the distribution that the theorem gives. The lines in the figure are exact expectation values.

# %%
# [snippet: simon]
def simon_samples(f, n):
    """Output distribution of Simon's circuit: H on n qubits, one evaluation of f, H again."""
    values = {v: k for k, v in enumerate(sorted(set(f)))}
    joint = np.zeros((2**n, len(values)))                  # amplitudes of |x>|f(x)>
    joint[np.arange(2**n), [values[v] for v in f]] = 2 ** (-n / 2)
    for q in range(n):                                     # H on every input qubit
        joint = np.stack([apply_gate(joint[:, k], H, [q]).real for k in range(joint.shape[1])], 1)
    return (joint**2).sum(1)

def quantum_queries(sample_y, n):
    """Collect y with y.s = 0 until n-1 of them are independent; they determine s."""
    basis, queries = {}, 0                                 # leading bit -> vector (elimination mod 2)
    while len(basis) < n - 1:
        y = sample_y(); queries += 1
        while y and y.bit_length() in basis:
            y ^= basis[y.bit_length()]
        if y: basis[y.bit_length()] = y
    s = next(s for s in range(1, 2**n) if all((b & s).bit_count() % 2 == 0 for b in basis.values()))
    return s, queries

def classical_queries(f, n, rng):
    """Ask random different questions until two answers coincide."""
    seen = {}
    for count, x in enumerate(rng.permutation(2**n), 1):
        if f[x] in seen: return int(x) ^ seen[f[x]], count
        seen[f[x]] = int(x)
# [end]

def random_instance(n, rng):
    s = int(rng.integers(1, 2**n)); values, f = rng.permutation(2**n), {}
    return s, [f.setdefault(min(x, x ^ s), int(values[x])) for x in range(2**n)]

def expected_quantum(n): return sum(1 / (1 - 2.0**-j) for j in range(1, n))
def expected_classical(n):
    """Sum over q of the probability that q different random questions contain no pair."""
    total, p = 0.0, 1.0
    for q in range(2**(n-1) + 1): total += p; p *= 1 - q / (2**n - q)
    return total

rng = np.random.default_rng(0); sizes, instances = list(range(3, 15)), 200; q_mean, c_mean, q_se, c_se, right = [], [], [], [], True
for n in sizes:
    q_counts, c_counts = [], []
    for _ in range(instances):
        s, f = random_instance(n, rng)
        if n <= 5: p = simon_samples(f, n); draw = lambda: int(rng.choice(2**n, p=p / p.sum()))        # full simulation of the circuit
        else:                                                                                           # theorem: y is uniform among y.s = 0
            def draw():
                while True:
                    y = int(rng.integers(2**n))
                    if (y & s).bit_count() % 2 == 0: return y
        a, k = quantum_queries(draw, n); b, m = classical_queries(f, n, rng); right &= a == s and b == s; q_counts.append(k); c_counts.append(m)
    q_mean.append(np.mean(q_counts)); c_mean.append(np.mean(c_counts)); q_se.append(np.std(q_counts, ddof=1) / instances**.5); c_se.append(np.std(c_counts, ddof=1) / instances**.5)
q_exact, c_exact = [expected_quantum(n) for n in sizes], [expected_classical(n) for n in sizes]
print("always the correct s:", right); [print(f"n={n:2d}  quantum {q:5.1f} +- {dq:.1f} (exact {eq:5.1f})   classical {c:6.1f} +- {dc:.1f} (exact {ec:6.1f})") for n, q, dq, eq, c, dc, ec in zip(sizes, q_mean, q_se, q_exact, c_mean, c_se, c_exact)]

# %% [markdown]
# ### Random circuit sampling
# For bit strings $x_1,\dots,x_M$ from a device and the ideal probabilities $p(x)$, the linear cross-entropy score is $F=2^n\,\overline{p(x_i)}-1$, divided here by its value for a perfect device, circuit by circuit.
# We use the exact output distributions (for the noisy device from its density matrix), as if infinitely many samples had been taken.

# %%
n, depth = 10, 14
def make_gates(seed): r = np.random.default_rng(seed); return [(random_unitary(4, r), [i, i+1]) for d in range(depth) for i in range(d % 2, n-1, 2)]
def run(gates):
    psi = zero_state(n)
    for U, q in gates:
        psi = apply_gate(psi, U, q)
    return psi
def run_noisy(gates, error):
    """Exact output distribution if, after every gate, one of the 15 Pauli errors on its two qubits happens with probability error."""
    N = 2**n; rho = np.zeros((N, N), complex); rho[0, 0] = 1
    for U, (i, _) in gates:
        left, right = 2**i, 2**(n - i - 2)
        rho = (U @ rho.reshape(left, 4, right * N)).reshape(N * left, 4, right); rho = (U.conj() @ rho).reshape(left, 4, right, left, 4, right)
        rest = np.einsum("abcdbf->acdf", rho) / 4                              # average over all 16 Pauli words: the two qubits become random
        rho = (1 - 16 * error / 15) * rho
        for k in range(4): rho[:, k, :, :, k, :] += 16 * error / 15 * rest
    return rho.reshape(N, N).diagonal().real
def scores(probabilities, ideal): return (2**n * (probabilities @ ideal) - 1) / (2**n * (ideal @ ideal) - 1)
errors, chis, circuits, N = [0, .005, .01, .02, .03, .05], [2, 4, 8, 12, 16, 24, 32], 24, len(make_gates(0))

def one_circuit(seed):
    """Score of the noisy device for each error rate, then score and fidelity of matrix product states."""
    gates = make_gates(seed); exact = run(gates); ideal = np.abs(exact)**2
    device = [scores(run_noisy(gates, e), ideal) if e else 1.0 for e in errors]
    imitation = []
    for chi in chis:
        m = MPS([[1, 0]] * n, chi=chi)
        for U, q in gates: m.gate2(U, q[0])
        v = m.vector(); imitation.append((scores(np.abs(v)**2, ideal), abs(np.vdot(v, exact))**2))
    return device, imitation, 2**n * (ideal @ ideal) - 1

# The circuit is the independent unit: one circuit can be lucky, so we repeat everything for 24 of them.
raw = Parallel(n_jobs=4)(delayed(one_circuit)(s) for s in range(circuits)); device = np.array([a for a, _, _ in raw]); mps = np.array([b for _, b, _ in raw])
mean_error = lambda a: (a.mean(0), a.std(0, ddof=1) / np.sqrt(circuits)); perfect = np.mean([c for _, _, c in raw])
print(f"{n} qubits, {N} gates, {circuits} circuits; unnormalised score of a perfect device {perfect:.3f} (theory for random states {(2**n-1)/(2**n+1):.3f})")
for e, m, d in zip(errors, *mean_error(device)): print(f"error {e}: score {m:.3f} +- {d:.3f}, (1-e)^gates = {(1-e)**N:.3f}")

# %% [markdown]
# ### A classical competitor
# A matrix product state with a small bond dimension is an imperfect simulation. We compare its score with that of the noisy device, circuit by circuit.

# %%
at = errors.index(.02); wins = (mps[:, :, 0] > device[:, [at]]).sum(0); wins_all = [(mps[:, :, 0] > device[:, [j]]).sum(0) for j in range(len(errors))]
for chi, (a, b), (da, db), w in zip(chis, *mean_error(mps), wins): print(f"chi={chi:2d}: score {a:.3f} +- {da:.3f}, fidelity {b:.3f} +- {db:.3f}; beats the device (e=0.02) for {w} of {circuits} circuits")
print("circuits won by the classical imitation, for each error rate and chi =", chis); [print(f"  e={e}: {w.tolist()}") for e, w in zip(errors, wins_all)]

# %%
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
for ex, me, se, c, k in ((c_exact, c_mean, c_se, RED, "o"), (q_exact, q_mean, q_se, BLUE, "s")): ax[0].semilogy(sizes, ex, color=c, lw=1); ax[0].errorbar(sizes, me, 2*np.array(se), fmt=k, color=c, ms=3, lw=1, capsize=2)
ax[0].set_yscale("log"); ax[0].text(9.2, 75, "classical", color=RED, fontsize=8, ha="right"); ax[0].text(14, 5, "quantum", color=BLUE, fontsize=8, ha="right"); ax[0].set(xlabel="bits $n$", ylabel="evaluations of $f$", title="Simon's problem", ylim=(1, 400))
fine = np.linspace(0, .05, 50); m, d = mean_error(device); ax[1].plot(fine, (1-fine)**N, color=GREY, lw=1); ax[1].errorbar(errors, m, 2*d, fmt="o", color=BLUE, ms=4, capsize=2); ax[1].text(.017, .55, r"$(1-e)^{\mathrm{gates}}$", color="0.4", fontsize=8); ax[1].set(xlabel="error per gate $e$", ylabel="normalized score", title="noisy device", ylim=(-.05, 1.08), xticks=[0, .02, .04])
a, da = mean_error(mps); ax[2].errorbar(chis, a[:, 0], 2*da[:, 0], fmt="o-", color=RED, ms=4, lw=1, capsize=2); ax[2].errorbar(chis, a[:, 1], 2*da[:, 1], fmt="kx", ms=5, lw=1); ax[2].plot([2, 32], [m[at]]*2, color=BLUE, lw=1, ls="--"); ax[2].text(32, m[at] - .1, "device, $e=0.02$", color=BLUE, fontsize=8, ha="right"); ax[2].text(11, .66 + .2, "score", color=RED, fontsize=8, ha="right"); ax[2].text(20, .66, r"$\times$ fidelity", fontsize=8); ax[2].set(xlabel=r"bond dimension $\chi$", title="classical imitation", ylim=(-.05, 1.08))
fig.tight_layout(w_pad=.7); save_figure(fig, "exp-advantage")
save_results("advantage", sizes=sizes, quantum=q_mean, classical=c_mean, right=bool(right), gates=N, circuits=circuits, errors=errors, device=device, chis=chis, mps=mps, wins=wins, wins_all=wins_all, perfect=perfect, instances=instances, quantum_se=q_se, classical_se=c_se, quantum_exact=q_exact, classical_exact=c_exact)
