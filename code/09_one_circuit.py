# %% [markdown]
# # 9. One circuit, six simulators
# A chain of 12 qubits starts in $|{+}\cdots{+}\rangle$. Each round applies $R_{ZZ}(\phi)$ on all bonds, $R_X(\theta)$ and $R_Z(\gamma)$ on all qubits. We measure $X_j$ and $Z_j$ on every qubit, and
# $Y_jZ_{j+1}$ and $Z_jZ_{j+1}$ on neighbours. We need all four kinds: $\langle X_j\rangle$ alone does not notice a wrong sign of any of the angles.
# Depending on the angles, some of the methods do not apply. Where they do, they must agree.

# %%
import copy, time
import numpy as np
from common import *
from simulators import *

# %%
zz = np.kron(Z, Z); plus = np.ones(2) / np.sqrt(2); matrix = {"X": X, "Y": Y, "Z": Z, "XX": np.kron(X, X), "YZ": np.kron(Y, Z), "ZZ": zz}
def observables(n): return [("X", q) for q in range(n)] + [("Z", q) for q in range(n)] + [("YZ", q) for q in range(n-1)] + [("ZZ", q) for q in range(n-1)]
def where(word, q): return list(range(q, q + len(word)))

def layers(n, rounds, phi, theta, gamma):
    """Angles of every round: phi for each bond, theta and gamma for each qubit. A single number is used everywhere."""
    return [(np.broadcast_to(phi, (rounds, n-1))[r], np.broadcast_to(theta, (rounds, n))[r], np.broadcast_to(gamma, (rounds, n))[r]) for r in range(rounds)]

def by_statevector(n, *circuit):
    psi = np.full(2**n, 2**(-n/2), complex)
    for phi, theta, gamma in layers(n, *circuit):
        for i in range(n-1): psi = apply_gate(psi, rotation(zz, phi[i]), [i, i+1])
        for q in range(n): psi = apply_gate(psi, rotation(Z, gamma[q]) @ rotation(X, theta[q]), [q])
    return [expectation(psi, matrix[w], where(w, q)) for w, q in observables(n)]

def by_stabilizer(n, *circuit):
    quarter = lambda a: int(round(a / (np.pi/2))) % 4
    if not all(np.allclose(a / (np.pi/2), np.round(a / (np.pi/2))) for layer in layers(n, *circuit) for a in layer): return None
    tab = Stabilizer(n); rng = np.random.default_rng(0)
    for q in range(n): tab.h(q)
    for phi, theta, gamma in layers(n, *circuit):
        for i in range(n-1):
            tab.cnot(i, i+1)
            for _ in range(quarter(phi[i])): tab.s(i+1)
            tab.cnot(i, i+1)
        for q in range(n):
            tab.h(q)
            for _ in range(quarter(theta[q])): tab.s(q)
            tab.h(q)
            for _ in range(quarter(gamma[q])): tab.s(q)
    def value(w, q):                                           # rotate every letter to Z, combine ZZ into one Z, then look whether the outcome is fixed
        c = copy.deepcopy(tab)
        for k, letter in enumerate(w):
            if letter == "Y": c.s(q+k); c.s(q+k); c.s(q+k)     # Y -> X
            if letter != "Z": c.h(q+k)                         # X -> Z
        if len(w) == 2: c.cnot(q, q+1)                         # ZZ -> 1Z
        m, random = c.measure(q + len(w) - 1, rng); return 0 if random else 1 - 2*m
    return [value(w, q) for w, q in observables(n)]

def by_fermions(n, *circuit):
    if np.any(circuit[-1]): return None
    f = FreeFermions(n)
    for phi, theta, _ in layers(n, *circuit):
        for i in range(n-1): f.rzz(i, phi[i])
        for q in range(n): f.rx(q, theta[q])
    read = {"X": f.x, "Z": lambda q: 0.0, "YZ": lambda q: -f.G[2*q, 2*q+2], "ZZ": f.zz}      # <Z_j> = 0: a single Z changes the sign of X1...Xn, which is conserved
    return [read[w](q) for w, q in observables(n)]

def by_mps(n, *circuit, chi=64):
    m = MPS([plus] * n, chi=chi)
    for phi, theta, gamma in layers(n, *circuit):
        for i in range(n-1): m.gate2(rotation(zz, phi[i]), i)
        for q in range(n): m.gate1(rotation(Z, gamma[q]) @ rotation(X, theta[q]), q)
    def value(w, q):                                           # the same trick as for the stabilizer
        c = copy.deepcopy(m)
        for k, letter in enumerate(w):
            if letter != "Z": c.gate1(H if letter == "X" else rotation(X, np.pi/2), q+k)
        if len(w) == 2: c.gate2(CNOT, q)
        return c.expectation(Z, q + len(w) - 1)
    return [value(w, q) for w, q in observables(n)]

def by_pauli(n, *circuit, tol=1e-12, only=None):
    out = []
    masks = lambda w, q: (sum((a in "XY") << (q+k) for k, a in enumerate(w)), sum((a in "YZ") << (q+k) for k, a in enumerate(w))); words = [masks(w, q) for w, q in observables(n)]
    for x, z in (words if only is None else [words[k] for k in only]):
        o = PauliSum(x, z, tol=tol)
        for phi, theta, gamma in reversed(layers(n, *circuit)):
            for k in range(n): o.rotate(0, 1 << k, gamma[k]); o.rotate(1 << k, 0, theta[k])
            for i in range(n-1): o.rotate(0, 3 << i, phi[i])
        out.append(o.on_plus())
    return out

def by_network(n, *circuit, only=None):
    """Every expectation value as one closed network: the circuit in the causal cone, the observable, and the circuit backwards."""
    gates, out = [], []
    for phi, theta, gamma in layers(n, *circuit):
        gates += [(rotation(zz, phi[i]), [i, i+1]) for i in range(n-1)] + [(rotation(Z, gamma[q]) @ rotation(X, theta[q]), [q]) for q in range(n)]
    todo = observables(n) if only is None else [observables(n)[k] for k in only]
    for w, q in todo:
        kept, cone = causal_cone(gates, where(w, q)); ends = {k: plus for k in cone}
        t, l = network(kept + [(matrix[w], where(w, q))] + [(U.conj().T, k) for U, k in reversed(kept)], ends, ends)
        out.append(contract(t, l, plan(l)[0]).real)
    return out

methods = {"State vector": by_statevector, "Stabilizer": by_stabilizer, "Free fermions": by_fermions, "MPS": by_mps, "Tensor contraction": by_network, "Pauli propagation": by_pauli}
def clifford(seed): r = np.random.default_rng(seed); return 4, r.integers(0, 4, (4, 11)) * np.pi/2, r.integers(0, 4, (4, 12)) * np.pi/2, np.zeros((4, 12))
def generic(seed, field): r = np.random.default_rng(seed); return 4, r.uniform(.4, 1.2, (4, 11)), r.uniform(.4, 1.2, (4, 12)), field * r.uniform(.2, .8, (4, 12))
# different angles for every gate: with equal angles, a mirrored chain or a wrong order of the rounds would not be noticed
cases = {"Clifford": [clifford(seed) for seed in range(8)], "Free fermion": [generic(0, 0)], "Generic": [generic(1, 1)]}

def without(circuit, layer, r, k):
    c = [circuit[0]] + [a.copy() for a in circuit[1:]]; c[layer][r, k] = 0; return c
n, table, wrong, omitted = 12, {}, {}, {}
for case, circuits in cases.items():
    refs = [np.array(by_statevector(n, *c)) for c in circuits]; table[case] = {}; print(case, "circuits:", len(circuits))
    # what would be noticed? (a) systematic mistakes, (b) one single gate left out
    mistakes = {"no gates": lambda c: [c[0]] + [0*a for a in c[1:]], "all angles reversed": lambda c: [c[0]] + [-a for a in c[1:]], "rounds in reverse order": lambda c: [c[0]] + [a[::-1] for a in c[1:]]}
    for k, name in ((1, "phi"), (2, "theta"), (3, "gamma")):
        if np.any(circuits[0][k]): mistakes[name + " reversed"] = lambda c, k=k: [-a if j == k else a for j, a in enumerate(c)]
    wrong[case] = {name: float(max(np.abs(np.array(by_statevector(n, *f(c))) - ref).max() for c, ref in zip(circuits, refs))) for name, f in mistakes.items()}
    single = [np.abs(np.array(by_statevector(n, *without(c, layer, r, k))) - ref).max() > 1e-6 for c, ref in zip(circuits, refs) for layer in (1, 2, 3) for r in range(4) for k in range(c[layer].shape[1]) if c[layer][r, k]]
    omitted[case] = [len(single), int(len(single) - sum(single))]
    print("   largest change of a value by a mistake:", {k: round(v, 2) for k, v in wrong[case].items()}); print(f"   one of {len(single)} gates left out: not noticed in {omitted[case][1]} cases")
    for name, f in methods.items():
        t0 = time.perf_counter(); values = [f(n, *c) for c in circuits]; dt = time.perf_counter() - t0
        table[case][name] = None if values[0] is None else [float(max(np.abs(np.array(v) - ref).max() for v, ref in zip(values, refs))), dt]
        print(f"   {name:18s}", "does not apply" if values[0] is None else f"largest deviation {table[case][name][0]:.1e}   {dt:.3f} s")

# %% [markdown]
# ### The same circuit with 60 qubits
# All $R_{ZZ}$ of one round commute, so in each round only the direct neighbours can influence a qubit. After four rounds the middle qubit depends on nine qubits. Their state vector gives the
# exact answer. So does the network, although our simple function for the causal cone does not know that the gates commute and keeps more qubits than necessary.
# It serves as the reference for the two approximate methods, which here work on all 60 qubits.

# %%
rounds, angles = 4, (0.9, 0.7, 0.4); mid = 30
reference = by_network(60, rounds, *angles, only=[mid])[0]; nine = by_statevector(9, rounds, *angles)[4]
mps = {chi: abs(by_mps(60, rounds, *angles, chi=chi)[mid] - reference) for chi in (2, 4, 8, 16)}
pauli = {tol: abs(by_pauli(60, rounds, *angles, tol=tol, only=[mid])[0] - reference) for tol in (1e-1, 1e-2, 1e-3, 1e-5)}
print(f"exact <X> = {reference:.10f}, from a state vector of 9 qubits {nine:.10f}"); print("error of MPS:", mps); print("error of Pauli propagation:", pauli)

# %% [markdown]
# ### More rounds (exercise): which approximation fails first?

# %%
growth = {}
for more in (4, 6, 8, 10):
    exact = by_statevector(12, more, *angles)[6]
    growth[more] = [abs(by_mps(12, more, *angles, chi=16)[6] - exact), abs(by_pauli(12, more, *angles, tol=1e-3, only=[6])[0] - exact)]
    print(f"{more:2d} rounds, error of <X> of qubit 7: MPS with chi=16 {growth[more][0]:.1e}, Pauli propagation with cutoff 1e-3 {growth[more][1]:.1e}")
save_results("one_circuit", table=table, wrong=wrong, omitted=omitted, growth={str(k): v for k, v in growth.items()}, reference=reference, nine=nine, mps={str(k): v for k, v in mps.items()}, pauli={str(k): v for k, v in pauli.items()})
