# %% [markdown]
# # 9. One circuit, six simulators
# A chain of 12 qubits starts in $|{+}\cdots{+}\rangle$. Each round applies $R_{ZZ}(\phi)$ on all bonds, $R_X(\theta)$ and $R_Z(\gamma)$ on all qubits. We measure $X$ on every qubit.
# Depending on the angles, some of the methods do not apply. Where they do, they must agree.

# %%
import time
import numpy as np
from common import *
from simulators import *

# %%
zz = np.kron(Z, Z); plus = np.ones(2) / np.sqrt(2)

def by_statevector(n, rounds, phi, theta, gamma):
    psi = np.full(2**n, 2**(-n/2), complex)
    for _ in range(rounds):
        for i in range(n-1): psi = apply_gate(psi, rotation(zz, phi), [i, i+1])
        for q in range(n): psi = apply_gate(psi, rotation(Z, gamma) @ rotation(X, theta), [q])
    return [expectation(psi, X, [q]) for q in range(n)]

def by_stabilizer(n, rounds, phi, theta, gamma):
    quarter = [a / (np.pi/2) for a in (phi, theta, gamma)]
    if not np.allclose(quarter, np.round(quarter)): return None
    kp, kt, kg = (int(round(a)) % 4 for a in quarter); tab = Stabilizer(n); rng = np.random.default_rng(0)
    for q in range(n): tab.h(q)
    for _ in range(rounds):
        for i in range(n-1): tab.cnot(i, i+1); [tab.s(i+1) for _ in range(kp)]; tab.cnot(i, i+1)
        for q in range(n): tab.h(q); [tab.s(q) for _ in range(kt)]; tab.h(q); [tab.s(q) for _ in range(kg)]
    out = []
    for q in range(n):                                         # <X_q>: rotate X to Z, then look whether the outcome is fixed
        copy = Stabilizer(n); copy.x, copy.z, copy.r = tab.x.copy(), tab.z.copy(), tab.r.copy(); copy.h(q)
        m, random = copy.measure(q, rng); out.append(0 if random else 1 - 2*m)
    return out

def by_fermions(n, rounds, phi, theta, gamma):
    if gamma: return None
    f = FreeFermions(n)
    for _ in range(rounds):
        for i in range(n-1): f.rzz(i, phi)
        for q in range(n): f.rx(q, theta)
    return [f.x(q) for q in range(n)]

def by_mps(n, rounds, phi, theta, gamma, chi=64):
    m = MPS([plus] * n, chi=chi); U1, U2 = rotation(Z, gamma) @ rotation(X, theta), rotation(zz, phi)
    for _ in range(rounds):
        for i in range(n-1): m.gate2(U2, i)
        for q in range(n): m.gate1(U1, q)
    return [m.expectation(X, q) for q in range(n)]

def by_pauli(n, rounds, phi, theta, gamma, tol=1e-12, qubits=None):
    out = []
    for q in qubits or range(n):
        o = PauliSum(1 << q, 0, tol=tol)
        for _ in range(rounds):
            for k in range(n): o.rotate(0, 1 << k, gamma); o.rotate(1 << k, 0, theta)
            for i in range(n-1): o.rotate(0, 3 << i, phi)
        out.append(o.on_plus())
    return out

def by_network(n, rounds, phi, theta, gamma, qubits=None):
    """<X_q> as one closed network: the circuit in the causal cone, X, and the circuit backwards."""
    gate, out = rotation(Z, gamma) @ rotation(X, theta), []
    circuit = [g for _ in range(rounds) for g in [(rotation(zz, phi), [i, i+1]) for i in range(n-1)] + [(gate, [q]) for q in range(n)]]
    for q in qubits or range(n):
        kept, cone = causal_cone(circuit, [q]); ends = {k: plus for k in cone}
        t, l = network(kept + [(X, [q])] + [(U.conj().T, k) for U, k in reversed(kept)], ends, ends)
        out.append(contract(t, l, plan(l)[0]).real)
    return out

methods = {"State vector": by_statevector, "Stabilizer": by_stabilizer, "Free fermions": by_fermions, "MPS": by_mps, "Tensor contraction": by_network, "Pauli propagation": by_pauli}
cases = {"Clifford": (12, (np.pi/2, np.pi/2, 0.0)), "Free fermion": (4, (0.9, 0.7, 0.0)), "Generic": (4, (0.9, 0.7, 0.4))}
n, table = 12, {}
for case, (rounds, angles) in cases.items():
    ref = np.array(by_statevector(n, rounds, *angles)); table[case] = {}
    print(case, "| X on qubits 0, 1, 6:", ref[[0, 1, 6]].round(4))
    for name, f in methods.items():
        t0 = time.perf_counter(); v = f(n, rounds, *angles); dt = time.perf_counter() - t0
        table[case][name] = None if v is None else [float(np.abs(np.array(v) - ref).max()), dt]
        print(f"   {name:18s}", "does not apply" if v is None else f"largest deviation {table[case][name][0]:.1e}   {dt:.3f} s")

# %% [markdown]
# ### The same circuit with 60 qubits
# A state vector of 60 qubits is out of the question. But after four rounds the middle qubit has met only its nearest neighbours, and contracting the network inside the causal
# cone still gives the exact answer. It serves as the reference for the two approximate methods.

# %%
rounds, angles = cases["Generic"]; mid = 30
reference = by_network(60, rounds, *angles, qubits=[mid])[0]
mps = {chi: abs(by_mps(60, rounds, *angles, chi=chi)[mid] - reference) for chi in (2, 4, 8, 16)}
pauli = {tol: abs(by_pauli(60, rounds, *angles, tol=tol, qubits=[mid])[0] - reference) for tol in (1e-1, 1e-2, 1e-3, 1e-5)}
print(f"exact <X> = {reference:.10f}"); print("error of MPS:", mps); print("error of Pauli propagation:", pauli)
save_results("one_circuit", table=table, reference=reference, mps={str(k): v for k, v in mps.items()}, pauli={str(k): v for k, v in pauli.items()})
