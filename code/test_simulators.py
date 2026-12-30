"""The simulators must agree with dense matrices and with each other.   Run:  pytest -q"""
import json
from functools import reduce
from pathlib import Path
import numpy as np
import pytest
from simulators import *

kron = lambda *m: reduce(np.kron, m)
def dense(gate, qubits, n):
    """Full 2^n x 2^n matrix of a gate, element by element (independent of apply_gate)."""
    k, U = len(qubits), np.zeros((2**n, 2**n), complex)
    for col in range(2**n):
        bits = [col >> (n-1-q) & 1 for q in range(n)]; c = int("".join(str(bits[q]) for q in qubits), 2)
        for r in range(2**k):
            new = bits.copy()
            for j, q in enumerate(qubits): new[q] = r >> (k-1-j) & 1
            U[int("".join(map(str, new)), 2), col] += gate[r, c]
    return U
def word(x, z, n):
    """Matrix of i^{|x&z|} X^x Z^z, bit i = qubit i."""
    return kron(*[{(0, 0): I2, (1, 0): X, (0, 1): Z, (1, 1): Y}[(x >> i & 1, z >> i & 1)] for i in range(n)])

@pytest.mark.parametrize("seed", range(4))
def test_statevector_and_paths_against_matrices(seed):
    rng = np.random.default_rng(seed); n = 4; psi, ref, circuit = zero_state(n), zero_state(n), []
    for _ in range(5):
        k = rng.integers(1, 3); q = [int(a) for a in rng.permutation(n)[:k]]; U = random_unitary(2**k, rng)
        psi, ref = apply_gate(psi, U, q), dense(U, q, n) @ ref; circuit.append((U, q, n))
    assert np.allclose(psi, ref)
    assert all(np.isclose(amplitude(circuit, y)[0], psi[y]) for y in range(2**n))
    assert np.isclose(expectation(psi, Z, [2]), (ref.conj() @ dense(Z, [2], n) @ ref).real)

def test_channel_and_jumps():
    rng = np.random.default_rng(0); n = 2; psi = random_unitary(4, rng)[:, 0]; kraus = damping(0.3)
    rho = np.outer(psi, psi.conj()); out = apply_channel(rho.reshape(-1), kraus, [1]).reshape(4, 4)
    assert np.allclose(out, sum(dense(K, [1], n) @ rho @ dense(K, [1], n).conj().T for K in kraus)) and np.isclose(np.trace(out), 1)
    mean = np.mean([np.outer(v, v.conj()) for v in (quantum_jump(psi, kraus, [1], rng) for _ in range(20000))], axis=0)
    assert np.abs(mean - out).max() < 0.02

@pytest.mark.parametrize("seed", range(6))
def test_stabilizer_against_statevector(seed):
    rng = np.random.default_rng(seed); n = 5; tab, psi = Stabilizer(n), zero_state(n)
    for _ in range(60):
        a, b = (int(v) for v in rng.permutation(n)[:2]); g = rng.integers(3)
        if g == 0: tab.h(a); psi = apply_gate(psi, H, [a])
        if g == 1: tab.s(a); psi = apply_gate(psi, S, [a])
        if g == 2: tab.cnot(a, b); psi = apply_gate(psi, CNOT, [a, b])
    for i in range(n):                                        # every stabilizer generator leaves psi unchanged
        P = reduce(np.kron, [{(0, 0): I2, (1, 0): X, (0, 1): Z, (1, 1): Y}[(int(tab.x[n+i, q]), int(tab.z[n+i, q]))] for q in range(n)])
        assert np.allclose((-1) ** int(tab.r[n+i]) * P @ psi, psi)
    for a in range(n):                                        # measurements: same probabilities, same collapse
        p1 = (1 - expectation(psi, Z, [a])) / 2; m, random = tab.measure(a, rng)
        assert np.isclose(p1, .5) if random else np.isclose(p1, m)
        psi = apply_gate(psi, np.diag([1 - m, m]).astype(complex), [a]); psi /= np.linalg.norm(psi)

def test_mps_exact_and_truncated():
    rng = np.random.default_rng(1); n = 8; m, psi = MPS([[1, 0]] * n, chi=16), zero_state(n)
    for _ in range(40):
        i = int(rng.integers(n-1)); U = random_unitary(4, rng); m.gate2(U, i); psi = apply_gate(psi, U, [i, i+1])
    assert np.isclose(abs(np.vdot(m.vector(), psi)), 1) and m.discarded < 1e-15
    assert np.isclose(m.expectation(X, 3), expectation(psi, X, [3]))
    s = np.linalg.svd(psi.reshape(2**4, -1), compute_uv=False); assert np.allclose(m.schmidt(3), s[:len(m.schmidt(3))])

def test_free_fermions_against_statevector():
    rng = np.random.default_rng(2); n = 6; f, psi = FreeFermions(n), np.full(2**n, 2**(-n/2), complex)
    for _ in range(60):
        t = rng.uniform(-3, 3); j = int(rng.integers(n))
        if rng.random() < .5 or j == n-1: f.rx(j, t); psi = apply_gate(psi, rotation(X, t), [j])
        else: f.rzz(j, t); psi = apply_gate(psi, rotation(np.kron(Z, Z), t), [j, j+1])
    assert np.allclose([f.x(j) for j in range(n)], [expectation(psi, X, [j]) for j in range(n)])
    assert np.allclose([f.zz(j) for j in range(n-1)], [expectation(psi, np.kron(Z, Z), [j, j+1]) for j in range(n-1)])

def test_pauli_propagation_against_matrices():
    rng = np.random.default_rng(3); n = 4; o = PauliSum(0b0011, 0b0110); O = word(0b0011, 0b0110, n); p = 0.1
    for _ in range(25):
        x, z = (int(v) for v in rng.integers(0, 2**n, 2))
        if x == z == 0: continue
        t = rng.uniform(-3, 3); U = rotation(word(x, z, n), t); o.rotate(x, z, t); O = U.conj().T @ O @ U
    assert np.allclose(sum(c * word(int(x), int(z), n) for x, z, c in zip(o.x, o.z, o.c)), O)
    assert np.isclose(o.on_zeros(), O[0, 0].real) and np.isclose(o.on_plus(), O.sum().real / 2**n)

def test_tensor_network_contraction_and_slicing():
    rng = np.random.default_rng(4); n = 5; circuit, psi = [], zero_state(n)
    for _ in range(14):
        q = [int(a) for a in rng.permutation(n)[:2]]; U = random_unitary(4, rng); circuit.append((U, q)); psi = apply_gate(psi, U, q)
    bit = lambda b: np.eye(2)[b]
    for y in (0, 13, 31):
        t, l = network(circuit, {q: bit(0) for q in range(n)}, {q: bit(y >> (n-1-q) & 1) for q in range(n)}); path, *_ = best_plan(l)
        assert np.isclose(contract(t, l, path), psi[y])
        assert np.isclose(sum(contract(t, l, path, {7: a, 11: b}) for a in (0, 1) for b in (0, 1)), psi[y])

def test_causal_cone_gives_the_same_expectation():
    rng = np.random.default_rng(5); n = 8; circuit = [(random_unitary(4, rng), [i, i+1]) for d in range(3) for i in range(d % 2, n-1, 2)]; full, small = zero_state(n), zero_state(n)
    kept, cone = causal_cone(circuit, [3]); assert len(cone) < n
    for U, q in circuit: full = apply_gate(full, U, q)
    for U, q in kept: small = apply_gate(small, U, q)
    assert np.isclose(expectation(full, Z, [3]), expectation(small, Z, [3]))

def test_free_fermion_rotation_direction():
    """X and ZZ do not change if all angles are reversed; Y_j Z_{j+1} = -i g_2j g_2j+2 changes sign."""
    rng = np.random.default_rng(6); n = 5; f, psi = FreeFermions(n), np.full(2**n, 2**(-n/2), complex)
    for _ in range(3):
        for j in range(n-1): t = rng.uniform(-2, 2); f.rzz(j, t); psi = apply_gate(psi, rotation(np.kron(Z, Z), t), [j, j+1])
        for j in range(n): t = rng.uniform(-2, 2); f.rx(j, t); psi = apply_gate(psi, rotation(X, t), [j])
    exact = [expectation(psi, np.kron(Y, Z), [j, j+1]) for j in range(n-1)]
    assert max(map(abs, exact)) > .1 and np.allclose([-f.G[2*j, 2*j+2] for j in range(n-1)], exact)


# ---------- tests added after planting bugs on purpose (see plant_bugs.py) ----------
def random_channel(rng):
    v = random_unitary(6, rng)[:, :2].reshape(3, 2, 2); return list(v)          # three complex Kraus operators

def test_sampling_frequencies():
    rng = np.random.default_rng(7); psi = random_unitary(8, rng)[:, 0]; f = np.bincount(sample(psi, 40000, rng), minlength=8) / 40000
    assert np.abs(f - abs(psi)**2).max() < 5 * np.sqrt(.25 / 40000)

def test_channel_with_complex_operators():
    rng = np.random.default_rng(8); K = random_channel(rng); psi = random_unitary(4, rng)[:, 0]; rho = np.outer(psi, psi.conj()); assert np.allclose(sum(k.conj().T @ k for k in K), I2)
    out = apply_channel(rho.reshape(-1), K, [0]).reshape(4, 4); assert np.allclose(out, sum(dense(k, [0], 2) @ rho @ dense(k, [0], 2).conj().T for k in K))

@pytest.mark.parametrize("seed", range(25))
def test_stabilizer_with_measurements_inside_the_circuit(seed):
    rng = np.random.default_rng(100 + seed); n = 4; tab, psi = Stabilizer(n), zero_state(n)
    for _ in range(50):
        a, b = (int(v) for v in rng.permutation(n)[:2]); g = rng.integers(4)
        if g == 0: tab.h(a); psi = apply_gate(psi, H, [a])
        if g == 1: tab.s(a); psi = apply_gate(psi, S, [a])
        if g == 2: tab.cnot(a, b); psi = apply_gate(psi, CNOT, [a, b])
        if g == 3:
            p1 = (1 - expectation(psi, Z, [a])) / 2; m, random = tab.measure(a, rng); assert np.isclose(p1, .5 if random else m)
            psi = apply_gate(psi, np.diag([1 - m, m]).astype(complex), [a]); psi /= np.linalg.norm(psi)

def test_random_outcomes_are_fair():
    rng = np.random.default_rng(9); ones = 0
    for _ in range(4000): t = Stabilizer(1); t.h(0); ones += t.measure(0, rng)[0]
    assert abs(ones / 4000 - .5) < 5 * .5 / np.sqrt(4000)

def test_mps_truncation_is_optimal_and_reported():
    m = MPS([[1, 0]] * 2, chi=1); m.gate1(np.array([[.6, -.8], [.8, .6]]), 0); m.gate2(CNOT, 0); v = m.vector()
    assert np.isclose(m.discarded, .36) and np.isclose(np.linalg.norm(v), 1) and np.isclose(abs(v[3]), 1)          # keeps 0.8|11>
    b = MPS([[1, 0]] * 2); b.gate1(H, 0); s = b.gate2(CNOT, 0); assert np.isclose(entropy(s), 1) and entropy(np.array([1.0])) == 0

def test_moving_the_center_does_not_change_the_state():
    rng = np.random.default_rng(10); n = 6; m = MPS([[1, 0]] * n)
    for _ in range(3):
        for i in range(n - 1): m.gate2(random_unitary(4, rng), i)
    v = m.vector()
    for target in (0, n - 1, 2, n - 1, 0): m.move_center(target); assert np.allclose(m.vector(), v)
    for A in m.A[1:]: assert np.allclose(np.tensordot(A, A.conj(), axes=([1, 2], [1, 2])), np.eye(A.shape[0]))      # isometries to the right of the center

def test_network_with_complex_ends_and_plan_bookkeeping():
    rng = np.random.default_rng(11); n = 4; c = [(random_unitary(4, rng), [int(a) for a in rng.permutation(n)[:2]]) for _ in range(9)]
    a, b = ({q: random_unitary(2, rng)[:, 0] for q in range(n)} for _ in range(2)); psi = reduce(np.kron, [a[q] for q in range(n)])
    for U, q in c: psi = apply_gate(psi, U, q)
    t, l = network(c, a, b); path, width, work = best_plan(l); assert np.isclose(contract(t, l, path), np.vdot(reduce(np.kron, [b[q] for q in range(n)]), psi))
    pool = {i: (x, k) for i, (x, k) in enumerate(zip(t, l))}; largest = total = 0
    for new, (i, j) in enumerate(path, len(pool)):
        (x, lx), (y, ly) = pool.pop(i), pool.pop(j); s = [k for k in lx if k in ly]; z = np.tensordot(x, y, ([lx.index(k) for k in s], [ly.index(k) for k in s]))
        total += x.size * y.size / 2 ** len(s); largest = max(largest, z.size); pool[new] = z, tuple(k for k in lx + ly if k not in s)
    assert 2 ** width == largest and np.isclose(work, np.log2(total))

def test_pauli_noise_and_truncation():
    p = .2
    for x, z, w in ((0, 0b11, 2), (0b01, 0b10, 2), (0b1, 0b1, 1), (0, 0b1, 1)): o = PauliSum(x, z); o.depolarize(p); assert np.isclose(o.c[0], (1 - p) ** w)
    o = PauliSum(0, 0b111, max_weight=2); o.rotate(0b1, 0, .3); assert len(o.c) == 0; o.rotate(0b1, 0, .3); assert o.on_zeros() == 0      # empty sums are allowed
    o = PauliSum(0, 1, tol=.01); o.rotate(1, 0, .02); assert len(o.c) == 2; o = PauliSum(0, 1, tol=.03); o.rotate(1, 0, .02); assert len(o.c) == 1

def test_invalid_input_is_refused():
    f = FreeFermions(3)
    for call in (lambda: f.rzz(-1, .1), lambda: f.rzz(2, .1), lambda: f.rx(3, .1)):
        with pytest.raises(AssertionError): call()

def test_fixed_outcomes_with_nontrivial_phases():
    """Only about 2% of fixed outcomes need the powers of i in phase_power, so many small circuits are tried."""
    rng = np.random.default_rng(0); n, used = 3, 0
    for _ in range(700):
        t, psi = Stabilizer(n), zero_state(n)
        for _ in range(25):
            a, b = (int(v) for v in rng.permutation(n)[:2]); g = rng.integers(3)
            if g == 0: t.h(a); psi = apply_gate(psi, H, [a])
            if g == 1: t.s(a); psi = apply_gate(psi, S, [a])
            if g == 2: t.cnot(a, b); psi = apply_gate(psi, CNOT, [a, b])
        for a in range(n):
            if not t.x[n:, a].any(): m, random = t.measure(a, rng); used += 1; assert not random and np.isclose(expectation(psi, Z, [a]), 1 - 2*m)
    assert used > 200

def test_moving_the_center_of_arbitrary_tensors():
    rng = np.random.default_rng(12); n, d = 5, [1, 3, 4, 3, 2, 1]; m = MPS([[1, 0]] * n)
    m.A = [rng.normal(size=(d[i], 2, d[i+1])) + 1j * rng.normal(size=(d[i], 2, d[i+1])) for i in range(n)]; m.center = n - 1; v = m.vector()
    for target in (0, n - 1, 1): m.move_center(target); assert np.allclose(m.vector(), v)

def test_printed_lanczos_code_stops_when_nothing_new_appears():
    """Three independent spins: four Krylov vectors are exact, and asking for more must not divide by zero."""
    source = (Path(__file__).parent.parent / "listings" / "trotter.py").read_text(); source = source[source.index("def lanczos"):]
    H3 = sum(np.kron(np.kron(np.eye(2**j), X), np.eye(2**(2-j))) for j in range(3)); e, v = np.linalg.eigh(H3)
    space = dict(np=np, t=0.7, apply_h=lambda psi: H3 @ psi); exec(source, space)
    plus = np.full(8, 8**-.5, complex); product = zero_state(3)
    for psi, least in ((product, 4), (plus, 1), (3 * product, 4)):
        exact = v @ (np.exp(-0.7j * e) * (v.conj().T @ psi))
        for m in range(least, 9): assert np.allclose(space["lanczos"](psi, m), exact)

def test_cnot_signs_of_the_recipe():
    """CNOT maps XZ to -YY and YY to -XZ, in matrices and in the tableau."""
    XZ, YY = np.kron(X, Z), np.kron(Y, Y); assert np.allclose(CNOT @ XZ @ CNOT, -YY) and np.allclose(CNOT @ YY @ CNOT, -XZ)
    for word, image in (((1, 0, 0, 1), (1, 1, 1, 1)), ((1, 1, 1, 1), (1, 0, 0, 1))):                   # (x1, x2, z1, z2)
        tab = Stabilizer(2); tab.x[2], tab.z[2], tab.r[2] = np.array(word[:2], bool), np.array(word[2:], bool), False; tab.cnot(0, 1)
        assert tuple(tab.x[2].astype(int)) + tuple(tab.z[2].astype(int)) == image and tab.r[2]

def test_reversible_circuit_after_rotations_is_easy_to_sample():
    """The example of the introduction: CNOT, Toffoli, T and CCZ after rotations only permute the bit strings of a product state."""
    rng = np.random.default_rng(5); n = 5; toffoli = np.eye(8)[[0, 1, 2, 3, 4, 5, 7, 6]].astype(complex); ccz = np.diag([1.]*7 + [-1]).astype(complex); t = np.diag([1, np.exp(1j*np.pi/4)])
    psi = zero_state(n)
    for q in range(n): psi = apply_gate(psi, random_unitary(2, rng), [q])
    p = np.abs(psi)**2; image = np.arange(2**n)
    for _ in range(40):
        a, b, c = map(int, rng.permutation(n)[:3]); kind = rng.integers(4); U, where = [(CNOT, [a, b]), (toffoli, [a, b, c]), (t, [a]), (ccz, [a, b, c])][kind]; psi = apply_gate(psi, U, where)
        bit = lambda q: (image >> (n - 1 - q)) & 1
        if kind == 0: image = image ^ (bit(a) << (n - 1 - b))
        if kind == 1: image = image ^ ((bit(a) & bit(b)) << (n - 1 - c))
    q = np.zeros(2**n); q[image] = p; assert np.allclose(np.abs(psi)**2, q)

def test_mps_samples_follow_the_exact_distribution():
    rng = np.random.default_rng(11); n = 5; m = MPS([[1, 0]] * n, chi=8); psi = zero_state(n)
    for d in range(4):
        for i in range(d % 2, n - 1, 2): U = random_unitary(4, rng); m.gate2(U, i); psi = apply_gate(psi, U, [i, i+1])
    shots = 20000; counts = np.bincount([int("".join(map(str, sample_mps(m, rng))), 2) for _ in range(shots)], minlength=2**n); expected = shots * np.abs(psi)**2
    assert ((counts - expected)**2 / expected).sum() < 70                                    # chi-squared with 31 degrees of freedom
