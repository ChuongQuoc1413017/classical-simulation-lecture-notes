"""Numerical search for counterexamples to the statements proved in the notes.
Passing does not prove a theorem, but a failure would disprove it.   Run:  pytest -q"""
import itertools
from functools import reduce
import numpy as np
from simulators import *

rng = np.random.default_rng(0)
hermitian = lambda d: (lambda a: (a + a.conj().T) / 2)(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
def expi(M, t): e, v = np.linalg.eigh(M); return v @ np.diag(np.exp(-1j * e * t)) @ v.conj().T
norm = lambda M: np.linalg.norm(M, 2)
kron = lambda *m: reduce(np.kron, m)

def test_causal_cone_has_at_most_2D_qubits():
    for n, D, q in itertools.product((6, 12), (1, 2, 3, 4), (0, 3, 5)):
        for offset in (0, 1): c = [(None, [i, i+1]) for d in range(D) for i in range((d + offset) % 2, n-1, 2)]; assert len(causal_cone(c, [q])[1]) <= 2 * D

def test_trotter_bound():
    ratio = []
    for _ in range(200):
        A, B = hermitian(4), hermitian(4); t, r = rng.uniform(0, 3), int(rng.integers(1, 12)); step = expi(A, t/r) @ expi(B, t/r)
        error, bound = norm(np.linalg.matrix_power(step, r) - expi(A + B, t)), t**2 / (2*r) * norm(A @ B - B @ A); assert error <= bound + 1e-12; ratio.append(error / bound)
    A, B, t = X, Z, 1e-3; assert np.isclose(norm(expi(A, t) @ expi(B, t) - expi(A + B, t)) / (t**2 / 2 * norm(A @ B - B @ A)), 1, atol=1e-2)      # the constant 1/2 cannot be improved

def test_truncation_is_optimal():
    for _ in range(200):
        psi = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5)); psi /= np.linalg.norm(psi); s = np.linalg.svd(psi, compute_uv=False); assert -(s**2 * np.log2(s**2)).sum() <= np.log2(4) + 1e-12
        for k in (1, 2, 3): phi = (rng.normal(size=(4, k)) + 1j * rng.normal(size=(4, k))) @ (rng.normal(size=(k, 5)) + 1j * rng.normal(size=(k, 5))); phi /= np.linalg.norm(phi); assert abs(np.vdot(phi, psi))**2 <= (s[:k]**2).sum() + 1e-12

def test_gate_multiplies_the_schmidt_rank_by_at_most_four():
    U = random_unitary(4, rng).reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4); assert np.linalg.matrix_rank(U) <= 4
    for D in range(1, 7):
        n = 12; m = MPS([[1, 0]] * n, chi=10**6); [m.gate2(random_unitary(4, rng), i) for d in range(D) for i in range(d % 2, n-1, 2)]; assert all(len(m.schmidt(i)) <= 4 ** ((D + 1) // 2) for i in range(n-1))

def test_stabilizer_projector_and_measurement():
    """Product of (1+P_j)/2 projects on one state; if Z_a commutes with all generators, Z_a or -Z_a is in the group."""
    letter = lambda t, k: (-1) ** int(t.r[k]) * kron(*[{(0, 0): I2, (1, 0): X, (0, 1): Z, (1, 1): Y}[(int(t.x[k, q]), int(t.z[k, q]))] for q in range(3)])
    seen = 0
    for _ in range(60):
        t = Stabilizer(3)
        for _ in range(20): a, b = (int(v) for v in rng.permutation(3)[:2]); [lambda: t.h(a), lambda: t.s(a), lambda: t.cnot(a, b)][int(rng.integers(3))]()
        P = [letter(t, 3 + j) for j in range(3)]; proj = reduce(np.matmul, [(np.eye(8) + p) / 2 for p in P]); assert np.isclose(np.trace(proj), 1) and np.allclose(proj @ proj, proj)
        group = [reduce(np.matmul, [p for p, on in zip(P, bits) if on], np.eye(8)) for bits in itertools.product((0, 1), repeat=3)]; assert np.allclose(sum(group) / 8, proj)
        for a in range(3):
            Za = kron(*[Z if q == a else I2 for q in range(3)])
            if all(np.allclose(p @ Za, Za @ p) for p in P): seen += 1; assert any(np.allclose(g, Za) or np.allclose(g, -Za) for g in group)
    assert seen > 10

def gap(f): return int(sum((-1) ** int(v) for v in f.reshape(-1)))
def signed_gap_from_probabilities(f):
    """Recover sum_x (-1)^f(x) from absolute values only: follow the half with the larger absolute value."""
    size = abs(gap(f)); g = f
    while g.ndim: g = max((g[0], g[1]), key=lambda h: abs(gap(h)))
    return size * (-1) ** int(g)
def test_probabilities_are_enough_to_count():
    for _ in range(400): f = rng.integers(0, 2, (2,) * int(rng.integers(1, 7))) if rng.random() < .5 else (rng.random((2,) * int(rng.integers(1, 7))) < rng.random()).astype(int); assert signed_gap_from_probabilities(f) == gap(f)

def test_simon_classical_bound_needs_random_labels():
    n, q, N = 6, 7, 2**6 - 1; bound, hits = q * (q - 1) / 2 / N, 0
    for _ in range(4000):
        s = int(rng.integers(1, 2**n)); xs = [1, 2, 4, 8, 16, 32, 63]; hits += any(a ^ b == s for a, b in itertools.combinations(xs, 2))
    assert hits / 4000 <= bound + 4 * np.sqrt(bound / 4000) and hits / 4000 > bound / 2
    for s in range(1, 2**n): x = 2**n - 1; assert min(x, x ^ s) ^ x == s                # f(x) = min(x, x+s): one question reveals s

def test_simon_quantum_probability_and_repetitions():
    n, s = 4, 0b0110; count = []
    for _ in range(3000):
        basis, k = {}, 0
        while len(basis) < n - 1:
            y = int(rng.choice([y for y in range(2**n) if (y & s).bit_count() % 2 == 0])); k += 1
            while y and y.bit_length() in basis: y ^= basis[y.bit_length()]
            if y: basis[y.bit_length()] = y
        count.append(k)
    expected = sum(1 / (1 - 2.0**-j) for j in range(1, n)); assert abs(np.mean(count) - expected) < 5 * np.std(count) / 3000**.5 and expected < n + 1

def test_haar_moment():
    d = 6; p = np.array([abs(random_unitary(d, rng)[:, 0])**2 for _ in range(20000)]); assert np.isclose((p**2).mean(), 2 / (d * (d + 1)), rtol=.02) and np.isclose((p[:, 0] * p[:, 1]).mean(), 1 / (d * (d + 1)), rtol=.03)
