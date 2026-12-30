"""Seven small simulators of quantum systems, written to be read.

Conventions: qubits are numbered 0, ..., n-1; qubit 0 is the leftmost factor of the tensor product.
R_P(t) = exp(-i t P / 2) for a Pauli word P.   Needs only NumPy.
"""
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1]).astype(complex)
H = (X + Z) / np.sqrt(2)
S = np.diag([1, 1j])
T = np.diag([1, np.exp(1j * np.pi / 4)])
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
CZ = np.diag([1, 1, 1, -1]).astype(complex)


def rotation(P, t):
    """exp(-i t P / 2) for a matrix P with P^2 = 1."""
    return np.cos(t / 2) * np.eye(len(P)) - 1j * np.sin(t / 2) * P


def random_unitary(d, rng):
    q, r = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    return q * (np.diag(r) / abs(np.diag(r)))


# ------------------------------------------------------------------ 1. state vector
# [snippet: statevector]
def zero_state(n):
    psi = np.zeros(2**n, complex)
    psi[0] = 1
    return psi

def apply_gate(psi, gate, qubits):
    """Apply a k-qubit gate. Only the k axes it touches are contracted."""
    n, k = int(np.log2(psi.size)), len(qubits)
    psi = psi.reshape([2] * n)                                   # one axis per qubit
    gate = gate.reshape([2] * (2 * k))
    psi = np.tensordot(gate, psi, axes=(range(k, 2 * k), qubits))  # new axes come first
    return np.moveaxis(psi, range(k), qubits).reshape(-1)

def expectation(psi, op, qubits):
    return np.vdot(psi, apply_gate(psi, op, qubits)).real

def sample(psi, shots, rng):
    """Bit strings drawn from |psi|^2, as integers."""
    p = np.abs(psi) ** 2
    return rng.choice(len(p), size=shots, p=p / p.sum())
# [end]


# ------------------------------------------------------------------ 2. sum over paths
# [snippet: feynman]
def amplitude(circuit, y, x=0):
    """<y|circuit|x> with one bit string of memory. Also returns the number of paths."""
    if not circuit:
        return (1.0, 1) if y == x else (0.0, 1)
    *rest, (gate, qubits, n) = circuit                     # undo the last gate
    row = 0
    for q in qubits:
        row = 2 * row + (y >> (n - 1 - q) & 1)
    total, paths = 0, 0
    for col in np.flatnonzero(gate[row]):                  # all bit strings that lead to y
        z = y
        for j, q in enumerate(reversed(qubits)):
            bit = 1 << (n - 1 - q)
            z = z | bit if col >> j & 1 else z & ~bit
        a, p = amplitude(rest, z, x)
        total, paths = total + gate[row, col] * a, paths + p
    return total, paths
# [end]


# ------------------------------------------------------------------ 3. noise
# [snippet: noise]
def damping(g):
    """Amplitude damping: an excited qubit decays with probability g."""
    return [np.array([[1, 0], [0, np.sqrt(1 - g)]], complex),
            np.array([[0, np.sqrt(g)], [0, 0]], complex)]

def apply_channel(rho, kraus, qubits):
    """Exact evolution of a density matrix, stored as a vector with 2n axes."""
    n = int(np.log2(rho.size)) // 2
    bra = [q + n for q in qubits]
    return sum(apply_gate(apply_gate(rho, K, qubits), K.conj(), bra) for K in kraus)

def quantum_jump(psi, kraus, qubits, rng):
    """One random branch: K_j is chosen with probability |K_j psi|^2."""
    branches = [apply_gate(psi, K, qubits) for K in kraus]
    p = np.array([np.vdot(b, b).real for b in branches])
    j = rng.choice(len(p), p=p / p.sum())
    return branches[j] / np.sqrt(p[j])
# [end]


# ------------------------------------------------------------------ 4. stabilizer states
# [snippet: stabilizer]
def phase_power(x1, z1, x2, z2):
    """The power of i that appears when the Pauli words 1 and 2 are multiplied."""
    plus = (x1 & z1 & z2 & ~x2) | (x1 & ~z1 & z2 & x2) | (~x1 & z1 & x2 & ~z2)
    minus = (x1 & z1 & x2 & ~z2) | (x1 & ~z1 & z2 & ~x2) | (~x1 & z1 & x2 & z2)
    return plus.sum(-1).astype(int) - minus.sum(-1)

class Stabilizer:
    """Tableau of Aaronson and Gottesman. Rows 0..n-1: destabilizers, rows n..2n-1: stabilizers."""
    def __init__(self, n):
        self.n = n
        self.x = np.eye(2 * n, n, dtype=bool)                 # X part of each row
        self.z = np.eye(2 * n, n, k=-n, dtype=bool)           # Z part
        self.r = np.zeros(2 * n, bool)                        # sign: True means -1

    def h(self, a):
        self.r ^= self.x[:, a] & self.z[:, a]
        self.x[:, a], self.z[:, a] = self.z[:, a].copy(), self.x[:, a].copy()

    def s(self, a):
        self.r ^= self.x[:, a] & self.z[:, a]
        self.z[:, a] ^= self.x[:, a]

    def cnot(self, a, b):
        self.r ^= self.x[:, a] & self.z[:, b] & ~(self.x[:, b] ^ self.z[:, a])
        self.x[:, b] ^= self.x[:, a]
        self.z[:, a] ^= self.z[:, b]

    def _multiply(self, rows, i):
        """Replace each listed row by its product with row i, keeping track of signs."""
        power = phase_power(self.x[i], self.z[i], self.x[rows], self.z[rows])
        self.r[rows] = (power + 2 * self.r[rows] + 2 * self.r[i]) % 4 == 2
        self.x[rows] ^= self.x[i]
        self.z[rows] ^= self.z[i]

    def measure(self, a, rng):
        """Measure Z on qubit a. Returns (outcome, was it random?)."""
        n = self.n
        anti = np.flatnonzero(self.x[n:, a]) + n     # stabilizers that anticommute with Z_a
        if len(anti):                                          # random outcome
            p = anti[0]
            others = np.flatnonzero(self.x[:, a])
            self._multiply(others[others != p], p)
            self.x[p - n], self.z[p - n], self.r[p - n] = self.x[p], self.z[p], self.r[p]
            self.x[p], self.z[p] = False, False
            self.z[p, a], self.r[p] = True, rng.random() < 0.5
            return int(self.r[p]), True
        rows = np.flatnonzero(self.x[:n, a]) + n      # fixed outcome: +-Z_a is a product of these
        x, z = self.x[rows], self.z[rows]
        before_x = np.logical_xor.accumulate(x, axis=0) ^ x    # product of all earlier rows
        before_z = np.logical_xor.accumulate(z, axis=0) ^ z
        power = phase_power(x, z, before_x, before_z).sum() + 2 * self.r[rows].sum()
        return int(power % 4 == 2), False
# [end]


# ------------------------------------------------------------------ 5. matrix product states
# [snippet: mps]
class MPS:
    """Matrix product state with open ends. A[i] has the axes (left bond, qubit, right bond).
    `vectors` are the normalized states of the single qubits at the start."""
    def __init__(self, vectors, chi=32, cutoff=1e-12):
        self.A = [np.asarray(v, complex).reshape(1, 2, 1) for v in vectors]
        self.chi, self.cutoff, self.center, self.discarded = chi, cutoff, 0, 0.0

    def move_center(self, target):
        """QR steps: all tensors to the left (right) of the center are isometries."""
        while self.center < target:
            i = self.center
            l, d, r = self.A[i].shape
            Q, R = np.linalg.qr(self.A[i].reshape(l * d, r))
            self.A[i], self.center = Q.reshape(l, d, -1), i + 1
            self.A[i + 1] = np.tensordot(R, self.A[i + 1], 1)
        while self.center > target:
            i = self.center
            l, d, r = self.A[i].shape
            Q, R = np.linalg.qr(self.A[i].reshape(l, d * r).T)
            self.A[i], self.center = Q.T.reshape(-1, d, r), i - 1
            self.A[i - 1] = np.tensordot(self.A[i - 1], R.T, 1)

    def gate1(self, U, i):
        self.A[i] = np.einsum("ab,lbr->lar", U, self.A[i])

    def gate2(self, U, i):
        """Two-qubit gate on (i, i+1), followed by an optimal truncation."""
        self.move_center(i if self.center <= i else i + 1)
        theta = np.tensordot(self.A[i], self.A[i + 1], 1)                      # l a b r
        theta = np.einsum("abcd,lcdr->labr", U.reshape(2, 2, 2, 2), theta)
        l, _, _, r = theta.shape
        u, s, v = np.linalg.svd(theta.reshape(2 * l, 2 * r), full_matrices=False)
        keep = max(1, min(self.chi, int((s > self.cutoff).sum())))
        self.discarded += (s[keep:] ** 2).sum()                                # truncation error
        s = s[:keep] / np.linalg.norm(s[:keep])
        self.A[i] = u[:, :keep].reshape(l, 2, keep)
        self.A[i + 1] = (s[:, None] * v[:keep]).reshape(keep, 2, r)
        self.center = i + 1
        return s                                               # Schmidt coefficients

    def expectation(self, op, i):
        self.move_center(i)
        return np.einsum("lar,ab,lbr->", self.A[i].conj(), op, self.A[i]).real

    def schmidt(self, i):
        """Schmidt coefficients of the cut between qubits i and i+1."""
        self.move_center(i)
        l, d, r = self.A[i].shape
        return np.linalg.svd(self.A[i].reshape(l * d, r), compute_uv=False)
# [end]

    def vector(self):
        psi = np.ones((1, 1))
        for A in self.A:
            psi = np.tensordot(psi, A, 1).reshape(-1, A.shape[2])
        return psi.reshape(-1)


def sample_mps(m, rng):
    """One bit string from a matrix product state: measure qubit after qubit, from left to right."""
    m.move_center(0); left, bits = np.ones(1, complex), []
    for A in m.A:
        v = np.tensordot(left, A, 1)                                 # axes: qubit, right bond
        p = (np.abs(v)**2).sum(1); bit = int(rng.random() * p.sum() > p[0])
        bits.append(bit); left = v[bit] / np.sqrt(p[bit])
    return bits

def entropy(s):
    """Entanglement entropy in bits from Schmidt coefficients."""
    p = s[s > 1e-14] ** 2
    return float(abs((p * np.log2(p)).sum()))


# ------------------------------------------------------------------ 6. general tensor networks
# [snippet: network]
def causal_cone(circuit, qubits):
    """The gates that can influence a measurement of `qubits`, and all qubits involved."""
    cone, kept = set(qubits), []
    for gate, q in reversed(circuit):
        if cone & set(q):
            cone |= set(q)
            kept.append((gate, q))
    return kept[::-1], sorted(cone)

def network(circuit, start, end):
    """The number <end|circuit|start> as a list of tensors and their index labels.
    start, end: one vector per qubit. A gate has the indices (outputs, inputs)."""
    wire, label = {q: q for q in start}, max(start) + 1
    tensors, labels = [np.asarray(start[q], complex) for q in start], [(q,) for q in start]
    for gate, qubits in circuit:
        new = tuple(range(label, label + len(qubits)))
        label += len(qubits)
        tensors.append(gate.reshape([2] * (2 * len(qubits))))
        labels.append(new + tuple(wire[q] for q in qubits))
        wire.update(zip(qubits, new))
    return tensors + [np.conj(end[q]) for q in end], labels + [(wire[q],) for q in end]
# [end]

# [snippet: contraction]
def plan(labels, rng=None, temperature=0.0):
    """Greedy order: always merge the pair whose result adds least memory.
    Returns the pairs, log2 of the largest tensor, and log2 of the number of multiplications."""
    live = {i: frozenset(l) for i, l in enumerate(labels)}
    path, width, work, new = [], 0, 0.0, len(live)
    while len(live) > 1:
        owner, pairs = {}, set()
        for i, l in live.items():
            for k in l:
                if k in owner: pairs.add((owner[k], i))
                owner[k] = i
        if not pairs:                                          # only disconnected pieces are left
            pairs = {tuple(list(live)[:2])}
        def score(p):
            a, b = live[p[0]], live[p[1]]
            noise = temperature * rng.gumbel() * 2.0 ** max(len(a), len(b)) if temperature else 0.0
            return 2.0 ** len(a ^ b) - 2.0 ** len(a) - 2.0 ** len(b) - noise
        i, j = min(sorted(pairs), key=score)
        a, b = live.pop(i), live.pop(j)
        live[new] = a ^ b                                      # shared indices are summed
        path.append((i, j)); new += 1
        width, work = max(width, len(a ^ b)), work + 2.0 ** len(a | b)
    return path, width, np.log2(work)

def best_plan(labels, tries=20, seed=0):
    """Repeat the greedy search with some randomness and keep the cheapest plan."""
    rng = np.random.default_rng(seed)
    plans = (plan(labels, rng, t) for t in [0.0] + [0.3] * (tries - 1))
    return min(plans, key=lambda p: (p[1], p[2]))

def contract(tensors, labels, path, fixed={}):
    """Carry out a plan. Indices in `fixed` are set to 0 or 1 instead of being summed (slicing)."""
    pool = {}
    for i, (t, l) in enumerate(zip(tensors, labels)):
        for k in [k for k in l if k in fixed]:
            t, l = np.take(t, fixed[k], axis=l.index(k)), tuple(m for m in l if m != k)
        pool[i] = (t, l)
    for new, (i, j) in enumerate(path, len(pool)):
        (a, la), (b, lb) = pool.pop(i), pool.pop(j)
        shared = [k for k in la if k in lb]
        axes = [la.index(k) for k in shared], [lb.index(k) for k in shared]
        pool[new] = np.tensordot(a, b, axes), tuple(k for k in la + lb if k not in shared)
    return complex(pool.popitem()[1][0])
# [end]


# ------------------------------------------------------------------ 7. free fermions
# [snippet: fermions]
class FreeFermions:
    """Chains with gates R_X and R_ZZ only. The state is a 2n x 2n matrix G_kl = i<g_k g_l>, k != l.
    Majorana operators: g_2j = X_0...X_{j-1} Z_j and g_2j+1 = X_0...X_{j-1} Y_j."""
    def __init__(self, n):                                     # start: all qubits in |+>
        self.n, self.G = n, np.zeros((2 * n, 2 * n))
        for j in range(n):
            self.G[2*j, 2*j+1], self.G[2*j+1, 2*j] = 1, -1

    def _rotate(self, k, l, t):
        """Conjugation by the gate is a rotation by t in the (k, l) plane."""
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        self.G[[k, l]] = R @ self.G[[k, l]]
        self.G[:, [k, l]] = self.G[:, [k, l]] @ R.T

    def rx(self, j, t):                                        # X_j = i g_2j g_2j+1
        assert 0 <= j < self.n
        self._rotate(2*j, 2*j+1, t)

    def rzz(self, j, t):                                       # Z_j Z_{j+1} = i g_2j+1 g_2j+2
        assert 0 <= j < self.n - 1                             # open chain
        self._rotate(2*j+1, 2*j+2, t)

    def x(self, j): return self.G[2*j, 2*j+1]
    def zz(self, j): return self.G[2*j+1, 2*j+2]
# [end]


# ------------------------------------------------------------------ 8. Pauli propagation
# [snippet: pauli]
class PauliSum:
    """Observable sum_k c_k P_k. Each word is P = i^{|x&z|} X^x Z^z with 64-bit masks x, z,
    so there can be at most 64 qubits. Bit i of a mask belongs to qubit i."""
    def __init__(self, x, z, c=1.0, tol=1e-12, max_weight=64):
        self.x, self.z = np.array([x], np.uint64), np.array([z], np.uint64)
        self.c = np.array([c], float)
        self.tol, self.max_weight = tol, max_weight

    def rotate(self, px, pz, t):
        """O -> U^dagger O U with U = R_P(t). Words that anticommute with P split in two."""
        px, pz, count = np.uint64(px), np.uint64(pz), lambda a: np.bitwise_count(a).astype(int)
        anti = (count(self.x & pz) + count(self.z & px)) % 2 == 1
        x, z, c = self.x[anti], self.z[anti], self.c[anti]
        nx, nz = x ^ px, z ^ pz                                # cos(t) Q + sin(t) (i P Q)
        power = 1 + count(px & pz) + count(x & z) - count(nx & nz) + 2 * count(pz & x)
        sign = np.where(power % 4 == 0, 1.0, -1.0)
        self.c[anti] *= np.cos(t)
        new_c = np.sin(t) * sign * c
        self._merge(np.append(self.x, nx), np.append(self.z, nz), np.append(self.c, new_c))

    def _merge(self, x, z, c):
        """Add equal words, then drop small coefficients and heavy words."""
        if len(c) == 0: return                                 # everything was truncated before
        order = np.lexsort((x, z))
        x, z, c = x[order], z[order], c[order]
        first = np.append(True, (x[1:] != x[:-1]) | (z[1:] != z[:-1]))
        c = np.add.reduceat(c, np.flatnonzero(first))
        x, z = x[first], z[first]
        keep = (np.abs(c) > self.tol) & (np.bitwise_count(x | z) <= self.max_weight)
        self.x, self.z, self.c = x[keep], z[keep], c[keep]

    def depolarize(self, p):
        """One layer of depolarizing noise on every qubit: weight w is damped by (1-p)^w."""
        self.c = self.c * (1 - p) ** np.bitwise_count(self.x | self.z).astype(float)

    def on_zeros(self): return self.c[self.x == 0].sum()       # expectation value in |0...0>
    def on_plus(self): return self.c[self.z == 0].sum()        # expectation value in |+...+>
# [end]
