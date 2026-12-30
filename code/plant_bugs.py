"""Testing the tests: plant one bug at a time in a copy of simulators.py and see whether
test_simulators.py notices.   Run:  python3 plant_bugs.py   (about half a minute)"""
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = (HERE / 'simulators.py').read_text()
M=[('apply_gate: transpose gate','axes=(range(k, 2 * k), qubits))','axes=(range(k), qubits))'),
('sample: amplitudes not squared','p = np.abs(psi) ** 2\n    return rng.choice','p = np.abs(psi)\n    return rng.choice'),
('path sum: conjugate','total + gate[row, col] * a','total + np.conj(gate[row, col]) * a'),
('damping: g instead of sqrt(g)','[0, np.sqrt(g)]','[0, g]'),
('channel: missing conj','K.conj(), bra)','K, bra)'),
('jump: not normalised','return branches[j] / np.sqrt(p[j])','return branches[j]'),
('jump: uniform choice','rng.choice(len(p), p=p / p.sum())\n    return branches','rng.choice(len(p))\n    return branches'),
('stabilizer H sign','def h(self, a):\n        self.r ^= self.x[:, a] & self.z[:, a]','def h(self, a):\n        pass'),
('stabilizer S sign','def s(self, a):\n        self.r ^= self.x[:, a] & self.z[:, a]','def s(self, a):\n        pass'),
('stabilizer CNOT sign','self.r ^= self.x[:, a] & self.z[:, b] & ~(self.x[:, b] ^ self.z[:, a])','pass'),
('stabilizer product phase','% 4 == 2\n        self.x[rows]','% 4 == 9\n        self.x[rows]'),
('fixed outcome phase','return int(power % 4 == 2), False','return int(self.r[rows].sum() % 2), False'),
('random outcome biased','rng.random() < 0.5','rng.random() < 0.6'),
('destabilizer not updated','self.x[p - n], self.z[p - n], self.r[p - n] = self.x[p], self.z[p], self.r[p]','pass'),
('MPS keep smallest','min(self.chi, int((s > self.cutoff).sum())))','min(self.chi, int((s > self.cutoff).sum())) )\n        s, u, v = s[::-1], u[:, ::-1], v[::-1]'),
('MPS no renormalisation','s = s[:keep] / np.linalg.norm(s[:keep])','s = s[:keep]'),
('MPS discarded not squared','self.discarded += (s[keep:] ** 2).sum()','self.discarded += s[keep:].sum()'),
('MPS wrong centre','self.move_center(i if self.center <= i else i + 1)','pass'),
('MPS left move broken','Q.T.reshape(-1, d, r), i - 1\n            self.A[i - 1] = np.tensordot(self.A[i - 1], R.T, 1)','Q.T.reshape(-1, d, r), i - 1\n            self.A[i - 1] = np.tensordot(self.A[i - 1], R.conj().T, 1)'),
('entropy natural log','np.log2(p)).sum()','np.log(p)).sum()'),
('cone too small','cone |= set(q)','pass'),
('network end not conjugated','[np.conj(end[q]) for q in end]','[np.asarray(end[q]) for q in end]'),
('plan width wrong','max(width, len(a ^ b))','max(width, len(a ^ b) - 1)'),
('plan work wrong','work + 2.0 ** len(a | b)','work + 2.0 ** len(a ^ b)'),
('fermion direction','[[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]','[[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]'),
('Pauli sign','power % 4 == 0, 1.0, -1.0','power % 4 == 0, 1.0, 1.0'),
('Pauli no merge','np.add.reduceat(c, np.flatnonzero(first))','c[first]'),
('Pauli noise exponent','(1 - p) ** np.bitwise_count(self.x | self.z)','(1 - p) ** np.bitwise_count(self.x)'),
('Pauli weight cut','np.bitwise_count(x | z) <= self.max_weight','np.bitwise_count(x) <= self.max_weight'),
('Pauli tol','np.abs(c) > self.tol','np.abs(c) > 100 * self.tol')]


def run(k):
    name, old, new = M[k]
    assert s.count(old) == 1, f"pattern of '{name}' found {s.count(old)} times"
    with tempfile.TemporaryDirectory() as d:
        Path(d, "simulators.py").write_text(s.replace(old, new))
        shutil.copy(HERE / "test_simulators.py", d)
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "test_simulators.py"], cwd=d, capture_output=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"))
    return name, {0: "SURVIVED", 1: "caught"}.get(r.returncode, "error")


with ThreadPoolExecutor(4) as pool: results = list(pool.map(run, range(len(M))))
print(sum(v == "caught" for _, v in results), "of", len(results), "planted bugs caught")
for name, verdict in results:
    if verdict != "caught": print("  ", verdict, name)
