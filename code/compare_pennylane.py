"""Optional check against an independent program:   pip install pennylane;   python compare_pennylane.py
Random circuits on 5 qubits are run by our simulators and by PennyLane. The notes were checked with PennyLane 0.45.0."""
import numpy as np
import pennylane as qml
from simulators import *

n, rng, worst = 5, np.random.default_rng(0), {}
def record(name, difference): worst[name] = max(worst.get(name, 0.0), float(np.abs(difference).max()))
def pair(): a = int(rng.integers(n - 1)); return [a, a + 1]

# state vectors: random one- and two-qubit unitaries
for _ in range(20):
    gates = [(random_unitary(2, rng), [int(rng.integers(n))]) if rng.random() < .5 else (random_unitary(4, rng), pair()) for _ in range(25)]
    psi = zero_state(n)
    for U, q in gates: psi = apply_gate(psi, U, q)
    @qml.qnode(qml.device("default.qubit", wires=n))
    def state():
        for U, q in gates: qml.QubitUnitary(U, wires=q)
        return qml.state()
    record("state vector", state() - psi)

# noise: density matrix with amplitude damping after every gate
for _ in range(10):
    gates = [(random_unitary(4, rng), pair(), float(rng.uniform(0, .4))) for _ in range(12)]
    rho = np.zeros((2**n, 2**n), complex); rho[0, 0] = 1; rho = rho.reshape(-1)
    for U, q, g in gates:
        rho = apply_channel(rho, [U], q); rho = apply_channel(rho, damping(g), [q[0]])
    @qml.qnode(qml.device("default.mixed", wires=n))
    def noisy():
        for U, q, g in gates: qml.QubitUnitary(U, wires=q); qml.AmplitudeDamping(g, wires=q[0])
        return qml.density_matrix(wires=range(n))
    record("noise", noisy() - rho.reshape(2**n, 2**n))

# stabilizer states: every measured string must be possible, with probability (1/2)^(number of random outcomes)
for _ in range(30):
    word = [("H", [int(rng.integers(n))]) if r < .4 else ("S", [int(rng.integers(n))]) if r < .7 else ("CNOT", pair()) for r in rng.random(40)]
    tab = Stabilizer(n)
    for name, q in word: {"H": tab.h, "S": tab.s, "CNOT": tab.cnot}[name](*q)
    @qml.qnode(qml.device("default.qubit", wires=n))
    def probabilities():
        for name, q in word: getattr(qml, {"H": "Hadamard"}.get(name, name))(wires=q)
        return qml.probs(wires=range(n))
    outcomes = [tab.measure(q, rng) for q in range(n)]; b = int("".join(str(m) for m, _ in outcomes), 2)
    record("stabilizer", probabilities()[b] - 0.5 ** sum(random for _, random in outcomes))

# Pauli propagation: rotations about random Pauli words, expectation value of a random word
for _ in range(20):
    words = [(int(x), int(z), float(t)) for x, z, t in zip(rng.integers(0, 2**n, 15), rng.integers(1, 2**n, 15), rng.uniform(-3, 3, 15))]
    label = lambda x, z: "".join("IXZY"[(x >> q & 1) + 2 * (z >> q & 1)] for q in range(n))
    x, z = int(rng.integers(0, 2**n)), int(rng.integers(1, 2**n)); o = PauliSum(x, z)
    for wx, wz, t in reversed(words): o.rotate(wx, wz, t)
    @qml.qnode(qml.device("default.qubit", wires=n))
    def value():
        for wx, wz, t in words: qml.PauliRot(t, label(wx, wz), wires=range(n))
        return qml.expval(qml.pauli.string_to_pauli_word(label(x, z)))
    record("Pauli propagation", np.array(value() - o.on_zeros()))

for name, d in worst.items(): print(f"{name:18s} largest difference {d:.1e}")
assert max(worst.values()) < 1e-10; print("all four simulators agree with PennyLane", qml.__version__)
