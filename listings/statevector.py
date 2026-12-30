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
