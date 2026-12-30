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
