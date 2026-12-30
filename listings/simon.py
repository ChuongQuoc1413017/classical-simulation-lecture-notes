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
