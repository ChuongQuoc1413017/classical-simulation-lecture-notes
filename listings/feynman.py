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
