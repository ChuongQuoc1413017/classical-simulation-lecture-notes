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
