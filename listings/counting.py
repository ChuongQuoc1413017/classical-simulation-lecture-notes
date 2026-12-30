def counting_circuit(terms, n):
    """terms: tuples of 1 to 3 variables. Example: (0,), (1, 2) means f = x0 + x1 x2."""
    phase = lambda k: np.diag([1] * (2**k - 1) + [-1]).astype(complex)      # Z, CZ or CCZ
    layer = [(H, [q]) for q in range(n)]
    return layer + [(phase(len(t)), list(t)) for t in terms] + layer

def count_solutions(terms, n):
    """The number of x with f(x) = 1, read off from one amplitude."""
    zero = {q: np.array([1, 0]) for q in range(n)}
    t, l = network(counting_circuit(terms, n), zero, zero)
    return round((1 - contract(t, l, best_plan(l)[0]).real) * 2**n / 2)
