def trotter(psi, steps, order):
    """First- or second-order product formula. Diagonal and transverse parts alternate."""
    dt = t / steps
    kick = lambda psi, a: np.exp(-1j * a * diagonal) * psi            # Z terms commute
    def flip(psi, a):                                                 # X terms commute
        for q in range(n):
            psi = apply_gate(psi, rotation(X, -2 * h * a), [q])
        return psi
    for _ in range(steps):
        if order == 1:
            psi = kick(flip(psi, dt), dt)                             # X terms first, as in the text
        else:
            psi = kick(flip(kick(psi, dt / 2), dt), dt / 2)
    return psi

def lanczos(psi, m):
    """exp(-iHt) psi from the Krylov space spanned by psi, H psi, ..., H^(m-1) psi."""
    Q, a, b = [psi / np.linalg.norm(psi)], [], []
    for j in range(m):
        w = apply_h(Q[j])
        a.append(np.vdot(Q[j], w).real)
        for q in Q:                                                   # stay orthogonal
            w = w - np.vdot(q, w) * q
        b.append(np.linalg.norm(w))
        if j == m - 1 or b[j] < 1e-10:                                # done, or nothing new: exact
            break
        Q.append(w / b[j])
    e, v = np.linalg.eigh(np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1))
    return np.linalg.norm(psi) * (np.array(Q).T @ (v @ (np.exp(-1j * e * t) * v[0])))
