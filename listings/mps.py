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
