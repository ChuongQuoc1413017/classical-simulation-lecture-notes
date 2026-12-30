class PauliSum:
    """Observable sum_k c_k P_k. Each word is P = i^{|x&z|} X^x Z^z with 64-bit masks x, z,
    so there can be at most 64 qubits. Bit i of a mask belongs to qubit i."""
    def __init__(self, x, z, c=1.0, tol=1e-12, max_weight=64):
        self.x, self.z = np.array([x], np.uint64), np.array([z], np.uint64)
        self.c = np.array([c], float)
        self.tol, self.max_weight = tol, max_weight

    def rotate(self, px, pz, t):
        """O -> U^dagger O U with U = R_P(t). Words that anticommute with P split in two."""
        px, pz, count = np.uint64(px), np.uint64(pz), lambda a: np.bitwise_count(a).astype(int)
        anti = (count(self.x & pz) + count(self.z & px)) % 2 == 1
        x, z, c = self.x[anti], self.z[anti], self.c[anti]
        nx, nz = x ^ px, z ^ pz                                # cos(t) Q + sin(t) (i P Q)
        power = 1 + count(px & pz) + count(x & z) - count(nx & nz) + 2 * count(pz & x)
        sign = np.where(power % 4 == 0, 1.0, -1.0)
        self.c[anti] *= np.cos(t)
        new_c = np.sin(t) * sign * c
        self._merge(np.append(self.x, nx), np.append(self.z, nz), np.append(self.c, new_c))

    def _merge(self, x, z, c):
        """Add equal words, then drop small coefficients and heavy words."""
        if len(c) == 0: return                                 # everything was truncated before
        order = np.lexsort((x, z))
        x, z, c = x[order], z[order], c[order]
        first = np.append(True, (x[1:] != x[:-1]) | (z[1:] != z[:-1]))
        c = np.add.reduceat(c, np.flatnonzero(first))
        x, z = x[first], z[first]
        keep = (np.abs(c) > self.tol) & (np.bitwise_count(x | z) <= self.max_weight)
        self.x, self.z, self.c = x[keep], z[keep], c[keep]

    def depolarize(self, p):
        """One layer of depolarizing noise on every qubit: weight w is damped by (1-p)^w."""
        self.c = self.c * (1 - p) ** np.bitwise_count(self.x | self.z).astype(float)

    def on_zeros(self): return self.c[self.x == 0].sum()       # expectation value in |0...0>
    def on_plus(self): return self.c[self.z == 0].sum()        # expectation value in |+...+>
