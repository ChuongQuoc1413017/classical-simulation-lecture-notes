def phase_power(x1, z1, x2, z2):
    """The power of i that appears when the Pauli words 1 and 2 are multiplied."""
    plus = (x1 & z1 & z2 & ~x2) | (x1 & ~z1 & z2 & x2) | (~x1 & z1 & x2 & ~z2)
    minus = (x1 & z1 & x2 & ~z2) | (x1 & ~z1 & z2 & ~x2) | (~x1 & z1 & x2 & z2)
    return plus.sum(-1).astype(int) - minus.sum(-1)

class Stabilizer:
    """Tableau of Aaronson and Gottesman. Rows 0..n-1: destabilizers, rows n..2n-1: stabilizers."""
    def __init__(self, n):
        self.n = n
        self.x = np.eye(2 * n, n, dtype=bool)                 # X part of each row
        self.z = np.eye(2 * n, n, k=-n, dtype=bool)           # Z part
        self.r = np.zeros(2 * n, bool)                        # sign: True means -1

    def h(self, a):
        self.r ^= self.x[:, a] & self.z[:, a]
        self.x[:, a], self.z[:, a] = self.z[:, a].copy(), self.x[:, a].copy()

    def s(self, a):
        self.r ^= self.x[:, a] & self.z[:, a]
        self.z[:, a] ^= self.x[:, a]

    def cnot(self, a, b):
        self.r ^= self.x[:, a] & self.z[:, b] & ~(self.x[:, b] ^ self.z[:, a])
        self.x[:, b] ^= self.x[:, a]
        self.z[:, a] ^= self.z[:, b]

    def _multiply(self, rows, i):
        """Replace each listed row by its product with row i, keeping track of signs."""
        power = phase_power(self.x[i], self.z[i], self.x[rows], self.z[rows])
        self.r[rows] = (power + 2 * self.r[rows] + 2 * self.r[i]) % 4 == 2
        self.x[rows] ^= self.x[i]
        self.z[rows] ^= self.z[i]

    def measure(self, a, rng):
        """Measure Z on qubit a. Returns (outcome, was it random?)."""
        n = self.n
        anti = np.flatnonzero(self.x[n:, a]) + n     # stabilizers that anticommute with Z_a
        if len(anti):                                          # random outcome
            p = anti[0]
            others = np.flatnonzero(self.x[:, a])
            self._multiply(others[others != p], p)
            self.x[p - n], self.z[p - n], self.r[p - n] = self.x[p], self.z[p], self.r[p]
            self.x[p], self.z[p] = False, False
            self.z[p, a], self.r[p] = True, rng.random() < 0.5
            return int(self.r[p]), True
        rows = np.flatnonzero(self.x[:n, a]) + n      # fixed outcome: +-Z_a is a product of these
        x, z = self.x[rows], self.z[rows]
        before_x = np.logical_xor.accumulate(x, axis=0) ^ x    # product of all earlier rows
        before_z = np.logical_xor.accumulate(z, axis=0) ^ z
        power = phase_power(x, z, before_x, before_z).sum() + 2 * self.r[rows].sum()
        return int(power % 4 == 2), False
