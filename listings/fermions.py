class FreeFermions:
    """Chains with gates R_X and R_ZZ only. The state is a 2n x 2n matrix G_kl = i<g_k g_l>, k != l.
    Majorana operators: g_2j = X_0...X_{j-1} Z_j and g_2j+1 = X_0...X_{j-1} Y_j."""
    def __init__(self, n):                                     # start: all qubits in |+>
        self.n, self.G = n, np.zeros((2 * n, 2 * n))
        for j in range(n):
            self.G[2*j, 2*j+1], self.G[2*j+1, 2*j] = 1, -1

    def _rotate(self, k, l, t):
        """Conjugation by the gate is a rotation by t in the (k, l) plane."""
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        self.G[[k, l]] = R @ self.G[[k, l]]
        self.G[:, [k, l]] = self.G[:, [k, l]] @ R.T

    def rx(self, j, t):                                        # X_j = i g_2j g_2j+1
        assert 0 <= j < self.n
        self._rotate(2*j, 2*j+1, t)

    def rzz(self, j, t):                                       # Z_j Z_{j+1} = i g_2j+1 g_2j+2
        assert 0 <= j < self.n - 1                             # open chain
        self._rotate(2*j+1, 2*j+2, t)

    def x(self, j): return self.G[2*j, 2*j+1]
    def zz(self, j): return self.G[2*j+1, 2*j+2]
