# %% [markdown]
# # 11. The examples worked by hand, checked by computer
# Every calculation in the green boxes of the notes is repeated here with the simulators. The common example is the three-qubit circuit
# $H_1$, CNOT$_{12}$, CNOT$_{23}$, $T_1$, $H_1$, $H_2$, $H_3$, which gives $\langle Z_1Z_2Z_3\rangle=1/\sqrt2$.

# %%
import itertools
from functools import reduce
import numpy as np
from common import *
from simulators import *

w, r2, r3 = np.exp(1j * np.pi / 4), np.sqrt(2), np.sqrt(3); checks = {}
def check(name, computed, by_hand):
    ok = np.allclose(computed, by_hand); checks[name] = bool(ok); print(f"{'ok ' if ok else 'BAD'} {name}: {np.round(np.asarray(computed), 4).tolist()}")
kron = lambda *m: reduce(np.kron, m); bits = list(itertools.product((0, 1), repeat=3))
def state(**amps): v = np.zeros(8, complex); [v.__setitem__(int(k[1:], 2), a) for k, a in amps.items()]; return v
circuit = [(H, [0]), (CNOT, [0, 1]), (CNOT, [1, 2]), (T, [0]), (H, [0]), (H, [1]), (H, [2])]; ZZZ = kron(Z, Z, Z)

# %% [markdown]
# ### State vector

# %%
c = 1/(2*r2)
hand = [state(b000=1/r2, b100=1/r2), state(b000=1/r2, b110=1/r2), state(b000=1/r2, b111=1/r2), state(b000=1/r2, b111=w/r2), state(b000=.5, b100=.5, b011=w/2, b111=-w/2),
        state(b000=c, b010=c, b100=c, b110=c, b001=w*c, b011=-w*c, b101=-w*c, b111=w*c), np.array([(1 + w*(-1)**sum(b))/4 for b in bits])]
psi = zero_state(3)
for k, ((gate, q), h) in enumerate(zip(circuit, hand)): psi = apply_gate(psi, gate, q); check(f"state after gate {k+1}", psi, h)
p = np.abs(psi)**2; check("probabilities (even, odd number of ones)", [p[0], p[1]], [(2 + r2)/16, (2 - r2)/16]); check("<Z1Z2Z3>", (p @ np.diag(ZZZ)).real, 1/r2)

# %% [markdown]
# ### Sum over paths and tensor contraction

# %%
a, count = amplitude([(g, q, 3) for g, q in circuit], 0); check("amplitude <000|U|000>", a, (1 + w)/4); print("paths visited by the program:", count)
zero = np.array([1, 0]); copy = CNOT.reshape(2, 2, 2, 2)[:, :, :, 0]; hvec = H @ zero; avec = zero @ H @ T
check("CNOT with target 0 copies the bit", copy, [[[1, 0], [0, 0]], [[0, 0], [0, 1]]]); M = np.einsum("ijk,k->ij", copy, hvec); u = np.einsum("klj,k,l->j", copy, hvec, hvec); v = M @ u
check("M", M, np.eye(2)/r2); check("u", u, [.5, .5]); check("v", v, [c, c]); check("contraction", v @ avec, (1 + w)/4)

# %% [markdown]
# ### Noise: damping on each of three qubits

# %%
g = .25; phi = state(b000=.6, b111=.8); K = damping(g); total = sum(kron(*[Z if i == j else I2 for i in range(3)]) for j in range(3)); prob, value = {}, {}
for js in itertools.product((0, 1), repeat=3):
    b = kron(*[K[j] for j in js]) @ phi; q = np.vdot(b, b).real; prob.setdefault(sum(js), []).append(q); value[sum(js)] = np.vdot(b, total @ b).real / q
check("probability of 0, 1, 2, 3 jumps", [sum(prob[k]) for k in range(4)], [.63, .27, .09, .01]); check("Z1+Z2+Z3 after 0, 1, 2, 3 jumps", [value[k] for k in range(4)], [3/7, -1, 1, 3])
check("average", sum(sum(prob[k]) * value[k] for k in range(4)), .12); rho = np.outer(phi, phi.conj()).reshape(-1)
for j in range(3): rho = apply_channel(rho, K, [j])
check("exact value from the density matrix", np.trace(rho.reshape(8, 8) @ total).real, .12)

# %% [markdown]
# ### Product formula and Lanczos for three spins

# %%
A = kron(Z, Z, I2) + kron(I2, Z, Z); B = sum(kron(*[X if i == j else I2 for i in range(3)]) for j in range(3)); e, V = np.linalg.eigh(A + B); t = .2; X2 = kron(I2, X, I2); start = zero_state(3)
expm = lambda M, s: (lambda e, v: v @ np.diag(np.exp(-1j*e*s)) @ v.conj().T)(*np.linalg.eigh(M)); exact = np.vdot(expm(A+B, t) @ start, X2 @ expm(A+B, t) @ start).real; trot = {}
for r in (1, 2, 4, 8):
    s = start
    for _ in range(r): s = expm(A, t/r) @ expm(B, t/r) @ s
    trot[r] = np.vdot(s, X2 @ s).real
check("one step, closed form", trot[1], .5*np.sin(4*t)**2); neighbours = {(a, b): 2*t*((-1)**a + (-1)**b) for a in (0, 1) for b in (0, 1)}
check("one step, sum over neighbours", sum(np.cos(t)**(2*(2-a-b)) * np.sin(t)**(2*(a+b)) * np.sin(2*t) * np.sin(f) for (a, b), f in neighbours.items()), trot[1]); print("exact:", round(exact, 4), {k: round(v, 4) for k, v in trot.items()})
W = state(b001=1/r3, b010=1/r3, b100=1/r3).real; Wbar = state(b011=1/r3, b101=1/r3, b110=1/r3).real; Q = np.array([start.real, W, Wbar, state(b111=1).real]).T; small = Q.T @ B.real @ Q
check("Lanczos matrix", small, [[0, r3, 0, 0], [r3, 0, 2, 0], [0, 2, 0, r3], [0, 0, r3, 0]]); e4, v4 = np.linalg.eigh(small); check("eigenvalues", e4, [-3, -1, 1, 3]); check("weights", v4[0]**2, [1/8, 3/8, 3/8, 1/8])
check("return amplitude", (v4[0]**2 * np.exp(-1j*e4*.7)).sum(), np.cos(.7)**3); check("space is complete", B @ Q, Q @ small)

# %% [markdown]
# ### Stabilizer (with S in place of T)

# %%
tab = Stabilizer(3); letters = lambda k: ("-" if tab.r[3+k] else "+") + "".join("IXZY"[int(tab.x[3+k, q]) + 2*int(tab.z[3+k, q])] for q in range(3)); history = [[letters(k) for k in range(3)]]
for f, args in ((tab.h, (0,)), (tab.cnot, (0, 1)), (tab.cnot, (1, 2)), (tab.s, (0,)), (tab.h, (0,)), (tab.h, (1,)), (tab.h, (2,))): f(*args); history.append([letters(k) for k in range(3)])
print("generators:", history); checks["stabilizer history"] = history == [["+ZII", "+IZI", "+IIZ"], ["+XII", "+IZI", "+IIZ"], ["+XXI", "+ZZI", "+IIZ"], ["+XXX", "+ZZI", "+IZZ"], ["+YXX", "+ZZI", "+IZZ"], ["-YXX", "+XZI", "+IZZ"], ["-YZX", "+XXI", "+IXZ"], ["-YZZ", "+XXI", "+IXX"]]
class Fixed: random = lambda self: 0.9                                                                          # forces outcome 0
m, was_random = tab.measure(0, Fixed()); after_m = sorted(letters(k) for k in range(3)); print("measure qubit 1:", m, was_random, after_m); checks["after measuring"] = (m, was_random, after_m) == (0, True, sorted(["+ZII", "-ZYZ", "+IXX"]))

# %% [markdown]
# ### Matrix product state

# %%
R = np.array([[.8, -.6], [.6, .8]]); m = MPS([[1, 0]] * 3); m.gate1(R, 0); s1 = m.gate2(CNOT, 0); s2 = m.gate2(CNOT, 1); check("Schmidt coefficients at both cuts", [s1, s2], [[.8, .6], [.8, .6]]); check("state", m.vector(), state(b000=.8, b111=.6))
A1, A2, A3 = [np.array([[1, 0]]), np.array([[0, 1]])], [np.diag([.8, 0]), np.diag([0, .6])], [np.array([[1], [0]]), np.array([[0], [1]])]; check("matrices multiply to the state", [(A1[a] @ A2[b] @ A3[c_])[0, 0] for a, b, c_ in bits], state(b000=.8, b111=.6))
check("entropy", entropy(s1), -.64*np.log2(.64) - .36*np.log2(.36)); cut = MPS([[1, 0]] * 3, chi=1); cut.gate1(R, 0); cut.gate2(CNOT, 0); cut.gate2(CNOT, 1); check("discarded weight", cut.discarded, .36); check("fidelity", abs(np.vdot(cut.vector(), m.vector()))**2, .64)

# %% [markdown]
# ### Free fermions

# %%
th, q3 = np.pi/3, r3/4; f = FreeFermions(3); f.rzz(0, th); check("row 1 and row 2 after the first gate", f.G[:2], [[0, .5, -r3/2, 0, 0, 0], [-.5, 0, 0, r3/2, 0, 0]]); f.rzz(1, th)
upper = np.zeros((6, 6)); upper[0, 1], upper[0, 2], upper[1, 3], upper[1, 4], upper[2, 3], upper[2, 4], upper[3, 5], upper[4, 5] = .5, -r3/2, q3, -.75, .25, -q3, r3/2, .5; check("G after both R_ZZ", f.G, upper - upper.T)
f.rx(1, np.pi/2); check("<X1>, <X2>, <X3>", [f.x(j) for j in range(3)], [.5, .25, .5]); check("<Z1Z2>, <Z2Z3>", [f.zz(0), f.zz(1)], [q3, q3])
q = np.full(8, 8**-.5, complex); q = apply_gate(apply_gate(apply_gate(q, rotation(np.kron(Z, Z), th), [0, 1]), rotation(np.kron(Z, Z), th), [1, 2]), rotation(X, np.pi/2), [1]); check("same from the state vector", [expectation(q, X, [1]), expectation(q, np.kron(Z, Z), [0, 1]), expectation(q, np.kron(Z, Z), [1, 2])], [.25, q3, q3])

# %% [markdown]
# ### Pauli propagation

# %%
def full(gate, qs):
    if len(qs) == 1: return kron(*[gate if i == qs[0] else I2 for i in range(3)])
    return kron(gate, I2) if qs == [0, 1] else kron(I2, gate)
O, P = ZZZ, lambda s: kron(*[{"I": I2, "X": X, "Y": Y, "Z": Z}[ch] for ch in s])
for k, ((gate, qs), h) in enumerate(zip(circuit[::-1], [P("ZZX"), P("ZXX"), P("XXX"), (P("XXX") - P("YXX"))/r2, (P("XXI") - P("YXI"))/r2, (P("XII") - P("YII"))/r2, (P("ZII") + P("YII"))/r2])): U = full(gate, qs); O = U.conj().T @ O @ U; check(f"observable after step {k+1}", np.abs(O - h).max(), 0)
check("value in |000>", O[0, 0], 1/r2)

# %% [markdown]
# ### Simon's algorithm with three input qubits, s = 110

# %%
secret = 0b110; label = {}; f_of = [label.setdefault(min(x, x ^ secret), len(label)) for x in range(8)]; print("f(x):", f_of)
joint = np.zeros((8, 4)); [joint.__setitem__((x, f_of[x]), 8**-.5) for x in range(8)]; out = (np.abs(kron(H, H, H) @ joint)**2).sum(1); check("outcome probabilities of y", out, [.25 if bin(y & secret).count("1") % 2 == 0 else 0 for y in range(8)]); print("possible y:", [format(y, "03b") for y in range(8) if out[y] > 1e-9])

# %%
w8 = np.exp(1j*np.pi/4); mats = [(np.array([[1, 0]]), w8*np.array([[0, 1]])), (np.diag([1, 0]), np.diag([0, 1])), (np.array([[1], [0]])/2**.5, np.array([[0], [1]])/2**.5)]
B = [(a + b) / 2**.5 for a, b in mats]; check("MPS: amplitude of 000 in the common example", (B[0] @ B[1] @ B[2])[0, 0], (1 + w8) / 4)
check("stabilizer: CNOT maps XZ to -YY", CNOT @ np.kron(X, Z) @ CNOT, -np.kron(Y, Y)); check("stabilizer: CNOT maps YY to -XZ", CNOT @ np.kron(Y, Y) @ CNOT, -np.kron(X, Z))
print("\nall checks passed:", all(checks.values()), len(checks)); save_results("by_hand", checks=checks, exact=exact, trotter={str(k): v for k, v in trot.items()}, entropy=entropy(np.array([.8, .6])))
