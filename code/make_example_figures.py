"""Draws the illustrations of the examples that are worked by hand (numbers are checked in 11_by_hand.py)."""
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from common import *

PALE, PINK, MINT, LILAC, SAND, LIGHT = "#dbe6f4", "#f6dfdc", "#dcefe3", "#e7dff0", "#f7efdc", "0.95"
def canvas(w, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, w*(ylim[1]-ylim[0])/(xlim[1]-xlim[0]))); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off"); return fig, ax
def T(ax, x, y, s, c="k", fs=9, **k): ax.text(x, y, s, color=c, fontsize=fs, ha=k.pop("ha", "center"), va=k.pop("va", "center"), zorder=6, **k)
def box(ax, x, y, w, h, s="", fc=PALE, ec=BLUE, fs=9, c="k"): ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0,rounding_size=.1", fc=fc, ec=ec, lw=.9, zorder=3)); T(ax, x, y, s, c, fs)
def arrow(ax, a, b, c="k", rad=0, lw=1.1, z=2): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=9, connectionstyle=f"arc3,rad={rad}"), zorder=z)
def line(ax, xs, ys, c="k", lw=1, **k): ax.plot(xs, ys, color=c, lw=lw, zorder=k.pop("zorder", 1), **k)
GATES = ["$H_1$", "CNOT$_{12}$", "CNOT$_{23}$", "$T_1$", "$H_1$", "$H_2$", "$H_3$"]; LABELS = [format(k, "03b") for k in range(8)]
S2 = r"$\frac{1}{\sqrt{2}}$"

# --- the common example
fig, ax = canvas(5.2, (-1, 12.4), (-.6, 3.4))
for k, y in enumerate((2.8, 1.4, 0)): line(ax, [0, 9.4], [y, y]); T(ax, -.45, y, r"$|0\rangle$")
def cnot(x, a, b): line(ax, [x, x], [a, b-.24]); ax.plot(x, a, "ko", ms=5, zorder=4); ax.add_patch(Circle((x, b), .24, fc="white", ec="k", zorder=3)); line(ax, [x-.24, x+.24], [b, b], zorder=4); line(ax, [x, x], [b-.24, b+.24], zorder=4)
box(ax, 1, 2.8, .8, .8, "$H$"); cnot(2.5, 2.8, 1.4); cnot(4, 1.4, 0); box(ax, 5.6, 2.8, .8, .8, "$T$", PINK, RED)
for y in (2.8, 1.4, 0): box(ax, 7.4, y, .8, .8, "$H$")
T(ax, 10.9, 1.4, r"$\langle Z_1Z_2Z_3\rangle=?$"); save_figure(fig, "ex-circuit")

# --- state vector
h, wh, c, wc, mc = r"$\frac{1}{2}$", r"$\frac{\omega}{2}$", "$c$", r"$\omega c$", r"$-\omega c$"; P_, M_ = r"$\frac{1+\omega}{4}$", r"$\frac{1-\omega}{4}$"
cols = [{0: "1"}, {0: S2, 4: S2}, {0: S2, 6: S2}, {0: S2, 7: S2}, {0: S2, 7: r"$\frac{\omega}{\sqrt{2}}$"}, {0: h, 4: h, 3: wh, 7: r"$-\frac{\omega}{2}$"}, {0: c, 2: c, 4: c, 6: c, 1: wc, 3: mc, 5: mc, 7: wc}, {k: P_ if bin(k).count("1") % 2 == 0 else M_ for k in range(8)}]
def targets(k, i):
    if k in (0, 4): return [i, i ^ 4]
    if k == 5: return [i, i ^ 2]
    if k == 6: return [i, i ^ 1]
    if k == 1: return [i ^ 2 if i & 4 else i]
    if k == 2: return [i ^ 1 if i & 2 else i]
    return [i]
fig, ax = canvas(6.6, (-1.2, 18.7), (-.3, 9.3)); W, D = 1.35, 2.45
for r in range(8): T(ax, -.6, 7.4-r, rf"$\psi_{{{LABELS[r]}}}$", fs=8.5)
for k, col in enumerate(cols):
    x = k*D
    for r in range(8): v = col.get(r); ax.add_patch(Rectangle((x, 7.0-r), W, .8, fc=LILAC if v else "white", ec=VIOLET if v else "0.8", lw=.8)); T(ax, x+W/2, 7.4-r, v or "0", "k" if v else "0.7", 8)
    if k < 7:
        T(ax, x+W+(D-W)/2, 8.7, GATES[k], VIOLET, 8.5)
        for i in col:
            for j in targets(k, i): line(ax, [x+W+.03, x+D-.03], [7.4-i, 7.4-j], BLUE if i & 1 == 0 and i < 4 else RED if i & 1 else GREEN, .9)
save_figure(fig, "ex-statevector")

# --- paths
fig, ax = canvas(6.2, (-1.2, 17.3), (-.9, 8.9)); X_ = np.arange(8)*2.4
for x in X_:
    for r in range(8): ax.plot(x, 7-r, "o", color="0.85", ms=4, zorder=2)
for r in range(8): T(ax, -.75, 7-r, LABELS[r], fs=8.5)
A_, B_ = (0,)*8, (0, 4, 6, 7, 7, 3, 1, 0)
for path, col in ((A_, BLUE), (B_, RED)): line(ax, X_, [7-r for r in path], col, 2, zorder=3); ax.plot(X_, [7-r for r in path], "o", color=col, ms=5.5, zorder=4)
for k in range(7): T(ax, X_[k]+1.2, 8.6, GATES[k], VIOLET, 8.5)
for k, v in enumerate((S2, "1", "1", "1", S2, S2, S2)):
    T(ax, X_[k]+1.2, 7.62, v, BLUE, 9); v = r"$\omega$" if k == 3 else v; ym = 7-(B_[k]+B_[k+1])/2; T(ax, X_[k]+1.2+(-.55 if k < 3 else 0 if k == 3 else .6), ym-(.5 if k != 3 else .45), v, RED, 9)
save_figure(fig, "ex-paths")

# --- quantum jumps on three qubits
fig, ax = canvas(6.2, (-.2, 15.6), (-.4, 6.6)); box(ax, 1.9, 3, 3.4, 1.0, r"$0.6|000\rangle+0.8|111\rangle$", fs=8.5)
for y, p, st, z, fc, ec, name in ((5.5, "63%", r"$0.76|000\rangle+0.65|111\rangle$", r"$3/7$", MINT, GREEN, "no jump"), (3.85, "27%", r"$|011\rangle,\ |101\rangle$ or $|110\rangle$", "$-1$", SAND, "#a8741a", "one jump"), (2.15, "9%", r"$|001\rangle,\ |010\rangle$ or $|100\rangle$", "$1$", PINK, RED, "two jumps"), (.5, "1%", r"$|000\rangle$", "$3$", "0.93", "0.4", "three jumps")):
    arrow(ax, (3.62, 3+(y-3)*.08), (7.0, y), ec); T(ax, 6.0, {5.5: 5.35, 3.85: 4.1, 2.15: 1.92, .5: .62}[y], p, ec, 8.5); box(ax, 9.3, y, 4.5, .95, st, fc, ec, 8.5); T(ax, 12.3, y, z, fs=10); T(ax, 14.2, y, name, ec, 8)
T(ax, 12.3, 6.4, r"$\langle Z_1{+}Z_2{+}Z_3\rangle$", fs=8.5); save_figure(fig, "ex-jump")

# --- product formula on the Bloch sphere
def rot(axis, a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if axis == "x" else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
t = .5; u = np.array([1, 0, 1])/np.sqrt(2); start = np.array([0, 0, 1.])
def rodrigues(a): return start*np.cos(a) + np.cross(u, start)*np.sin(a) + u*(u @ start)*(1-np.cos(a))
exact = np.array([rodrigues(2*np.sqrt(2)*s) for s in np.linspace(0, t, 60)])
fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.35), sharey=True)
for ax, r in zip(axs, (1, 2, 4)):
    v, first = start, True; ax.plot(-exact[:, 1], exact[:, 2], color="k", lw=1.6, label="exact")
    for _ in range(r):
        a = np.array([rot("x", s) @ v for s in np.linspace(0, 2*t/r, 25)]); b = np.array([rot("z", s) @ a[-1] for s in np.linspace(0, 2*t/r, 25)])
        ax.plot(-a[:, 1], a[:, 2], color=BLUE, lw=1.4, label="$X$ part" if first else None); ax.plot(-b[:, 1], b[:, 2], color=RED, lw=1.4, label="$Z$ part" if first else None); v, first = b[-1], False
    ax.plot(-exact[-1, 1], exact[-1, 2], "o", color="k", ms=5); ax.plot(-v[1], v[2], "s", color=VIOLET, ms=5); ax.set(title=f"$r={r}$", xlabel=r"$-\langle Y\rangle$", xlim=(-.03, .92)); print("r", r, "z", round(v[2], 4), "exact", round(exact[-1, 2], 4))
axs[0].set_ylabel(r"$\langle Z\rangle$"); axs[0].legend(fontsize=8, loc="lower left"); fig.tight_layout(w_pad=.5); save_figure(fig, "ex-trotter")

# --- Lanczos chain
fig, ax = canvas(6.0, (-.3, 15.0), (-1.2, 2.1)); xs = [1.4, 5.4, 9.4, 13.4]
for x, a, b in zip(xs, ("$q_1$", "$q_2$", "$q_3$", "$q_4$"), (r"$|000\rangle$", "one spin 1", "two spins 1", r"$|111\rangle$")): ax.add_patch(Circle((x, .9), .55, fc=LILAC, ec=VIOLET, zorder=3)); T(ax, x, .9, a, fs=11); T(ax, x, -.25, b, fs=8.5)
for x, b in zip(xs, (r"$\sqrt{3}$", "$2$", r"$\sqrt{3}$")): line(ax, [x+.55, x+3.45], [.9, .9], VIOLET, 1.6); T(ax, x+2, 1.35, b, VIOLET, 10)
save_figure(fig, "ex-lanczos")

# --- stabilizer table
hist = [("ZII", "IZI", "IIZ", "+++"), ("XII", "IZI", "IIZ", "+++"), ("XXI", "ZZI", "IIZ", "+++"), ("XXX", "ZZI", "IZZ", "+++"), ("YXX", "ZZI", "IZZ", "+++"), ("YZZ", "XXI", "IXX", "-++"), ("ZII", "ZYZ", "IXX", "+-+")]; colour = {"I": LIGHT, "X": PALE, "Y": SAND, "Z": PINK}
fig, ax = canvas(6.6, (-.6, 26.2), (-.3, 4.6))
for k, rows in enumerate(hist):
    x = k*3.85
    for r in range(3):
        neg = rows[3][r] == "-"; T(ax, x-.22, 2.85-r*.95, "$-$" if neg else "$+$", RED if neg else "0.5", 9)
        for q in range(3): ch = rows[r][q]; ax.add_patch(Rectangle((x+.05+q*.8, 2.45-r*.95), .76, .8, fc=colour[ch], ec="0.6", lw=.6)); T(ax, x+.43+q*.8, 2.85-r*.95, ch.replace("I", "1"), "0.65" if ch == "I" else "k", 8.5)
    if k < 6: T(ax, x+2.95, 4.15, ["$H_1$", "CNOT$_{12}$", "CNOT$_{23}$", "$S_1$", "$H_1H_2H_3$", "measure 1"][k], VIOLET if k < 5 else RED, 7.5); arrow(ax, (x+2.55, 1.9), (x+3.3, 1.9), VIOLET if k < 5 else RED)
save_figure(fig, "ex-stabilizer")

# --- tensor contraction
def node(ax, x, y, s, fc=LILAC, ec=VIOLET, r=.42): ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=.9, zorder=3)); T(ax, x, y, s, fs=9)
fig, ax = canvas(6.6, (-.7, 21.4), (-2.0, 4.3)); dotk = lambda x, y: ax.plot(x, y, "o", color="k", ms=6.5, zorder=4)
line(ax, [0, 4.6], [3.2, 3.2]); line(ax, [1.6, 1.6], [3.2, 1.7]); line(ax, [1.6, 4.6], [1.7, 1.7]); line(ax, [3.0, 3.0], [1.7, .2]); line(ax, [3.0, 4.6], [.2, .2]); node(ax, 0, 3.2, "$h$"); dotk(1.6, 3.2); dotk(3.0, 1.7); node(ax, 4.6, 3.2, "$a$", PINK, RED); node(ax, 4.6, 1.7, "$h$"); node(ax, 4.6, .2, "$h$")
arrow(ax, (5.4, 1.7), (6.3, 1.7)); line(ax, [7.4, 9.6], [2.6, 2.6]); line(ax, [7.4, 7.4], [2.6, 1.0]); node(ax, 7.4, 2.6, "$M$", MINT, GREEN, .5); node(ax, 9.6, 2.6, "$a$", PINK, RED); node(ax, 7.4, 1.0, "$u$", MINT, GREEN, .5)
arrow(ax, (10.5, 1.7), (11.4, 1.7)); line(ax, [12.6, 14.3], [1.8, 1.8]); node(ax, 12.6, 1.8, "$v$", MINT, GREEN, .5); node(ax, 14.3, 1.8, "$a$", PINK, RED); arrow(ax, (15.2, 1.7), (16.1, 1.7)); box(ax, 18.6, 1.8, 3.4, 1.5, r"$\frac{1+\omega}{4}$", SAND, "#a8741a", 12)
for x, s in ((2.3, "the network"), (8.5, "two merges"), (13.4, "one more"), (18.6, "a number")): T(ax, x, -1.45, s, "0.35", 8)
save_figure(fig, "ex-contraction")

# --- MPS
fig, ax = canvas(6.6, (-.6, 23.4), (-1.6, 3.4))
def leg(x, y=1.5, d=.75): line(ax, [x, x], [y-.4, y-.4-d])
def bond(a, b, lw=2): line(ax, [a, b], [1.5, 1.5], VIOLET, lw)
for x, s in ((.2, "$A_1$"), (1.9, "$A_2$"), (3.6, "$A_3$")): node(ax, x, 1.5, s, r=.5); leg(x)
bond(.7, 1.4); bond(2.4, 3.1); box(ax, 2.75, .45, 2.5, .5, "CNOT", PALE, BLUE, 7.5); [line(ax, [x, x], [.2, -.2]) for x in (1.9, 3.6)]; arrow(ax, (4.5, 1.3), (5.3, 1.3))
node(ax, 6.1, 1.5, "$A_1$", r=.5); leg(6.1); bond(6.6, 7.2); box(ax, 8.3, 1.5, 2.2, 1.0, r"$\Theta$", SAND, "#a8741a", 11); leg(7.7, 1.4); leg(8.9, 1.4); arrow(ax, (9.8, 1.3), (10.9, 1.3)); T(ax, 10.35, 1.8, "SVD", fs=7.5)
for x, s, c, e in ((11.7, "$A_1$", LILAC, VIOLET), (13.4, "$U$", LILAC, VIOLET), (15.0, "$s$", MINT, GREEN), (16.6, "$V$", LILAC, VIOLET)): node(ax, x, 1.5, s, c, e, .5)
bond(12.2, 12.9); bond(13.9, 14.5); bond(15.5, 16.1); leg(11.7); leg(13.4); leg(16.6); T(ax, 15, 2.55, "$s=(0.8,\\ 0.6)$", GREEN, 8.5); arrow(ax, (17.5, 1.3), (18.5, 1.3)); T(ax, 18, 1.8, "cut", fs=7.5)
for x, s in ((19.3, "$A_1$"), (21, "$A_2'$"), (22.7, "$A_3'$")): node(ax, x, 1.5, s, r=.5); leg(x)
bond(19.8, 20.5); bond(21.5, 22.2, .9); T(ax, 21.85, 2.55, r"$\chi=1$", VIOLET, 8.5)
for x, s in ((1.9, "1. gate"), (7.5, "2. merge"), (14.2, "3. split"), (21, "4. truncate")): T(ax, x, -1.15, s, "0.35", 8.5)
save_figure(fig, "ex-mps-steps")

# --- free fermions
names = {0: "0", 1: "1", .5: r"$\frac{1}{2}$", .866: r"$\frac{\sqrt{3}}{2}$", .433: r"$\frac{\sqrt{3}}{4}$", .75: r"$\frac{3}{4}$", .25: r"$\frac{1}{4}$"}
def turn(g, k, l, t): R = np.eye(6); R[k, k] = R[l, l] = np.cos(t); R[k, l], R[l, k] = np.sin(t), -np.sin(t); return R @ g @ R.T
g0 = np.zeros((6, 6)); g0[0, 1] = g0[2, 3] = g0[4, 5] = 1; g0 -= g0.T; g1 = turn(g0, 1, 2, np.pi/3); g2 = turn(g1, 3, 4, np.pi/3); g3 = turn(g2, 2, 3, np.pi/2)
fig, ax = canvas(6.6, (-1.1, 24.2), (-1.9, 7.4))
for k, g in enumerate((g1, g2, g3)):
    x = k*8.6
    for i in range(6):
        T(ax, x-.45, 5.5-i, rf"$\gamma_{i+1}$", "0.35", 7); T(ax, x+.5+i, 6.35, rf"$\gamma_{i+1}$", "0.35", 7)
        for j in range(6):
            v = round(g[i, j], 3) + 0.0; marked = (i, j) in ((0, 1), (2, 3), (4, 5), (1, 2), (3, 4)); ax.add_patch(Rectangle((x+j, 5-i), 1, 1, fc=PALE if v > 0 else PINK if v < 0 else "white", ec="0.75", lw=.5, zorder=2)); T(ax, x+.5+j, 5.5-i, ("$-$" if v < 0 else "") + names[abs(v)], "0.75" if v == 0 else "k", 6.5)
            if marked: ax.add_patch(Rectangle((x+j+.04, 5.04-i), .92, .92, fc="none", ec=GREEN if (i, j) in ((1, 2), (3, 4)) else VIOLET, lw=1.3, zorder=4))
    T(ax, x+3, -.6, ["after $R_{ZZ}$ on 1, 2", "after $R_{ZZ}$ on 2, 3", "after $R_X$ on 2"][k], fs=8); T(ax, x+3, -1.35, [r"rotates $\gamma_2,\gamma_3$", r"rotates $\gamma_4,\gamma_5$", r"rotates $\gamma_3,\gamma_4$"][k], VIOLET, 7.5)
    if k < 2: arrow(ax, (x+6.3, 3), (x+7.6, 3), VIOLET)
save_figure(fig, "ex-fermions")

# --- Pauli propagation
fig, ax = canvas(6.6, (-.9, 22.4), (-1.3, 4.0)); I_ = r"\mathbb{1}"
def word(x, y, s, fc=LILAC, ec=VIOLET): box(ax, x, y, 2.0, .85, s, fc, ec, 8.5)
word(20.9, 1.5, "$ZZZ$"); word(17.2, 1.5, "$XXX$")
top, low = ["$XXX$", f"$XX{I_}$", f"$X{I_}{I_}$", f"$Z{I_}{I_}$"], ["$-YXX$", f"$-YX{I_}$", f"$-Y{I_}{I_}$", f"$Y{I_}{I_}$"]; xs = [13.4, 10.0, 6.6, 3.2]
for x, a, b in zip(xs, top, low): last = x == 3.2; word(x, 2.6, a, MINT if last else LILAC, GREEN if last else VIOLET); word(x, .4, b, "0.93" if last else LILAC, "0.6" if last else VIOLET)
arrow(ax, (19.9, 1.5), (18.2, 1.5)); arrow(ax, (16.2, 1.7), (14.4, 2.5), RED); arrow(ax, (16.2, 1.3), (14.4, .5), RED); T(ax, 15.15, 2.8, S2, RED, 8.5); T(ax, 15.15, .2, S2, RED, 8.5)
for x in xs[:-1]: [arrow(ax, (x-1, y), (x-2.4, y)) for y in (2.6, .4)]
for x, s in ((19.05, "$H_1H_2H_3$"), (15.3, "$T_1$"), (11.7, "CNOT$_{23}$"), (8.3, "CNOT$_{12}$"), (4.9, "$H_1$")): T(ax, x, 3.6, s, VIOLET, 8.5)
arrow(ax, (2.2, 2.6), (1.1, 2.6), GREEN); arrow(ax, (2.2, .4), (1.1, .4), "0.6"); T(ax, .4, 2.6, S2, GREEN, 11); T(ax, .4, .4, "0", "0.5", 10); T(ax, .6, -.8, r"value in $|000\rangle$", "0.35", 7.5); T(ax, 20.9, -.8, "observable", "0.35", 7.5); arrow(ax, (19, -.8), (3.2, -.8), "0.6"); save_figure(fig, "ex-pauli")

# --- Simon's algorithm
fig, ax = canvas(6.4, (-.3, 19.6), (-1.1, 6.0)); shade = [(PALE, BLUE), (PINK, RED), (MINT, GREEN), (SAND, "#a8741a")]; f = [0, 1, 2, 3, 2, 3, 0, 1]
for x in range(8): cx, cy = .9 + 1.9*(x % 4), 4.2 - 2.4*(x // 4); box(ax, cx, cy, 1.5, .9, LABELS[x], *shade[f[x]]); T(ax, cx, cy-.8, f"$f={'abcd'[f[x]]}$", shade[f[x]][1], 8)
T(ax, 3.75, 5.6, "inputs with equal colour have equal $f$", fs=8); T(ax, 3.75, -.6, "partner of $x$ is $x\\oplus110$", fs=8)
arrow(ax, (8.2, 2.6), (10.6, 2.6), VIOLET); T(ax, 9.4, 3.15, "$H_1H_2H_3$", VIOLET, 8.5); T(ax, 9.4, 2.1, "measure", VIOLET, 8)
for y in range(8): ok = bin(y & 6).count("1") % 2 == 0; cx, cy = 11.9 + 1.9*(y % 4), 4.2 - 2.4*(y // 4); box(ax, cx, cy, 1.5, .9, LABELS[y], LILAC if ok else "white", VIOLET if ok else "0.8", c="k" if ok else "0.75"); T(ax, cx, cy-.8, "25%" if ok else "0", VIOLET if ok else "0.75", 8)
T(ax, 14.75, 5.6, "outcomes $y$: only those with $y_1=y_2$", fs=8); save_figure(fig, "ex-simon")
