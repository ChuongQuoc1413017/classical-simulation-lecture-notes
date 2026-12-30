"""Draws the explanatory diagrams of the notes (the experiment plots come from the numbered scripts)."""
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, Ellipse
from common import *

PALE, PINK, MINT, LILAC, SAND = "#dbe6f4", "#f6dfdc", "#dcefe3", "#e7dff0", "#f7efdc"

def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off"); return fig, ax
def T(ax, x, y, s, c="k", fs=9, **k): ax.text(x, y, s, color=c, fontsize=fs, ha=k.pop("ha", "center"), va=k.pop("va", "center"), zorder=6, **k)
def box(ax, x, y, w, h, s="", fc=PALE, ec=BLUE, fs=9): ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=fc, ec=ec, lw=.9, zorder=3)); T(ax, x, y, s, fs=fs)
def arrow(ax, a, b, c="k", rad=0, lw=1.1): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=10, connectionstyle=f"arc3,rad={rad}"), zorder=2)
def line(ax, xs, ys, c="k", lw=1, **k): ax.plot(xs, ys, color=c, lw=lw, zorder=k.pop("zorder", 1), **k)

# --- two pictures of the same circuit
fig, ax = canvas(5.6, 1.9, (-1.3, 12), (-1.5, 3.1))
for y in (2, 1, 0): line(ax, [0, 9.6], [y, y])
for x, y in ((1.2, 1.5), (3.4, .5), (5.6, 1.5), (7.8, .5)): box(ax, x, y, 1.2, 1.7, "", LILAC, VIOLET)
T(ax, -.75, 1, r"$|000\rangle$"); T(ax, 10.6, 1, r"measure $O$")
arrow(ax, (1.0, -.65), (8.6, -.65), BLUE); T(ax, 4.8, -1.1, r"Schr$\ddot{\mathrm{o}}$dinger picture: the state moves forward", BLUE, 8.5)
arrow(ax, (8.6, 2.75), (1.0, 2.75), RED); T(ax, 4.8, 3.05, "Heisenberg picture: the observable moves backward", RED, 8.5)
save_figure(fig, "two-pictures")

# --- applying a gate = contracting legs
fig, ax = canvas(5.4, 1.6, (-.4, 12.4), (-.2, 3.4))
ax.add_patch(FancyBboxPatch((0, .3), 1.0, 2.6, boxstyle="round,pad=0,rounding_size=.1", fc=PALE, ec=BLUE)); T(ax, .5, 1.6, r"$\psi$", fs=12)
for y in (2.5, 1.6, .7): line(ax, [1, 3.4 if y != 1.6 else 1.7], [y, y])
box(ax, 2.2, 1.6, .9, .8, "$U$", LILAC, VIOLET); line(ax, [2.65, 3.4], [1.6, 1.6]); T(ax, 4.2, 1.6, "$=$", fs=12)
ax.add_patch(FancyBboxPatch((5, .3), 1.0, 2.6, boxstyle="round,pad=0,rounding_size=.1", fc=PALE, ec=BLUE)); T(ax, 5.5, 1.6, r"$\psi'$", fs=12)
for y, s in ((2.5, "$b_1$"), (1.6, "$b_2$"), (.7, "$b_3$")): line(ax, [6, 6.9], [y, y]); T(ax, 7.2, y, s)
T(ax, 10.1, 1.9, r"$\psi'_{b_1b_2b_3}=\sum_{a}U_{b_2a}\,\psi_{b_1ab_3}$", fs=9.5); save_figure(fig, "gate-contraction")

# --- MPS
fig, ax = canvas(6.2, 1.5, (-.3, 15.6), (-.5, 3.1))
ax.add_patch(FancyBboxPatch((0, 1.3), 5.2, .9, boxstyle="round,pad=0,rounding_size=.1", fc=PALE, ec=BLUE)); T(ax, 2.6, 1.75, r"$\psi$:  $2^n$ numbers")
for x in np.linspace(.5, 4.7, 5): line(ax, [x, x], [.6, 1.3])
arrow(ax, (5.7, 1.75), (7.3, 1.75)); T(ax, 6.5, 2.2, "SVD", fs=8)
for i, x in enumerate(np.linspace(8, 14.8, 5)):
    ax.add_patch(Circle((x, 1.75), .48, fc=LILAC, ec=VIOLET, zorder=3)); T(ax, x, 1.75, f"$A_{i+1}$"); line(ax, [x, x], [.6, 1.27])
    if i < 4: line(ax, [x+.48, x+1.22], [1.75, 1.75], VIOLET, 2); T(ax, x+.85, 2.12, r"$\chi$", VIOLET, 8)
T(ax, 11.4, .1, r"about $2n\chi^2$ numbers", fs=8.5); T(ax, 11.4, 2.85, "the bonds carry the entanglement", VIOLET, 8.5); save_figure(fig, "mps")

# --- trajectories
fig, ax = canvas(4.6, 1.9, (-.9, 9.6), (-.3, 4.1)); rng = np.random.default_rng(4)
for k in range(7):
    ys = [2]
    for x in range(6): ys.append(np.clip(ys[-1] + rng.choice([-.6, 0, .6]), .4, 3.6))
    line(ax, np.arange(7), ys, [BLUE, VIOLET, RED, GREEN, GREY, "#c77f2a", "#5a9bd4"][k], 1.1)
ax.plot(0, 2, "o", color="k", ms=5, zorder=5); T(ax, -.5, 2, r"$|\psi\rangle$"); ax.add_patch(Ellipse((6.4, 2), .7, 3.6, fc="none", ec="k", lw=.8, ls="--")); T(ax, 8.2, 2, "average\n$\\rightarrow\\rho$"); T(ax, 3, -.1, "each line: one random history of pure states", fs=8)
save_figure(fig, "trajectories")

# --- four families that meet in the simplest circuits
fig, ax = canvas(5.6, 3.8, (-8.2, 8.2), (-6.3, 4.9))
ax.add_patch(FancyBboxPatch((-8, -6.1), 16, 10.8, boxstyle="round,pad=0,rounding_size=.35", fc="#fbfaf7", ec="0.6", lw=.8))
for sx, sy, fc, ec, name, method in ((-1, 1, MINT, GREEN, "Clifford", "stabilizer"), (1, 1, PALE, BLUE, "low entanglement", "tensor network"),
                                     (-1, -1, SAND, "#a8741a", "free fermions", "matchgate"), (1, -1, PINK, RED, "noisy or shallow", "Pauli propagation")):
    ax.add_patch(Ellipse((sx*3.75, sy*2.1), 8.2, 3.9, angle=sx*sy*25, fc=fc, ec="none", alpha=.85, zorder=2))
    T(ax, sx*4.35, sy*2.45 + .38, name, ec, 9.5); T(ax, sx*4.35, sy*2.45 - .42, method, "0.35", 8)
ax.add_patch(Ellipse((0, 0), 3.3, 1.9, fc="white", ec="0.45", lw=.8, zorder=4)); T(ax, 0, 0, "product\ncircuits", fs=8.5)
T(ax, 0, -5.4, "outside: not covered by the methods of these notes, but not always hard", "0.25", 8)
save_figure(fig, "map")

# --- light cone
fig, ax = canvas(3.6, 2.0, (-.6, 9.4), (-.9, 4.4))
ax.add_patch(Polygon([(4.4, 4.0), (.4, 0), (8.4, 0)], fc=LILAC, ec="none", alpha=.7))
for d in range(4):
    for i in range(d % 2, 8, 2): ax.add_patch(Rectangle((i + .4, .15 + .95*d), 1.3, .55, fc=PALE if abs(i + 1.05 - 4.4) < 4.1 - .95*d else "white", ec=BLUE, lw=.7, zorder=3))
ax.plot(4.4, 4.0, "o", color=RED, ms=6, zorder=5); T(ax, 5.0, 4.2, "$O$", RED); T(ax, 4.4, -.55, "input qubits", fs=8); save_figure(fig, "causal-cone")

# --- complexity classes
fig, ax = canvas(4.6, 2.9, (-6.6, 7.4), (-.2, 8.6))
for w, h, fc, ec, s, y in ((12.6, 8.2, "#fbfaf7", "k", "PSPACE", 7.55), (10.6, 6.7, SAND, "#a8741a", r"P$^{\#\mathrm{P}}$", 6.05), (7.6, 5.0, LILAC, VIOLET, "BQP", 4.35), (5.0, 3.3, PALE, BLUE, "BPP", 2.65), (2.8, 1.7, MINT, GREEN, "P", .9)):
    ax.add_patch(Ellipse((0, h/2), w, h, fc=fc, ec=ec, lw=1)); T(ax, 0, y, s, ec, 9.5)
T(ax, 5.2, 8.2, "believed, not proved: all\nstrict except P and BPP", fs=7.5, c=GREY); save_figure(fig, "classes")
