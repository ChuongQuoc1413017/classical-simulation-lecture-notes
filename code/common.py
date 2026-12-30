"""Shared helpers: paths, plot style, and result export."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"
VIOLET, BLUE, RED, GREEN, GREY = "#53257F", "#1f4e8c", "#b03a2e", "#2e7d4f", "0.55"
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
                     "axes.formatter.use_mathtext": True, "font.size": 10, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.unicode_minus": False})


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None})
    plt.close(fig)


def save_results(name, **values):
    """Store the numbers quoted in the notes, so text and code cannot drift apart."""
    (RESULTS / f"{name}.json").write_text(json.dumps(values, indent=2, default=lambda a: a.tolist()) + "\n")
