import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PASTEL = {
    "blue": "#9DC3E6", "blue_edge": "#2E75B6",
    "green": "#A9D18E", "green_edge": "#548235",
    "red": "#F4B8B0", "red_edge": "#C00000",
    "gray": "#D9D9D9", "gray_edge": "#7F7F7F",
    "teal": "#A9D6D5", "teal_edge": "#2F7E7B",
    "violet": "#C9B8D9", "violet_edge": "#7030A0",
    "gold": "#FFE599", "gold_edge": "#BF8F00",
}

CATEGORICAL = ["blue", "green", "teal", "gold", "violet", "red", "gray"]

TITLE_SIZE = 12
LABEL_SIZE = 11
TICK_SIZE = 9.5
ANNOT_SIZE = 8

RC = {
    "font.family": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
    "font.size": 10,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": LABEL_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": 9,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.6,
    "axes.edgecolor": "#4D4D4D",
    "axes.labelcolor": "#272727",
    "xtick.color": "#4D4D4D",
    "ytick.color": "#4D4D4D",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
}


def apply_style():
    plt.rcParams.update(RC)


def color(i):
    return PASTEL[CATEGORICAL[i % len(CATEGORICAL)]]


def edge(i):
    name = CATEGORICAL[i % len(CATEGORICAL)]
    return PASTEL.get(name + "_edge", "#4D4D4D")


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def bar_labels(ax, bars, fmt="{:.2f}", fontsize=ANNOT_SIZE, pad=0.015):
    ymax = ax.get_ylim()[1]
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + pad * ymax, fmt.format(h),
                ha="center", va="bottom", fontsize=fontsize, color="#272727")


def hbar_labels(ax, bars, fmt="{:.2f}", fontsize=ANNOT_SIZE, pad=0.015):
    span = abs(ax.get_xlim()[1]) + abs(ax.get_xlim()[0]) + 1e-9
    for b in bars:
        w = b.get_width()
        if w >= 0:
            ax.text(w + pad * span, b.get_y() + b.get_height() / 2, fmt.format(w),
                    ha="left", va="center", fontsize=fontsize, color="#272727")
        else:
            ax.text(w - pad * span, b.get_y() + b.get_height() / 2, fmt.format(w),
                    ha="right", va="center", fontsize=fontsize, color="#272727")


def set_ylim_bars(ax, values, stds=None, headroom=0.2, ceiling=None):
    v = np.asarray(values, dtype=float)
    s = np.asarray(stds, dtype=float) if stds is not None else np.zeros_like(v)
    hi = float(np.nanmax(v + s)) if len(v) else 0.0
    hi = hi * (1 + headroom)
    if ceiling is not None:
        hi = min(hi, ceiling)
    ax.set_ylim(0, max(hi, 1e-6))


def set_xlim_hbars(ax, values, pad=0.2):
    v = np.asarray(values, dtype=float)
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    span = (hi - lo) or 1.0
    ax.set_xlim(lo - pad * span, hi + pad * span)


def save(fig, path, dpi=300):
    fig.savefig(path + ".png", dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(path + ".pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
