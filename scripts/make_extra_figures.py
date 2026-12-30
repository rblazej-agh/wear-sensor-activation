import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from harpipe.figstyle import PASTEL, apply_style, bar_labels, color, edge, save, set_ylim_bars, style_ax

apply_style()

RESULTS = os.environ.get("HARPIPE_RESULTS", "results")
OUT = os.path.join(RESULTS, "figures_pub", "extra")
os.makedirs(OUT, exist_ok=True)

cache = sorted(glob.glob("cache/windows_wear_*.npz"))
meta_file = None
for c in cache:
    m = c.replace(".npz", ".json")
    if os.path.exists(m):
        meta = json.load(open(m))
        if meta["rate_hz"] == 50 and len(meta["channels"]) == 6:
            meta_file = m
            z = np.load(c)
            break
meta = json.load(open(meta_file))
X, y, subjects = z["X"], z["y"], z["subjects"]
labels = meta["label_map"]
label_names = [labels[i] for i in sorted(labels)]
print("cache:", meta_file, X.shape, "labels:", len(label_names))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))
counts = np.bincount(y, minlength=len(label_names))
ax = axes[0]
bars = ax.bar(np.arange(len(label_names)), counts, color=PASTEL["blue"], edgecolor=PASTEL["blue_edge"], linewidth=0.8)
ax.set_xticks(np.arange(len(label_names)))
ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("windows (4 s, 1 s stride, 50 Hz, ra+rl)")
ax.set_title(f"WEAR class distribution ({len(label_names)} activities, {len(meta['subjects'])} subjects)")
style_ax(ax)
set_ylim_bars(ax, counts, headroom=0.15)

ax = axes[1]
order = sorted(range(len(meta["subjects"])), key=lambda i: int(meta["subjects"][i].split("_")[1]))
per_subj = np.bincount(subjects, minlength=len(meta["subjects"]))[order]
labels_s = [meta["subjects"][i].replace("sbj_", "s") for i in order]
SECOND_SESSION = {"sbj_18", "sbj_19"}   # second recordings of sbj_0 and sbj_14
UNSEEN = {"sbj_20", "sbj_21", "sbj_22", "sbj_23"}  # genuinely unseen participants


def subj_color(name):
    if name in UNSEEN:
        return PASTEL["red"], PASTEL["red_edge"]
    if name in SECOND_SESSION:
        return PASTEL["gold"], PASTEL["gold_edge"]
    return PASTEL["teal"], PASTEL["teal_edge"]


bar_colors, bar_edges = zip(*[subj_color(meta["subjects"][i]) for i in order])
bars = ax.bar(labels_s, per_subj, color=list(bar_colors), edgecolor=list(bar_edges), linewidth=0.8)
ax.set_ylabel("windows per subject")
ax.set_title("Per-subject recording volume")
ax.tick_params(axis="x", labelsize=7)
from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(fc=PASTEL["teal"], ec=PASTEL["teal_edge"], label="LOSO subjects (s0-s17)"),
    Patch(fc=PASTEL["gold"], ec=PASTEL["gold_edge"], label="second session (s18, s19)"),
    Patch(fc=PASTEL["red"], ec=PASTEL["red_edge"], label="unseen held-out (s20-s23)"),
], fontsize=8, loc="upper right", frameon=False)
style_ax(ax)
set_ylim_bars(ax, per_subj, headroom=0.15)
fig.tight_layout(pad=2, w_pad=2.5)
save(fig, os.path.join(OUT, "dataset_overview"))

fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.4))
rng = np.random.RandomState(0)
picks = [("jogging", 0), ("lunges", 0), ("push-ups", 0), ("sit-ups", 0)]
seen = set()
for ax, (act, _) in zip(axes.ravel(), picks):
    li = label_names.index(act)
    idx = np.flatnonzero(y == li)
    w = idx[rng.randint(len(idx))]
    t = np.arange(X.shape[2]) / 50.0
    ax.plot(t, X[w, 0], lw=0.8, color=PASTEL["blue_edge"], label="right wrist x")
    ax.plot(t, X[w, 3], lw=0.8, color=PASTEL["green_edge"], label="right leg x")
    ax.set_title(act, fontsize=10)
    ax.set_xlabel("s")
    style_ax(ax)
axes[0, 0].set_ylabel("accel (g)")
axes[1, 0].set_ylabel("accel (g)")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Example 4 s windows @ 50 Hz (ra+rl channels shown: x-axis of wrist and leg)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94), pad=2, h_pad=2.2, w_pad=2.2)
save(fig, os.path.join(OUT, "dataset_windows"))

ARCHS = [
    ("TinierHAR (edge)", [("input (B, C, T)", "in"), ("GRU h=32", ""), ("Dropout 0.1", ""), ("Linear → 18 logits", "out")]),
    ("TinyHAR (edge)", [("input (B, C, T)", "in"), ("Conv1d C→32 k=5 + BN + ReLU", ""), ("GRU h=64", ""), ("cat[last, mean] → 128", ""), ("Dropout → Linear → 18", "out")]),
    ("CNN", [("input (B, C, T)", "in"), ("Conv1d 32 k=5 s=2 + BN + ReLU", ""), ("Conv1d 64 k=5 s=2 + BN + ReLU", ""), ("Conv1d 128 k=5 s=2 + BN + ReLU", ""), ("global avg pool → Linear → 18", "out")]),
    ("LSTM", [("input (B, C, T)", "in"), ("LSTM h=64, 2 layers, dropout", ""), ("last hidden → Dropout", ""), ("Linear → 18 logits", "out")]),
    ("Transformer", [("input (B, C, T)", "in"), ("patch conv p=8 → d=64 + pos emb", ""), ("TransformerEncoder ×2 (h=4, ff=128)", ""), ("mean pool → Dropout → Linear → 18", "out")]),
    ("DeepConvLSTM (whar)", [("input (B, C, T)", "in"), ("4× Conv1d blocks (32→128)", ""), ("LSTM h=128", ""), ("Linear → 18 logits", "out")]),
    ("LITEWAY (whar)", [("input (B, C, T)", "in"), ("4× depthwise-separable Conv blocks (highway)", ""), ("attention pooling", ""), ("Linear → 18 logits", "out")]),
]

MOMENT_ARCH = ("MOMENT-1 (foundation)", [("input (B, C, T)", "in"), ("patchify p=8, d_model", ""), ("Transformer encoder blocks (pretrained)", ""), ("classification head (finetuned) → 18", "out")])


def draw_arch(ax, title, blocks):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    n = len(blocks)
    ys = np.linspace(8.6, 0.9, n)
    for (label, kind), y in zip(blocks, ys):
        fc = PASTEL["gray"] if kind == "in" else (PASTEL["gold"] if kind == "out" else PASTEL["blue"])
        ec = PASTEL["gray_edge"] if kind == "in" else (PASTEL["gold_edge"] if kind == "out" else PASTEL["blue_edge"])
        box = FancyBboxPatch((1.0, y - 0.42), 8.0, 0.84, boxstyle="round,pad=0.06",
                             facecolor=fc, edgecolor=ec, lw=1.2)
        ax.add_patch(box)
        ax.text(5.0, y, label, ha="center", va="center", fontsize=7.2)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        ax.add_patch(FancyArrowPatch((5.0, y0 - 0.48), (5.0, y1 + 0.48), arrowstyle="-|>", mutation_scale=11, color="#4D4D4D", lw=1.1))
    ax.text(5, 9.6, title, ha="center", fontsize=9.5, fontweight="bold")


n = len(ARCHS)
row1, row2 = 4, n - 4
fig = plt.figure(figsize=(13.5, 7.6))
gs = fig.add_gridspec(2, 8)
for i in range(row1):
    ax = fig.add_subplot(gs[0, i * 2:i * 2 + 2])
    draw_arch(ax, *ARCHS[i])
offset = (8 - row2 * 2) // 2
for j in range(row2):
    ax = fig.add_subplot(gs[1, offset + j * 2:offset + j * 2 + 2])
    draw_arch(ax, *ARCHS[row1 + j])
fig.suptitle("Model architectures used (input: (batch, channels, window), output: 18-class logits)", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.94), pad=2, h_pad=3, w_pad=2)
save(fig, os.path.join(OUT, "architectures"))

# MOMENT-1 architecture panel, shown only in the supplement
fig, ax = plt.subplots(figsize=(4.6, 4.2))
draw_arch(ax, *MOMENT_ARCH)
fig.tight_layout(pad=2)
save(fig, os.path.join(OUT, "moment_architecture"))

print("extra figures:", sorted(os.listdir(OUT)))
