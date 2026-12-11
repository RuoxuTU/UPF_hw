"""Regenerate the result figures from the per-difference-type result JSONs.

Reads (all paths relative to the repo root, results/):
  residual_signed.json, residual_abs.json, residual_flipped.json,
  residual_centered.json
  heads_signed.json, heads_abs.json, heads_flipped.json, heads_centered.json

Writes (results/figures/):
  residual_abs.png            absolute-difference residual decoding alone
                              (main result; chance line)
  residual_comparison.png     the four difference types on the residual
                              stream in one chart (appendix)
  head_heatmap_abs.png        head-output heatmaps, one per difference type
  head_heatmap_signed.png
  head_heatmap_flipped.png
  head_heatmap_centered.png

Usage:  python src/make_result_figures.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import utils as pc

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"

# file -> key holding the per-layer accuracy dict {layer: {mean,...}}
RESIDUAL_FILES = [
    ("residual_signed.json", "signed"),
    ("residual_abs.json", "abs"),
    ("residual_flipped.json", "signed"),
    ("residual_centered.json", "centered_abs"),
]
HEADS_FILES = [
    ("heads_signed.json", "heads"),
    ("heads_abs.json", "heads"),
    ("heads_flipped.json", "heads"),
    ("heads_centered.json", "heads"),
]
LINE_COLORS = [pc.BLUE, pc.ORANGE, pc.OCHRE, pc.MAGENTA]  # signed, abs, flipped, centered
LINE_LABELS = ["signed", "absolute", "order-flipped", "syntax-centered abs."]


def load_layer_means(fname, key):
    with open(RES / fname, encoding="utf-8") as f:
        d = json.load(f)
    data = d[key]
    layers = sorted(int(k) for k in data)
    return layers, [data[str(l)]["mean"] for l in layers]


def style(ax):
    ax.set_facecolor(pc.SURFACE)
    ax.grid(True, color=pc.GRID, linewidth=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(pc.BASE)
    ax.spines["bottom"].set_color(pc.BASE)
    ax.tick_params(colors=pc.INK_SEC)
    ax.xaxis.label.set_color(pc.INK_SEC)
    ax.yaxis.label.set_color(pc.INK_SEC)


def chance_line(ax, ls):
    ax.axhline(0.5, color=pc.INK_SEC, linestyle="--", linewidth=1, zorder=1)
    ax.annotate("chance (50%)", xy=(ls[0], 0.5), xytext=(4, 7),
                textcoords="offset points", color=pc.INK_SEC, fontsize=8, va="bottom")


def fig_residual_abs():
    ls, means = load_layer_means("residual_abs.json", "abs")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(ls, means, color=pc.ORANGE, linewidth=2, marker="o", markersize=3,
            label="absolute difference", zorder=3)
    chance_line(ax, ls)
    ax.set_xlabel("layer")
    ax.set_ylabel("role-pair decoding accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(list(range(0, max(ls) + 1, 4)),
                  [str(i + 1) for i in range(0, max(ls) + 1, 4)])
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    style(ax)
    fig.tight_layout()
    out = FIG / "residual_abs.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def fig_residual_comparison():
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ls0 = None
    for (fname, key), color, label in zip(RESIDUAL_FILES, LINE_COLORS, LINE_LABELS):
        ls, means = load_layer_means(fname, key)
        ls0 = ls if ls0 is None else ls0
        ax.plot(ls, means, color=color, linewidth=2, marker="o", markersize=3,
                label=label, zorder=3)
    chance_line(ax, ls0)
    ax.set_xlabel("layer")
    ax.set_ylabel("role-pair decoding accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(list(range(0, max(ls0) + 1, 4)),
                  [str(i + 1) for i in range(0, max(ls0) + 1, 4)])
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    style(ax)
    fig.tight_layout()
    out = FIG / "residual_comparison.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def fig_head_vs_residual():
    """Absolute-difference readout: per-layer best head vs same-layer
    residual stream (heads_abs.json + residual_abs.json)."""
    with open(RES / "heads_abs.json", encoding="utf-8") as f:
        heads = json.load(f)["heads"]  # {"l,h": {mean,...}}
    with open(RES / "residual_abs.json", encoding="utf-8") as f:
        resid = json.load(f)["abs"]  # {layer: {mean,...}}
    ls = sorted({int(k.split(",")[0]) for k in heads})
    ls = [l for l in ls if str(l) in resid]
    best = [max(v["mean"] for k, v in heads.items()
                if int(k.split(",")[0]) == l) for l in ls]
    res = [resid[str(l)]["mean"] for l in ls]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axhline(0.5, color=pc.INK_SEC, linestyle="--", linewidth=1, zorder=1)
    ax.plot(ls, best, color=pc.ORANGE, linewidth=2, marker="o", markersize=3,
            label="best head (128-d)", zorder=3)
    ax.plot(ls, res, color=pc.BLUE, linewidth=2, marker="o", markersize=3,
            label="same-layer residual (1536-d)", zorder=3)
    ax.set_xlabel("layer")
    ax.set_ylabel("decoding accuracy (absolute difference)")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(list(range(0, max(ls) + 1, 4)),
                  [str(i + 1) for i in range(0, max(ls) + 1, 4)])
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    style(ax)
    fig.tight_layout()
    out = FIG / "head_vs_residual.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def head_heatmap(fname, key, outname):
    with open(RES / fname, encoding="utf-8") as f:
        d = json.load(f)
    heads = d[key]  # {"l,h": {mean,...}}
    ls = sorted({int(k.split(",")[0]) for k in heads})
    n_heads = max(int(k.split(",")[1]) for k in heads) + 1
    mat = np.full((n_heads, len(ls)), np.nan)
    for k, v in heads.items():
        l, h = k.split(",")
        mat[int(h), ls.index(int(l))] = v["mean"]
    cmap = LinearSegmentedColormap.from_list("blue_ramp", pc.BLUE_STEPS)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0.5, vmax=1.0,
                   interpolation="nearest")
    ax.set_xticks(range(len(ls)))
    ax.set_xticklabels([str(l + 1) for l in ls])
    ax.set_xlabel("layer")
    ax.set_yticks(range(n_heads))
    ax.set_yticklabels([str(h + 1) for h in range(n_heads)])
    ax.set_ylabel("attention head")
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("role-pair decoding accuracy", color=pc.INK_SEC, fontsize=8)
    cbar.ax.tick_params(colors=pc.INK_SEC, labelsize=8)
    cbar.outline.set_edgecolor(pc.BASE)
    fig.text(0.99, 0.01, "lightest = chance (50%)", color=pc.INK_SEC, fontsize=7, ha="right")
    fig.tight_layout()
    out = FIG / outname
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["system-ui", "-apple-system", "Segoe UI", "DejaVu Sans"],
        "text.color": pc.INK, "axes.edgecolor": pc.BASE,
        "axes.labelcolor": pc.INK_SEC, "xtick.color": pc.INK_SEC,
        "ytick.color": pc.INK_SEC, "axes.grid": True, "grid.color": pc.GRID,
        "grid.linewidth": 0.8, "figure.facecolor": pc.SURFACE,
        "axes.facecolor": pc.SURFACE, "savefig.facecolor": pc.SURFACE,
    })
    fig_residual_abs()
    fig_residual_comparison()
    for (fname, key), outname in zip(
            HEADS_FILES,
            ["head_heatmap_signed.png", "head_heatmap_abs.png",
             "head_heatmap_flipped.png", "head_heatmap_centered.png"]):
        head_heatmap(fname, key, outname)
    fig_head_vs_residual()


if __name__ == "__main__":
    main()
