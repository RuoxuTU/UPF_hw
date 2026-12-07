"""H1: global sentence representations are dominated by syntax, not roles.

For each group (quadruple), per layer, we compute the cosine similarity of
the sentence-final (period) residual representation between:
    cos(A1, A2): swapped roles, same syntax   (active vs active)
    cos(A1, P1): same roles, different syntax (active vs passive)
    cos(A1, P2): swapped roles, different syntax, same lexical overlap
                 structure as (A1, P1) - control for "by/is" surface cues

Method follows Denning et al. (exp. 1):
  - unit-wise z-scoring with COCA-corpus statistics (rogue-dimension control);
  - Fisher z-transform (atanh) of cosine similarities;
  - Wilcoxon signed-rank tests per layer, Bonferroni-corrected across layers;
  - 5000-sample bootstrap CIs for the direction of each difference.

H1 predicts cos(A1, A2) > cos(A1, P1) in most layers. The control comparison
asks whether cos(A1, P1) > cos(A1, P2) (weak role sensitivity once syntax
difference and lexical overlap are matched).

Usage:  python src/analysis_h1.py
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA = ROOT / "data" / "stimuli.json"
DEFAULT_REPS = ROOT / "data" / "representations.npz"
DEFAULT_STATS = ROOT / "data" / "unit_stats.npz"
DEFAULT_OUT = ROOT / "results" / "h1_results.json"
DEFAULT_FIG = ROOT / "results" / "figures" / "h1_similarity.png"

N_BOOT = 5000
# palette (dataviz reference, light surface)
INK, INK_SEC, GRID, BASE, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894"]  # slots 1-3
LABELS = {
    "A1A2": "swapped roles, same syntax (A1-A2)",
    "A1P1": "same roles, diff. syntax (A1-P1)",
    "A1P2": "swapped roles, diff. syntax (A1-P2)",
}


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--reps", default=str(DEFAULT_REPS))
    ap.add_argument("--unit-stats", default=str(DEFAULT_STATS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--fig", default=str(DEFAULT_FIG))
    args = ap.parse_args()

    rng = np.random.default_rng(0)

    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    reps = np.load(args.reps)
    statsf = np.load(args.unit_stats)

    resid = reps["resid"]  # [480, 28, 1536]
    texts = reps["sentence_texts"]
    kinds = reps["sentence_kinds"]
    n_layers = resid.shape[1]
    mean_, sd_ = statsf["residual_mean"], statsf["residual_sd"]

    # map group -> sentence indices per kind (skip groups absent from a
    # partial extraction, e.g. pilots)
    idx, group_ids = {}, []
    for g in data["groups"]:
        try:
            m = {s["kind"]: list(texts).index(s["text"]) for s in g["sentences"]}
        except ValueError:
            continue
        idx[g["group_id"]] = m
        group_ids.append(g["group_id"])
    n_groups = len(group_ids)

    # z-score with corpus stats
    z = (resid - mean_[None]) / sd_[None]  # [480, 28, 1536]

    # per group per layer: three cosines -> Fisher z
    keys = ["A1A2", "A1P1", "A1P2"]
    sim = {k: np.empty((n_groups, n_layers)) for k in keys}
    for row, gid in enumerate(group_ids):
        m = idx[gid]
        a1 = m["A1"]
        for l in range(n_layers):
            sim["A1A2"][row, l] = cosine(z[a1, l], z[m["A2"], l])
            sim["A1P1"][row, l] = cosine(z[a1, l], z[m["P1"], l])
            sim["A1P2"][row, l] = cosine(z[a1, l], z[m["P2"], l])
    for k in keys:
        sim[k] = np.arctanh(np.clip(sim[k], -1 + 1e-9, 1 - 1e-9))

    results = {"metadata": {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(statsf["model"]),
        "n_groups": n_groups, "n_layers": n_layers,
        "normalization": "COCA corpus unit z-scoring (Denning et al.)",
        "transform": "Fisher z (atanh) of cosine similarity",
        "tests": "Wilcoxon signed-rank per layer, Bonferroni across layers; "
                 "5000-sample bootstrap direction CIs",
        "comparisons": {"syntax_vs_roles": "A1A2 vs A1P1",
                        "control_role_sensitivity": "A1P1 vs A1P2"},
    }, "comparisons": {}}

    for name, (k1, k2) in {
        "syntax_vs_roles": ("A1A2", "A1P1"),
        "control_role_sensitivity": ("A1P1", "A1P2"),
    }.items():
        comp = {"layers": {}}
        for l in range(n_layers):
            d = sim[k1][:, l] - sim[k2][:, l]
            w, p = stats.wilcoxon(d, alternative="greater")
            # bootstrap: probability the mean difference is positive
            boot = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
            p_dir = float((boot > 0).mean())
            comp["layers"][str(l)] = {
                "mean_" + k1: float(sim[k1][:, l].mean()),
                "mean_" + k2: float(sim[k2][:, l].mean()),
                "wilcoxon_W": float(w),
                "p_greater": float(p),
                "p_bonferroni": min(1.0, float(p) * n_layers),
                "bootstrap_p_dir_positive": p_dir,
            }
        results["comparisons"][name] = comp

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # --- console summary (last layer + first sig layer) ---------------------
    print(f"H1 summary (n={n_groups} groups, Bonferroni across {n_layers} layers)")
    print(f"{'layer':>5} {'A1-A2':>8} {'A1-P1':>8} {'A1-P2':>8} "
          f"{'p(A2>P1)':>10} {'p(P1>P2)':>10}")
    c1 = results["comparisons"]["syntax_vs_roles"]["layers"]
    c2 = results["comparisons"]["control_role_sensitivity"]["layers"]
    for l in range(n_layers):
        print(f"{l:>5} {sim['A1A2'][:, l].mean():>8.3f} {sim['A1P1'][:, l].mean():>8.3f} "
              f"{sim['A1P2'][:, l].mean():>8.3f} {c1[str(l)]['p_bonferroni']:>10.2e} "
              f"{c2[str(l)]['p_bonferroni']:>10.2e}")

    make_figure(sim, results, args.fig)


def make_figure(sim, results, figpath):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["system-ui", "-apple-system", "Segoe UI", "DejaVu Sans"],
        "text.color": INK, "axes.edgecolor": BASE, "axes.labelcolor": INK_SEC,
        "xtick.color": INK_SEC, "ytick.color": INK_SEC,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    })
    n_layers = sim["A1A2"].shape[1]
    ls = list(range(n_layers))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, k in enumerate(["A1A2", "A1P1", "A1P2"]):
        m = sim[k].mean(axis=0)
        sem = sim[k].std(axis=0, ddof=1) / np.sqrt(sim[k].shape[0])
        ax.plot(ls, m, color=SERIES[i], linewidth=2, label=LABELS[k], zorder=3)
        ax.fill_between(ls, m - sem, m + sem, color=SERIES[i], alpha=0.12,
                        linewidth=0, zorder=2)
    ax.set_xlabel("layer")
    ax.set_ylabel("cosine similarity (Fisher z, mean ± SEM)")
    ax.set_xticks(list(range(0, n_layers, 4)))
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    Path(figpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figpath, dpi=200)
    plt.close(fig)
    print(f"Wrote figure to {figpath}")


if __name__ == "__main__":
    main()
