"""H2 & H3: thematic-role decoding from sentence-final representations.

Task: classify whether a sentence PAIR shares its agent/patient assignment
(same roles, label 1) or has them swapped (label 0). Per group (quadruple)
the four pairs are:
    same roles:  (A1, P1), (A2, P2)   - one active + one passive
    swapped:     (A1, P2), (P1, A2)   - one active + one passive
so a probe cannot cheat on active/passive surface markers ("is"/"by").

Features (following Denning et al.): the signed difference of the two
sentences' sentence-final representations, unit-z-scored with COCA corpus
statistics. Representations: the residual stream (1536-d, all layers) and
each attention head output (128-d, 12 heads x 28 layers, o_proj input).

Cross-validation: 25 corner-block folds = 5 name-pair blocks x 5 verb
blocks; each fold tests the ~5 groups whose name pair AND verb block were
both unseen in training (novel names AND novel verbs, never the paper's
weaker structure-only hold-out).

H2: logistic regression (L2) classifies above chance (50%) from residual
    stream / head outputs; one-sample t-tests over folds, Bonferroni.
H3: the best single head (128-d) vs. the same-layer residual stream
    (1536-d): paired Wilcoxon over folds (local extraction vs global
    dilution). RBF SVM and absolute-difference features as robustness.

Usage:  python src/analysis_h2h3.py
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA = ROOT / "data" / "stimuli.json"
DEFAULT_REPS = ROOT / "data" / "representations.npz"
DEFAULT_STATS = ROOT / "data" / "unit_stats.npz"
DEFAULT_OUT = ROOT / "results" / "h2h3_results.json"
DEFAULT_FIGDIR = ROOT / "results" / "figures"

C = 1.0
N_VERB_BLOCKS = 5
# palette (dataviz reference, light surface)
INK, INK_SEC, GRID, BASE, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES_RESID, SERIES_HEAD, SERIES_RBF = "#257de0", "#f47230", "#00b894"
BLUE_STEPS = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
              "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
              "#0e3d7e"]


def fit_logreg(Xtr, ytr, Xte, yte, seed=0):
    scaler = StandardScaler()
    Ztr = scaler.fit_transform(Xtr)
    Zte = scaler.transform(Xte)
    clf = LogisticRegression(solver="lbfgs", C=C, max_iter=2000, tol=1e-4,
                             random_state=seed)
    clf.fit(Ztr, ytr)
    return float(np.mean(clf.predict(Zte) == yte))


def fit_rbf(Xtr, ytr, Xte, yte, seed=0):
    scaler = StandardScaler()
    Ztr = scaler.fit_transform(Xtr)
    Zte = scaler.transform(Xte)
    clf = SVC(kernel="rbf", gamma="scale", C=C, random_state=seed)
    clf.fit(Ztr, ytr)
    return float(np.mean(clf.predict(Zte) == yte))


def task_residual(config, layer, fold, F, y, pair_fold):
    """config in {'logreg_signed','logreg_abs','rbf_signed'}"""
    te = pair_fold == fold
    tr = ~te
    ftr = F[tr, layer]
    fte = F[te, layer]
    if config == "logreg_signed":
        acc = fit_logreg(ftr, y[tr], fte, y[te])
    elif config == "logreg_abs":
        acc = fit_logreg(np.abs(ftr), y[tr], np.abs(fte), y[te])
    else:
        acc = fit_rbf(ftr, y[tr], fte, y[te])
    return config, layer, fold, acc


def task_heads(layer, fold, F, y, pair_fold):
    """fit all 12 heads of one layer in one task; returns list of accs."""
    te = pair_fold == fold
    tr = ~te
    accs = []
    for h in range(F.shape[2]):
        accs.append(fit_logreg(F[tr, layer, h], y[tr], F[te, layer, h], y[te]))
    return layer, fold, accs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--reps", default=str(DEFAULT_REPS))
    ap.add_argument("--unit-stats", default=str(DEFAULT_STATS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--figdir", default=str(DEFAULT_FIGDIR))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--layers", default=None, help="comma list (smoke tests)")
    ap.add_argument("--limit-folds", type=int, default=None,
                    help="use only the first N folds (smoke tests)")
    args = ap.parse_args()

    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    reps = np.load(args.reps)
    statsf = np.load(args.unit_stats)

    texts = list(reps["sentence_texts"])
    kinds = list(reps["sentence_kinds"])
    resid = reps["resid"]
    head = reps["head"]
    n_layers = resid.shape[1]
    n_heads = head.shape[2]
    layers = np.arange(n_layers) if args.layers is None else \
        np.array([int(s) for s in args.layers.split(",")])

    # z-score with corpus stats
    zres = (resid - statsf["residual_mean"][None]) / statsf["residual_sd"][None]
    zhead = (head - statsf["head_mean"][None]) / statsf["head_sd"][None]

    # pair samples: (i, j, label) per group (skip groups absent from a
    # partial extraction, e.g. pilots)
    idx = {t: i for i, t in enumerate(texts)}
    pairs = []  # (i, j, label, group_id)
    for g in data["groups"]:
        try:
            m = {s["kind"]: idx[s["text"]] for s in g["sentences"]}
        except KeyError:
            continue
        pairs.append((m["A1"], m["P1"], 1, g["group_id"]))
        pairs.append((m["A2"], m["P2"], 1, g["group_id"]))
        pairs.append((m["A1"], m["P2"], 0, g["group_id"]))
        pairs.append((m["P1"], m["A2"], 0, g["group_id"]))
    pairs = np.array(pairs)  # [n_pairs, 4]
    y = pairs[:, 2].astype(int)
    n_pairs = len(pairs)

    # corner-block folds
    verbs = data["metadata"]["verbs"]
    n_verbs = len(verbs)
    block_size = int(np.ceil(n_verbs / N_VERB_BLOCKS))
    verb_block = {}
    for b in range(N_VERB_BLOCKS):
        for v in verbs[b * block_size:(b + 1) * block_size]:
            verb_block[v] = b
    pair_id_of_group = {g["group_id"]: g["pair_id"] for g in data["groups"]}
    verb_of_group = {g["group_id"]: g["verb"] for g in data["groups"]}
    pair_fold = np.array([pair_id_of_group[g] * N_VERB_BLOCKS + verb_block[verb_of_group[g]]
                          for g in pairs[:, 3]])
    folds = np.unique(pair_fold)
    if args.limit_folds:
        folds = folds[: args.limit_folds]
    print(f"pairs: {n_pairs} (pos {int(y.sum())}, neg {int((1 - y).sum())}), "
          f"folds: {len(folds)}", flush=True)

    F_resid = zres[pairs[:, 0].astype(int)] - zres[pairs[:, 1].astype(int)]  # [480,28,1536]
    F_head = zhead[pairs[:, 0].astype(int)] - zhead[pairs[:, 1].astype(int)]  # [480,28,12,128]

    t0 = datetime.now()
    # residual stream fits
    res_acc = {cfg: {} for cfg in ["logreg_signed", "logreg_abs", "rbf_signed"]}
    for cfg in ["logreg_signed", "logreg_abs", "rbf_signed"]:
        rows = Parallel(n_jobs=args.jobs)(
            delayed(task_residual)(cfg, int(l), int(f), F_resid, y, pair_fold)
            for l in layers for f in folds
        )
        for cfg_, layer, fold, acc in rows:
            res_acc[cfg_][(layer, fold)] = acc
        print(f"  residual {cfg}: {datetime.now() - t0}", flush=True)
    # head fits
    head_acc = {}  # (layer, fold) -> [12]
    rows = Parallel(n_jobs=args.jobs)(
        delayed(task_heads)(int(l), int(f), F_head, y, pair_fold)
        for l in layers for f in folds
    )
    for layer, fold, accs in rows:
        head_acc[(layer, fold)] = accs
    print(f"  heads: {datetime.now() - t0}", flush=True)

    def fold_accs(acc_dict, layer):
        return np.array([acc_dict[(layer, f)] for f in folds])

    # --- statistics ---------------------------------------------------------
    n_resid_tests = len(layers)
    n_head_tests = len(layers) * n_heads
    out = {"metadata": {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(statsf["model"]),
        "n_pairs": n_pairs, "n_folds": len(folds),
        "cv": "25 corner-block folds (unseen name pair x unseen verb block)",
        "features": "signed difference of sentence-final reps, COCA z-scored",
        "classifiers": "LogisticRegression(lbfgs, C=1.0); SVC(rbf) robustness",
        "chance": 0.5,
        "stats": "one-sample t-test vs 0.5 over folds; Bonferroni",
    }, "residual": {}, "heads": {}, "h3": {}}

    for cfg in ["logreg_signed", "logreg_abs", "rbf_signed"]:
        per_layer = {}
        for l in layers:
            accs = fold_accs(res_acc[cfg], int(l))
            t, p = stats.ttest_1samp(accs, 0.5, alternative="greater")
            per_layer[str(l)] = {
                "mean": float(accs.mean()), "sd": float(accs.std(ddof=1)),
                "min": float(accs.min()), "max": float(accs.max()),
                "t": float(t), "p": float(p),
                "p_bonferroni": min(1.0, float(p) * n_resid_tests),
            }
        out["residual"][cfg] = per_layer

    head_per = {}  # (layer, head) -> stats
    for l in layers:
        for h in range(n_heads):
            accs = np.array([head_acc[(int(l), f)][h] for f in folds])
            t, p = stats.ttest_1samp(accs, 0.5, alternative="greater")
            head_per[(int(l), h)] = {
                "mean": float(accs.mean()), "t": float(t), "p": float(p),
                "p_bonferroni": min(1.0, float(p) * n_head_tests),
            }
    out["heads"] = {f"{l},{h}": head_per[(l, h)] for l, h in head_per}
    best_head = max(head_per, key=lambda k: head_per[k]["mean"])
    out["best_head"] = {
        "layer": best_head[0], "head": best_head[1],
        "mean": head_per[best_head]["mean"],
        "p_bonferroni": head_per[best_head]["p_bonferroni"],
    }

    # --- H3: best head vs same-layer residual, per layer --------------------
    resid_logreg = out["residual"]["logreg_signed"]
    for l in layers:
        resid_fold_accs = fold_accs(res_acc["logreg_signed"], int(l))
        heads_ranked = sorted(range(n_heads),
                              key=lambda h: head_per[(int(l), h)]["mean"], reverse=True)
        top1_accs = np.array([head_acc[(int(l), f)][heads_ranked[0]] for f in folds])
        top3_accs = np.array([np.mean([head_acc[(int(l), f)][h] for h in heads_ranked[:3]])
                              for f in folds])
        w1, p1 = stats.wilcoxon(top1_accs - resid_fold_accs, alternative="greater")
        w3, p3 = stats.wilcoxon(top3_accs - resid_fold_accs, alternative="greater")
        out["h3"][str(l)] = {
            "residual_mean": float(resid_fold_accs.mean()),
            "top1_head_mean": float(top1_accs.mean()),
            "top3_head_mean": float(top3_accs.mean()),
            "top1_head_id": heads_ranked[0],
            "wilcoxon_top1_vs_resid_p": float(p1),
            "wilcoxon_top3_vs_resid_p": float(p3),
        }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # --- console summary ----------------------------------------------------
    print("\nresidual stream (signed diff, logreg): mean acc by layer")
    for l in layers:
        r = out["residual"]["logreg_signed"][str(l)]
        print(f"  layer {int(l):>2}: {r['mean']:.1%}  (p_bonf={r['p_bonferroni']:.2e})")
    print(f"\nbest head overall: layer {best_head[0]}, head {best_head[1]}, "
          f"acc {head_per[best_head]['mean']:.1%} (p_bonf={head_per[best_head]['p_bonferroni']:.2e})")
    print("H3 (top-1 head vs same-layer residual):")
    for l in layers:
        h = out["h3"][str(l)]
        print(f"  layer {int(l):>2}: head {h['top1_head_mean']:.1%} vs resid "
              f"{h['residual_mean']:.1%} (p={h['wilcoxon_top1_vs_resid_p']:.3f})")

    make_figures(out, head_per, layers, n_heads, args.figdir)


def make_figures(out, head_per, layers, n_heads, figdir):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["system-ui", "-apple-system", "Segoe UI", "DejaVu Sans"],
        "text.color": INK, "axes.edgecolor": BASE, "axes.labelcolor": INK_SEC,
        "xtick.color": INK_SEC, "ytick.color": INK_SEC,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    })
    ls = [int(l) for l in layers]
    chance = 0.5

    # Fig 1: residual accuracy per layer (logreg signed + rbf + abs)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axhline(chance, color=INK_SEC, linestyle="--", linewidth=1, zorder=1)
    ax.annotate("chance (50%)", xy=(ls[0], chance), xytext=(4, 7),
                textcoords="offset points", color=INK_SEC, fontsize=8, va="bottom")
    series = [
        ("logreg_signed", SERIES_RESID, "signed diff, logistic"),
        ("rbf_signed", SERIES_RBF, "signed diff, RBF SVM"),
        ("logreg_abs", SERIES_HEAD, "abs. diff, logistic"),
    ]
    for cfg, color, label in series:
        m = [out["residual"][cfg][str(l)]["mean"] for l in ls]
        ax.plot(ls, m, color=color, linewidth=2, marker="o", markersize=3,
                label=label, zorder=3)
    ax.set_xlabel("layer")
    ax.set_ylabel("role-pair decoding accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(list(range(0, max(ls) + 1, 4)))
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    p1 = Path(figdir) / "h2_residual.png"
    p1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p1, dpi=200)
    plt.close(fig)

    # Fig 2: head accuracy heatmap
    mat = np.full((n_heads, len(ls)), np.nan)
    for l in ls:
        for h in range(n_heads):
            mat[h, ls.index(l)] = head_per[(l, h)]["mean"]
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_STEPS)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=chance, vmax=1.0,
                   interpolation="nearest")
    ax.set_xticks(range(len(ls)))
    ax.set_xticklabels([str(l) for l in ls])
    ax.set_xlabel("layer")
    ax.set_yticks(range(n_heads))
    ax.set_yticklabels([str(h) for h in range(n_heads)])
    ax.set_ylabel("attention head")
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("role-pair decoding accuracy", color=INK_SEC, fontsize=8)
    cbar.ax.tick_params(colors=INK_SEC, labelsize=8)
    cbar.outline.set_edgecolor(BASE)
    fig.text(0.99, 0.01, "lightest = chance (50%)", color=INK_SEC, fontsize=7, ha="right")
    fig.tight_layout()
    p2 = Path(figdir) / "h2_heads.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)

    # Fig 3: H3 - top-1 head vs same-layer residual
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axhline(chance, color=INK_SEC, linestyle="--", linewidth=1, zorder=1)
    h = [out["h3"][str(l)]["top1_head_mean"] for l in ls]
    r = [out["h3"][str(l)]["residual_mean"] for l in ls]
    ax.plot(ls, h, color=SERIES_HEAD, linewidth=2, marker="o", markersize=3,
            label="best head (128-d)", zorder=3)
    ax.plot(ls, r, color=SERIES_RESID, linewidth=2, marker="o", markersize=3,
            label="same-layer residual (1536-d)", zorder=3)
    ax.set_xlabel("layer")
    ax.set_ylabel("decoding accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(list(range(0, max(ls) + 1, 4)))
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    p3 = Path(figdir) / "h3_head_vs_residual.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    print(f"Wrote figures to {p1}, {p2}, {p3}")


if __name__ == "__main__":
    main()
