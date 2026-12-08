"""Attention-head-output role-pair decoding and head-vs-residual comparison
(design v2).

Probes each attention head's sentence-final OUTPUT vector (128-d, 12 heads
x 28 layers, the o_proj input) for whether a sentence PAIR shares or swaps
its agent/patient assignment, with 20 joint OOD folds (unseen sentence
type x unseen vocabulary). Features: SIGNED differences (main) and
ABSOLUTE differences (comparison) of COCA z-scored head outputs.
Classifier: LogisticRegressionCV (inner 5-fold C search), the same
protocol as residual_probe.py so 128-d heads and the 1536-d residual are
treated fairly.

Also reruns the residual-stream signed probe (cheap) to compare, per
layer, the best head against the same-layer residual (paired Wilcoxon
over folds).

Outputs: results/head_probe_results.json + figures/head_probe_heatmap.png
and figures/head_vs_residual.png.

Usage:
    python src/head_probe.py --jobs -1          # full run
    python src/head_probe.py --layers 0,13,27 --limit-heads 3 --limit-folds 4 --jobs 1
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import utils as pc

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "results" / "head_probe_results.json"
DEFAULT_FIGDIR = ROOT / "results" / "figures"


def task_heads(diff_type, layer, fold_k, tr_idx, te_idx, F, y, w, tol, flip_seed=None):
    accs = []
    if diff_type == "abs":
        flip_seed = None  # abs is order-invariant; flips do nothing
    rng = np.random.default_rng(flip_seed + fold_k) if flip_seed is not None else None
    for h in range(F.shape[2]):
        ftr = F[tr_idx, layer, h]
        fte = F[te_idx, layer, h]
        if diff_type == "abs":
            ftr, fte = np.abs(ftr), np.abs(fte)
        elif rng is not None:
            # order-randomization control: negate a random half of the
            # TRAINING pairs' signed features (unconstrained subtraction
            # order); test features are untouched
            flip = rng.random(len(tr_idx)) < 0.5
            ftr = ftr.copy()
            ftr[flip] = -ftr[flip]
        accs.append(pc.fit_logregcv(ftr, y[tr_idx], w[tr_idx], fte, y[te_idx], tol=tol))
    return diff_type, layer, fold_k, accs


def task_residual_signed(layer, fold_k, tr_idx, te_idx, F, y, w, tol):
    acc = pc.fit_logregcv(F[tr_idx, layer], y[tr_idx], w[tr_idx],
                          F[te_idx, layer], y[te_idx], tol=tol)
    return layer, fold_k, acc


def task_centered_heads(layer, fold_k, tr_idx, te_idx, pairs_idx, stypes,
                        zhead, fold_means, y, w, tol):
    """Syntax-mean-centered absolute difference probe on head outputs
    (leak-safe: type means come from the training vocab sets only)."""
    m = fold_means[fold_k]  # {type: [n_layers, n_heads, head_dim]}
    accs = []
    for h in range(zhead.shape[2]):
        ftrs, ftes = [], []
        for pidx in (tr_idx, te_idx):
            i = pairs_idx[pidx, 0]
            j = pairs_idx[pidx, 1]
            mi = np.stack([m[stypes[x]][layer, h] for x in i])
            mj = np.stack([m[stypes[x]][layer, h] for x in j])
            ftrs.append(np.abs((zhead[i, layer, h] - mi) - (zhead[j, layer, h] - mj)))
        ftr, fte = ftrs
        accs.append(pc.fit_logregcv(ftr, y[tr_idx], w[tr_idx], fte, y[te_idx], tol=tol))
    return layer, fold_k, accs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(pc.DEFAULT_DATA))
    ap.add_argument("--reps", default=str(pc.DEFAULT_REPS))
    ap.add_argument("--unit-stats", default=str(pc.DEFAULT_STATS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--figdir", default=str(DEFAULT_FIGDIR))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--layers", default=None, help="comma list (smoke tests)")
    ap.add_argument("--limit-heads", type=int, default=None)
    ap.add_argument("--limit-folds", type=int, default=None)
    ap.add_argument("--skip-heads-abs", action="store_true",
                    help="skip the slow absolute-difference head probes")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--flip-train-order", action="store_true",
                    help="order-randomization control: negate a random half "
                         "of the training pairs' signed features per fold "
                         "(signed heads only; H3 comparison skipped)")
    ap.add_argument("--centered-abs", action="store_true",
                    help="syntax-mean-centering control on head outputs: "
                         "remove each sentence type's training-set mean "
                         "before the absolute-difference readout (leak-safe)")
    args = ap.parse_args()

    E = pc.load_experiment(args.data, args.reps, args.unit_stats)
    layers = np.arange(E["n_layers"]) if args.layers is None else \
        np.array([int(s) for s in args.layers.split(",")])
    heads = range(E["n_heads"] if args.limit_heads is None else args.limit_heads)
    folds = E["folds"][: args.limit_folds] if args.limit_folds else E["folds"]
    print(f"pairs: {E['n_pairs']}; folds: {len(folds)}; "
          f"heads: {E['n_heads'] if args.limit_heads is None else args.limit_heads}",
          flush=True)

    if args.centered_abs:
        run_centered_abs_heads(E, layers, folds, heads, args)
        return

    t0 = datetime.now()
    diffs = ["signed"] if args.flip_train_order else ["signed", "abs"]
    flip_seed = 999 if args.flip_train_order else None
    head_acc = {d: {} for d in ["signed", "abs"]}
    for d in diffs:
        if d == "abs" and args.skip_heads_abs:
            print("  heads abs: skipped (--skip-heads-abs)", flush=True)
            continue
        rows = Parallel(n_jobs=args.jobs)(
            delayed(task_heads)(d, int(l), int(k), folds[k][2], folds[k][3],
                                E["F_head"], E["y"], E["w"], args.tol, flip_seed)
            for l in layers for k in range(len(folds))
        )
        for d_, layer, fold, accs in rows:
            head_acc[d_][(layer, fold)] = accs
        print(f"  heads {d}"
              f"{' (order-flipped)' if args.flip_train_order else ''}: "
              f"{datetime.now() - t0}", flush=True)

    # same-layer residual signed probe for the H3 comparison (skipped in the
    # order-flip control: H3 needs the un-flipped protocol)
    resid_acc = {}
    if not args.flip_train_order:
        rows = Parallel(n_jobs=args.jobs)(
            delayed(task_residual_signed)(int(l), int(k), folds[k][2], folds[k][3],
                                          E["F_resid"], E["y"], E["w"], args.tol)
            for l in layers for k in range(len(folds))
        )
        for layer, fold, acc in rows:
            resid_acc[(layer, fold)] = acc
        print(f"  residual signed (for comparison): {datetime.now() - t0}", flush=True)

    def fold_accs(acc_dict, layer):
        return np.array([acc_dict[(int(layer), k)] for k in range(len(folds))])

    n_folds = len(folds)
    n_head_tests = len(layers) * len(heads)
    head_stats = {d: {} for d in ["signed", "abs"]}
    for d in ["signed", "abs"]:
        if not head_acc[d]:  # e.g. --skip-heads-abs
            continue
        for l in layers:
            for h in heads:
                accs = np.array([head_acc[d][(int(l), k)][h] for k in range(n_folds)])
                t, p = stats.ttest_1samp(accs, 0.5, alternative="greater")
                head_stats[d][(int(l), h)] = {
                    "mean": float(accs.mean()), "t": float(t), "p": float(p),
                    "p_bonferroni": min(1.0, float(p) * n_head_tests),
                }

    best = max(head_stats["signed"], key=lambda k: head_stats["signed"][k]["mean"])
    h3 = {}
    if not args.flip_train_order:
        for l in layers:
            resid_fold = fold_accs(resid_acc, l)
            ranked = sorted(heads, key=lambda h: head_stats["signed"][(int(l), h)]["mean"],
                            reverse=True)
            top1 = np.array([head_acc["signed"][(int(l), k)][ranked[0]]
                             for k in range(n_folds)])
            top3 = np.array([np.mean([head_acc["signed"][(int(l), k)][h]
                                      for h in ranked[:3]]) for k in range(n_folds)])
            w1, p1 = stats.wilcoxon(top1 - resid_fold, alternative="greater")
            w3, p3 = stats.wilcoxon(top3 - resid_fold, alternative="greater")
            h3[str(l)] = {
                "residual_mean": float(resid_fold.mean()),
                "top1_head_mean": float(top1.mean()),
                "top3_head_mean": float(top3.mean()),
                "top1_head_id": ranked[0],
                "wilcoxon_top1_vs_resid_p": float(p1),
                "wilcoxon_top3_vs_resid_p": float(p3),
            }

    out = {"metadata": {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(E["statsf"]["model"]),
        "n_pairs": E["n_pairs"], "n_folds": n_folds,
        "cv": "20 joint folds (4 held-out sentence types x 5 vocab folds)",
        "features": "signed and absolute differences of head outputs, "
                    "COCA z-scored",
        "classifier": "LogisticRegressionCV (same protocol as residual_probe)",
        "chance": 0.5,
    }, "heads": {}, "best_head_signed": {}, "h3": h3}
    if args.flip_train_order:
        out["metadata"]["order_flipped"] = True
        out["metadata"]["features"] = ("signed differences with a random half "
                                       "of the TRAINING pairs negated per fold "
                                       "(subtraction-order randomization)")
    for d in ["signed", "abs"]:
        out["heads"][d] = {f"{l},{h}": head_stats[d][(l, h)]
                           for l, h in head_stats[d]}
    out["best_head_signed"] = {"layer": best[0], "head": best[1],
                               "mean": head_stats["signed"][best]["mean"],
                               "p_bonferroni": head_stats["signed"][best]["p_bonferroni"]}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\nbest head (signed"
          f"{' order-flipped' if args.flip_train_order else ''}): "
          f"layer {best[0]}, head {best[1]}, "
          f"acc {head_stats['signed'][best]['mean']:.1%} "
          f"(p_bonf={head_stats['signed'][best]['p_bonferroni']:.2e})")
    if h3:
        print("H3 (top-1 head vs same-layer residual, signed):")
        for l in layers:
            h = h3[str(l)]
            print(f"  layer {int(l):>2}: head {h['top1_head_mean']:.1%} vs resid "
                  f"{h['residual_mean']:.1%} (p={h['wilcoxon_top1_vs_resid_p']:.3f})")

    make_figures(out, head_stats, layers, len(heads), args.figdir,
                 skip_h3=args.flip_train_order)


def run_centered_abs_heads(E, layers, folds, heads, args):
    """Standalone centered-abs run on head outputs (own JSON + heatmap)."""
    pairs_idx = E["pairs"][:, :2].astype(int)
    stypes = np.array(E["sent_types"])
    zhead = E["zhead"]
    sent_sets = np.array(E["sent_set_ids"])

    t0 = datetime.now()
    fold_means = {}  # k -> {type: [n_layers, n_heads, head_dim]}
    for k, (t_hold, v, tr_idx, te_idx) in enumerate(folds):
        in_train_vocab = ~((sent_sets // 10) == v)
        m = {}
        for t in pc.SENT_TYPES:
            idx = np.nonzero(in_train_vocab & (stypes == t))[0]
            m[t] = zhead[idx].mean(axis=0)
        fold_means[k] = m

    rows = Parallel(n_jobs=args.jobs)(
        delayed(task_centered_heads)(int(l), int(k), folds[k][2], folds[k][3],
                                     pairs_idx, stypes, zhead, fold_means,
                                     E["y"], E["w"], args.tol)
        for l in layers for k in range(len(folds))
    )
    acc = {}
    for layer, fold_k, accs in rows:
        acc[(layer, fold_k)] = accs
    print(f"  centered heads: {datetime.now() - t0}", flush=True)

    n_folds = len(folds)
    n_head_tests = len(layers) * len(heads)
    head_stats = {}
    for l in layers:
        for h in heads:
            accs = np.array([acc[(int(l), k)][h] for k in range(n_folds)])
            t, p = stats.ttest_1samp(accs, 0.5, alternative="greater")
            head_stats[(int(l), h)] = {
                "mean": float(accs.mean()), "t": float(t), "p": float(p),
                "p_bonferroni": min(1.0, float(p) * n_head_tests),
            }
    best = max(head_stats, key=lambda k: head_stats[k]["mean"])
    out = {"metadata": {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(E["statsf"]["model"]),
        "n_pairs": E["n_pairs"], "n_folds": n_folds,
        "features": ("absolute difference of syntax-mean-centered head "
                     "outputs; type means estimated on the training vocab "
                     "sets only (leak-safe)"),
        "chance": 0.5,
    }, "heads": {f"{l},{h}": head_stats[(l, h)] for l, h in head_stats},
        "best_head_centered": {"layer": best[0], "head": best[1],
                               "mean": head_stats[best]["mean"],
                               "p_bonferroni": head_stats[best]["p_bonferroni"]}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    accs_all = [v["mean"] for v in head_stats.values()]
    n_sig = sum(1 for v in head_stats.values() if v["p_bonferroni"] < 0.05)
    print(f"\ncentered heads: mean {np.mean(accs_all):.1%}, range "
          f"{min(accs_all):.1%}-{max(accs_all):.1%}, sig: {n_sig}/{len(head_stats)}")
    print(f"best centered head: layer {best[0]}, head {best[1]}, "
          f"acc {head_stats[best]['mean']:.1%} "
          f"(p_bonf={head_stats[best]['p_bonferroni']:.2e})")

    # heatmap of the centered-abs head accuracies
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["system-ui", "-apple-system", "Segoe UI", "DejaVu Sans"],
        "text.color": pc.INK, "axes.edgecolor": pc.BASE,
        "axes.labelcolor": pc.INK_SEC, "xtick.color": pc.INK_SEC,
        "ytick.color": pc.INK_SEC, "axes.grid": True, "grid.color": pc.GRID,
        "grid.linewidth": 0.8, "figure.facecolor": pc.SURFACE,
        "axes.facecolor": pc.SURFACE,
    })
    ls = [int(l) for l in layers]
    mat = np.full((len(heads), len(ls)), np.nan)
    for l in ls:
        for h in heads:
            if (l, h) in head_stats:
                mat[h, ls.index(l)] = head_stats[(l, h)]["mean"]
    cmap = LinearSegmentedColormap.from_list("blue_ramp", pc.BLUE_STEPS)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0.5, vmax=1.0,
                   interpolation="nearest")
    ax.set_xticks(range(len(ls)))
    ax.set_xticklabels([str(l) for l in ls])
    ax.set_xlabel("layer")
    ax.set_yticks(range(len(heads)))
    ax.set_yticklabels([str(h) for h in range(heads)])
    ax.set_ylabel("attention head")
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("centered-abs decoding accuracy", color=pc.INK_SEC, fontsize=8)
    cbar.ax.tick_params(colors=pc.INK_SEC, labelsize=8)
    cbar.outline.set_edgecolor(pc.BASE)
    fig.text(0.99, 0.01, "lightest = chance (50%)", color=pc.INK_SEC, fontsize=7, ha="right")
    fig.tight_layout()
    p1 = Path(args.figdir) / "head_probe_centered_abs_heatmap.png"
    p1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    print(f"Wrote figure to {p1}")


def make_ladder_figure(figdir):
    """Head readout ladder: per-layer mean over the 12 heads for the four
    readouts (signed / abs / centered-abs / order-flipped), read from the
    committed result JSONs. Mirrors the residual-stream ladder so the two
    components can be compared side by side."""
    root = Path(__file__).resolve().parent.parent

    def mean_per_layer(heads_dict):
        layers = sorted({int(k.split(",")[0]) for k in heads_dict})
        m = {l: float(np.mean([v["mean"] for k, v in heads_dict.items()
                               if int(k.split(",")[0]) == l])) for l in layers}
        return layers, [m[l] for l in layers]

    signed = json.load(open(root / "results" / "head_probe_results.json"))
    centered = json.load(open(root / "results" / "head_probe_centered_abs.json"))
    flipped = json.load(open(root / "results" / "head_probe_flipped.json"))
    ls, m_signed = mean_per_layer(signed["heads"]["signed"])
    _, m_abs = mean_per_layer(signed["heads"]["abs"])
    _, m_cent = mean_per_layer(centered["heads"])
    _, m_flip = mean_per_layer(flipped["heads"]["signed"])

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["system-ui", "-apple-system", "Segoe UI", "DejaVu Sans"],
        "text.color": pc.INK, "axes.edgecolor": pc.BASE,
        "axes.labelcolor": pc.INK_SEC, "xtick.color": pc.INK_SEC,
        "ytick.color": pc.INK_SEC, "axes.grid": True, "grid.color": pc.GRID,
        "grid.linewidth": 0.8, "figure.facecolor": pc.SURFACE,
        "axes.facecolor": pc.SURFACE,
    })
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axhline(0.5, color=pc.INK_SEC, linestyle="--", linewidth=1, zorder=1)
    ax.plot(ls, m_signed, color=pc.BLUE, linewidth=2, marker="o", markersize=3,
            label="signed difference", zorder=3)
    ax.plot(ls, m_abs, color=pc.ORANGE, linewidth=2, marker="o", markersize=3,
            label="absolute difference", zorder=3)
    ax.plot(ls, m_flip, color=pc.OCHRE, linewidth=2, marker="o", markersize=3,
            label="order-flipped", zorder=3)
    ax.plot(ls, m_cent, color=pc.MAGENTA, linewidth=2, marker="o", markersize=3,
            label="syntax-centered abs.", zorder=3)
    ax.set_xlabel("layer")
    ax.set_ylabel("decoding accuracy (mean over heads)")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(list(range(0, max(ls) + 1, 4)))
    ax.legend(frameon=False, loc="lower left", fontsize=7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    p = Path(figdir) / "head_readout_ladder.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Wrote figure to {p}")


def make_figures(out, head_stats, layers, n_heads, figdir, skip_h3=False):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["system-ui", "-apple-system", "Segoe UI", "DejaVu Sans"],
        "text.color": pc.INK, "axes.edgecolor": pc.BASE,
        "axes.labelcolor": pc.INK_SEC, "xtick.color": pc.INK_SEC,
        "ytick.color": pc.INK_SEC, "axes.grid": True, "grid.color": pc.GRID,
        "grid.linewidth": 0.8, "figure.facecolor": pc.SURFACE,
        "axes.facecolor": pc.SURFACE,
    })
    ls = [int(l) for l in layers]

    # heatmap: head accuracy (signed)
    mat = np.full((n_heads, len(ls)), np.nan)
    for l in ls:
        for h in range(n_heads):
            if (l, h) in head_stats["signed"]:
                mat[h, ls.index(l)] = head_stats["signed"][(l, h)]["mean"]
    cmap = LinearSegmentedColormap.from_list("blue_ramp", pc.BLUE_STEPS)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0.5, vmax=1.0,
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
    cbar.set_label("role-pair decoding accuracy", color=pc.INK_SEC, fontsize=8)
    cbar.ax.tick_params(colors=pc.INK_SEC, labelsize=8)
    cbar.outline.set_edgecolor(pc.BASE)
    fig.text(0.99, 0.01, "lightest = chance (50%)", color=pc.INK_SEC, fontsize=7, ha="right")
    fig.tight_layout()
    p1 = Path(figdir) / ("head_probe_flipped_heatmap.png" if skip_h3
                         else "head_probe_heatmap.png")
    p1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p1, dpi=200)
    plt.close(fig)

    if not skip_h3:
        # head vs residual per layer
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.axhline(0.5, color=pc.INK_SEC, linestyle="--", linewidth=1, zorder=1)
        ax.plot(ls, [out["h3"][str(l)]["top1_head_mean"] for l in ls],
                color=pc.ORANGE, linewidth=2, marker="o", markersize=3,
                label="best head (128-d)", zorder=3)
        ax.plot(ls, [out["h3"][str(l)]["residual_mean"] for l in ls],
                color=pc.BLUE, linewidth=2, marker="o", markersize=3,
                label="same-layer residual (1536-d)", zorder=3)
        ax.set_xlabel("layer")
        ax.set_ylabel("decoding accuracy")
        ax.set_ylim(0, 1.0)
        ax.set_xticks(list(range(0, max(ls) + 1, 4)))
        ax.legend(frameon=False, loc="lower left", fontsize=8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        p2 = Path(figdir) / "head_vs_residual.png"
        fig.savefig(p2, dpi=200)
        plt.close(fig)
        print(f"Wrote figures to {p1} and {p2}")
    else:
        print(f"Wrote figure to {p1} (H3 figure skipped in flip mode)")


if __name__ == "__main__":
    main()
