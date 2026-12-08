"""Residual-stream role-pair decoding (design v2).

Probes the full residual stream (1536-d, 28 layers) at the sentence-final
token for whether a sentence PAIR shares or swaps its agent/patient
assignment, with 20 joint OOD folds (unseen sentence type x unseen
vocabulary). Features: SIGNED differences (main) and ABSOLUTE differences
(comparison) of COCA z-scored representations. Classifier:
LogisticRegressionCV (inner 5-fold C search). A shuffled-label permutation
control (fixed C) must fall to chance.

Outputs: results/residual_probe_results.json + figures/residual_probe.png
(signed vs abs vs shuffled-labels per layer, with chance line).

Usage:
    python src/residual_probe.py --jobs -1          # full run
    python src/residual_probe.py --layers 0,13,27 --limit-folds 4 --jobs 1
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

import utils as pc

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "results" / "residual_probe_results.json"
DEFAULT_FIG = ROOT / "results" / "figures" / "residual_probe.png"


def task(diff_type, layer, fold_k, tr_idx, te_idx, F, y, w, tol, flip_seed=None):
    ftr = F[tr_idx, layer]
    fte = F[te_idx, layer]
    if diff_type == "abs":
        ftr, fte = np.abs(ftr), np.abs(fte)
    elif flip_seed is not None:
        # order-randomization control: negate a random half of the TRAINING
        # pairs' signed features (simulates an unconstrained subtraction
        # order); test features are untouched
        rng = np.random.default_rng(flip_seed + fold_k)
        flip = rng.random(len(tr_idx)) < 0.5
        ftr = ftr.copy()
        ftr[flip] = -ftr[flip]
    acc = pc.fit_logregcv(ftr, y[tr_idx], w[tr_idx], fte, y[te_idx], tol=tol)
    return diff_type, layer, fold_k, acc


def task_centered_abs(layer, fold_k, tr_idx, te_idx, pairs_idx, stypes, zres,
                      fold_means, y, w, tol):
    """Syntax-mean-centered absolute difference probe (leak-safe).

    Each sentence's z-scored vector is centered by the mean of its sentence
    type, where the type means are computed on the TRAINING sentences of
    that fold only; the pair feature is the absolute difference of the two
    centered vectors. This removes the dominant between-construction
    direction before the direction-blind (abs) readout, so any above-chance
    decoding must come from a magnitude component of role information in
    the within-construction residuals.
    """
    m = fold_means[fold_k]  # {type: [n_layers, hidden]}

    def feat(pidx):
        i = pairs_idx[pidx, 0]
        j = pairs_idx[pidx, 1]
        mi = np.stack([m[stypes[x]][layer] for x in i])
        mj = np.stack([m[stypes[x]][layer] for x in j])
        return np.abs((zres[i, layer] - mi) - (zres[j, layer] - mj))

    ftr = feat(tr_idx)
    fte = feat(te_idx)
    acc = pc.fit_logregcv(ftr, y[tr_idx], w[tr_idx], fte, y[te_idx], tol=tol)
    return layer, fold_k, acc


def task_permutation(layer, fold_k, tr_idx, te_idx, F, y, rng_seed):
    rng = np.random.default_rng(rng_seed + fold_k)
    y_perm = y.copy()
    y_perm[tr_idx] = rng.permutation(y[tr_idx])
    acc = pc.fit_logreg_fixed(F[tr_idx, layer], y_perm[tr_idx],
                              F[te_idx, layer], y_perm[te_idx])
    return layer, fold_k, acc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(pc.DEFAULT_DATA))
    ap.add_argument("--reps", default=str(pc.DEFAULT_REPS))
    ap.add_argument("--unit-stats", default=str(pc.DEFAULT_STATS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--fig", default=str(DEFAULT_FIG))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--layers", default=None, help="comma list (smoke tests)")
    ap.add_argument("--limit-folds", type=int, default=None)
    ap.add_argument("--skip-permutation", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--flip-train-order", action="store_true",
                    help="order-randomization control: negate a random half "
                         "of the training pairs' signed features per fold "
                         "(signed probe only; abs and permutation skipped)")
    ap.add_argument("--centered-abs", action="store_true",
                    help="syntax-mean-centering control: remove each sentence "
                         "type's training-set mean before the absolute-"
                         "difference readout (leak-safe; dedicated run)")
    args = ap.parse_args()

    E = pc.load_experiment(args.data, args.reps, args.unit_stats)
    layers = np.arange(E["n_layers"]) if args.layers is None else \
        np.array([int(s) for s in args.layers.split(",")])
    folds = E["folds"][: args.limit_folds] if args.limit_folds else E["folds"]
    print(f"pairs: {E['n_pairs']} (pos {int(E['y'].sum())}, neg "
          f"{int((1 - E['y']).sum())}); folds: {len(folds)}", flush=True)

    if args.centered_abs:
        run_centered_abs(E, layers, folds, args)
        return

    t0 = datetime.now()
    res_acc = {d: {} for d in ["signed", "abs"]}
    diffs = ["signed"] if args.flip_train_order else ["signed", "abs"]
    flip_seed = 999 if args.flip_train_order else None
    for d in diffs:
        rows = Parallel(n_jobs=args.jobs)(
            delayed(task)(d, int(l), int(k), folds[k][2], folds[k][3],
                          E["F_resid"], E["y"], E["w"], args.tol, flip_seed)
            for l in layers for k in range(len(folds))
        )
        for d_, layer, fold, acc in rows:
            res_acc[d_][(layer, fold)] = acc
        print(f"  residual {d}"
              f"{' (order-flipped)' if args.flip_train_order else ''}: "
              f"{datetime.now() - t0}", flush=True)

    perm_acc = {}
    if not args.skip_permutation and not args.flip_train_order:
        rows = Parallel(n_jobs=args.jobs)(
            delayed(task_permutation)(int(l), int(k), folds[k][2], folds[k][3],
                                      E["F_resid"], E["y"], 12345)
            for l in layers for k in range(len(folds))
        )
        for layer, fold, acc in rows:
            perm_acc[(layer, fold)] = acc
        print(f"  permutation: {datetime.now() - t0}", flush=True)

    def fold_accs(acc_dict, layer):
        return np.array([acc_dict[(int(layer), k)] for k in range(len(folds))])

    out = {"metadata": {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(E["statsf"]["model"]),
        "n_pairs": E["n_pairs"], "n_folds": len(folds),
        "cv": "20 joint folds (4 held-out sentence types x 5 vocab folds)",
        "features": "signed and absolute differences, COCA z-scored",
        "classifier": "LogisticRegressionCV (lbfgs, Cs=logspace(-2,2,5), "
                      "inner 5-fold, sample_weight 2.0:1.0)",
        "chance": 0.5,
    }, "signed": {}, "abs": {}, "permutation": {}}
    if args.flip_train_order:
        out["metadata"]["order_flipped"] = True
        out["metadata"]["features"] = ("signed differences with a random half "
                                       "of the TRAINING pairs negated per fold "
                                       "(subtraction-order randomization)")
    for d in diffs:
        for l in layers:
            accs = fold_accs(res_acc[d], l)
            t, p = stats.ttest_1samp(accs, 0.5, alternative="greater")
            out[d][str(l)] = {
                "mean": float(accs.mean()), "sd": float(accs.std(ddof=1)),
                "min": float(accs.min()), "max": float(accs.max()),
                "t": float(t), "p": float(p),
                "p_bonferroni": min(1.0, float(p) * len(layers)),
            }
    if perm_acc:
        per_layer = {str(l): float(fold_accs(perm_acc, l).mean()) for l in layers}
        out["permutation"]["mean_per_layer_fixedC"] = per_layer
        out["permutation"]["grand_mean"] = float(np.mean(list(per_layer.values())))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\nresidual stream mean acc by layer (signed"
          f"{' order-flipped' if args.flip_train_order else ''}"
          f"{' / abs' if not args.flip_train_order else ''}):")
    for l in layers:
        s_ = out["signed"][str(l)]
        line = (f"  layer {int(l):>2}: {s_['mean']:.1%} "
                f"(p_bonf={s_['p_bonferroni']:.2e})")
        if not args.flip_train_order:
            a_ = out["abs"][str(l)]
            line = (f"  layer {int(l):>2}: {s_['mean']:.1%} / {a_['mean']:.1%} "
                    f"(signed p_bonf={s_['p_bonferroni']:.2e})")
        print(line)
    if perm_acc:
        print(f"permutation control grand mean: {out['permutation']['grand_mean']:.1%}")

    make_figure(out, layers, args.fig)


def run_centered_abs(E, layers, folds, args):
    """Standalone centered-abs run (own JSON + figure)."""
    pairs_idx = E["pairs"][:, :2].astype(int)
    stypes = E["sent_types"]
    zres = E["zres"]
    n_layers_total = E["n_layers"]

    t0 = datetime.now()
    sent_sets = np.array(E["sent_set_ids"])
    stypes_arr = np.array(stypes)
    fold_means = {}  # k -> {type: [n_layers, hidden]}
    for k, (t_hold, v, tr_idx, te_idx) in enumerate(folds):
        # type means over all sentences of the TRAINING vocab sets (40 sets
        # x 8 sentences cover all 4 types); test-vocab sentences never
        # contribute, so centering is leak-safe
        in_train_vocab = ~(((sent_sets // 10) == v))
        m = {}
        for t in pc.SENT_TYPES:
            idx = np.nonzero(in_train_vocab & (stypes_arr == t))[0]
            assert len(idx) == 80, (k, t, len(idx))
            m[t] = zres[idx].mean(axis=0)  # [n_layers, hidden]
        fold_means[k] = m

    rows = Parallel(n_jobs=args.jobs)(
        delayed(task_centered_abs)(int(l), int(k), folds[k][2], folds[k][3],
                                   pairs_idx, stypes, zres, fold_means,
                                   E["y"], E["w"], args.tol)
        for l in layers for k in range(len(folds))
    )
    acc = {}
    for layer, fold_k, a in rows:
        acc[(layer, fold_k)] = a
    print(f"  centered abs: {datetime.now() - t0}", flush=True)

    out = {"metadata": {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(E["statsf"]["model"]),
        "n_pairs": E["n_pairs"], "n_folds": len(folds),
        "cv": "20 joint folds (4 held-out sentence types x 5 vocab folds)",
        "features": ("absolute difference of syntax-mean-centered residuals; "
                     "type means estimated on the training fold only "
                     "(leak-safe), applied to train and test"),
        "classifier": "LogisticRegressionCV (same protocol as signed/abs)",
        "chance": 0.5,
    }, "centered_abs": {}}
    for l in layers:
        accs = np.array([acc[(int(l), k)] for k in range(len(folds))])
        t, p = stats.ttest_1samp(accs, 0.5, alternative="greater")
        out["centered_abs"][str(l)] = {
            "mean": float(accs.mean()), "sd": float(accs.std(ddof=1)),
            "min": float(accs.min()), "max": float(accs.max()),
            "t": float(t), "p": float(p),
            "p_bonferroni": min(1.0, float(p) * len(layers)),
        }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\ncentered-abs mean acc by layer:")
    for l in layers:
        r = out["centered_abs"][str(l)]
        print(f"  layer {int(l):>2}: {r['mean']:.1%} (p_bonf={r['p_bonferroni']:.2e})")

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
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axhline(0.5, color=pc.INK_SEC, linestyle="--", linewidth=1, zorder=1)
    ax.annotate("chance (50%)", xy=(ls[0], 0.5), xytext=(4, 7),
                textcoords="offset points", color=pc.INK_SEC, fontsize=8, va="bottom")
    ax.plot(ls, [out["centered_abs"][str(l)]["mean"] for l in ls],
            color=pc.ORANGE, linewidth=2, marker="o", markersize=3,
            label="centered abs. difference", zorder=3)
    ax.set_xlabel("layer")
    ax.set_ylabel("role-pair decoding accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(list(range(0, max(ls) + 1, 4)))
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=200)
    plt.close(fig)
    print(f"Wrote figure to {args.fig}")


def make_figure(out, layers, figpath):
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
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axhline(0.5, color=pc.INK_SEC, linestyle="--", linewidth=1, zorder=1)
    ax.annotate("chance (50%)", xy=(ls[0], 0.5), xytext=(4, 7),
                textcoords="offset points", color=pc.INK_SEC, fontsize=8, va="bottom")
    ax.plot(ls, [out["signed"][str(l)]["mean"] for l in ls],
            color=pc.BLUE, linewidth=2, marker="o", markersize=3,
            label=("signed, order-flipped" if out["metadata"].get("order_flipped")
                   else "signed difference"), zorder=3)
    if out["abs"]:
        ax.plot(ls, [out["abs"][str(l)]["mean"] for l in ls],
                color=pc.ORANGE, linewidth=2, marker="o", markersize=3,
                label="absolute difference", zorder=3)
    if out["permutation"].get("mean_per_layer_fixedC"):
        pm = out["permutation"]["mean_per_layer_fixedC"]
        ax.plot(ls, [pm[str(l)] for l in ls], color=pc.AQUA, linewidth=2,
                marker="o", markersize=3, label="shuffled labels", zorder=3)
    # overlay the control lines (only for the canonical figure, and only if
    # the controls have been run)
    flipped_path = ROOT / "results" / "residual_probe_flipped.json"
    if not out["metadata"].get("order_flipped") and flipped_path.exists():
        with open(flipped_path, encoding="utf-8") as f:
            flipped = json.load(f)
        if flipped.get("signed"):
            ax.plot(ls, [flipped["signed"][str(l)]["mean"] for l in ls],
                    color=pc.OCHRE, linewidth=2, marker="o", markersize=3,
                    label="order-flipped", zorder=3)
    centered_path = ROOT / "results" / "residual_probe_centered_abs.json"
    if not out["metadata"].get("order_flipped") and centered_path.exists():
        with open(centered_path, encoding="utf-8") as f:
            centered = json.load(f)
        if centered.get("centered_abs"):
            ax.plot(ls, [centered["centered_abs"][str(l)]["mean"] for l in ls],
                    color=pc.MAGENTA, linewidth=2, marker="o", markersize=3,
                    label="syntax-centered abs.", zorder=3)
    ax.set_xlabel("layer")
    ax.set_ylabel("role-pair decoding accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(list(range(0, max(ls) + 1, 4)))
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
