"""H2/H3 probing analysis for design v2 (report/experiment_design.md).

Hypothesis: Qwen2.5-1.5B has specific attention heads whose sentence-final
output vectors (128-d) linearly decode thematic-role consistency of
sentence pairs at accuracy significantly above chance (50%) on BOTH unseen
syntactic structures and unseen vocabulary, and better than the same-layer
full residual stream (1536-d).

Pair taxonomy (per set, 24 pairs; see design doc): sentence types
AS (active), CS (subject cleft), PS (passive), CO (object cleft) x role
assignments R1 (A->B), R2 (B->A). Four quadrants of (role-consistency,
surface-name-order-consistency):
    same role, same name order        y=1, sample_weight 2.0   (4 pairs)
    swapped role, same name order     y=0, sample_weight 1.0   (8 pairs)
    same role, reversed name order    y=1, sample_weight 1.0   (8 pairs)
    swapped role, reversed name order y=0, sample_weight 2.0   (4 pairs)
The 2.0 : 1.0 weighting locks the "name-order match" shortcut at exactly
50% chance (weighted 8:8:8:8).

Features: the SIGNED difference v(S1) - v(S2) of the two sentences'
sentence-final representations (main analysis, following Denning et al.'s
implementation) and the ABSOLUTE difference |v(S1) - v(S2)| (supplementary
comparison), both after per-dimension z-scoring with COCA corpus unit
statistics (rogue-dimension control). Representations: residual stream
(1536-d, 28 layers) and attention-head outputs (128-d, 336 heads).

Cross-validation: 20-fold joint OOD (4 syntax hold-outs x 5 vocabulary
folds of 10 sets). Each fold trains on 480 pairs (40 sets, 3 sentence
types) and tests on 120 pairs (10 unseen sets, pairs involving the
held-out sentence type) - the test sentence-type COMBINATIONS were never
seen in training.

Classifier: L2 logistic regression with an INNER cross-validated
regularization search (LogisticRegressionCV), identical for heads and
residual, so the 1536-d residual is not unfairly penalized relative to
128-d heads. sample_weight follows the 2.0 : 1.0 scheme above.

Statistics: one-sample t-test over folds vs 50%, Bonferroni across
layers (28) / heads (336). H3: top-1 head per layer vs same-layer residual,
paired Wilcoxon over folds. Permutation control (shuffled labels) on the
residual stream: the pipeline must fall to ~50%.

Usage:
    python src/analysis_h2h3.py --jobs -1          # full run (server)
    python src/analysis_h2h3.py --reps /tmp/reps_pilot.npz --layers 0,13,27 \
        --limit-heads 3 --limit-folds 4 --jobs 1   # smoke test
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA = ROOT / "data" / "stimuli.json"
DEFAULT_REPS = ROOT / "data" / "representations.npz"
DEFAULT_STATS = ROOT / "data" / "rdc_unit_stats.npz"
DEFAULT_OUT = ROOT / "results" / "h2h3_results.json"
DEFAULT_FIGDIR = ROOT / "results" / "figures"

CS_GRID = np.logspace(-2, 2, 5)  # unified C search grid (inner CV)
W_HIGH = 2.0  # weight for the shortcut-consistent quadrants
W_LOW = 1.0
N_VOCAB_FOLDS = 5
# palette (dataviz reference, light surface)
INK, INK_SEC, GRID, BASE, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_STEPS = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
              "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
              "#0e3d7e"]

# pair taxonomy: (type1, role1, type2, role2, y, weight)
PAIR_TABLE = [
    # same role, same name order (y=1, w=2.0)
    ("AS", "R1", "CS", "R1", 1, W_HIGH), ("PS", "R1", "CO", "R1", 1, W_HIGH),
    ("AS", "R2", "CS", "R2", 1, W_HIGH), ("PS", "R2", "CO", "R2", 1, W_HIGH),
    # swapped role, same name order (y=0, w=1.0)
    ("AS", "R1", "PS", "R2", 0, W_LOW), ("AS", "R1", "CO", "R2", 0, W_LOW),
    ("CS", "R1", "PS", "R2", 0, W_LOW), ("CS", "R1", "CO", "R2", 0, W_LOW),
    ("PS", "R1", "AS", "R2", 0, W_LOW), ("PS", "R1", "CS", "R2", 0, W_LOW),
    ("CO", "R1", "AS", "R2", 0, W_LOW), ("CO", "R1", "CS", "R2", 0, W_LOW),
    # same role, reversed name order (y=1, w=1.0)
    ("AS", "R1", "PS", "R1", 1, W_LOW), ("AS", "R1", "CO", "R1", 1, W_LOW),
    ("CS", "R1", "PS", "R1", 1, W_LOW), ("CS", "R1", "CO", "R1", 1, W_LOW),
    ("AS", "R2", "PS", "R2", 1, W_LOW), ("AS", "R2", "CO", "R2", 1, W_LOW),
    ("CS", "R2", "PS", "R2", 1, W_LOW), ("CS", "R2", "CO", "R2", 1, W_LOW),
    # swapped role, reversed name order (y=0, w=2.0)
    ("AS", "R1", "CS", "R2", 0, W_HIGH), ("PS", "R1", "CO", "R2", 0, W_HIGH),
    ("CS", "R1", "AS", "R2", 0, W_HIGH), ("CO", "R1", "PS", "R2", 0, W_HIGH),
]


def fit_logregcv(Xtr, ytr, wtr, Xte, yte, tol=1e-4, seed=0):
    """Standardize on train, inner-CV C search on train, predict test."""
    scaler = StandardScaler()
    Ztr = scaler.fit_transform(Xtr)
    Zte = scaler.transform(Xte)
    clf = LogisticRegressionCV(
        Cs=CS_GRID, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        solver="lbfgs", max_iter=2000, tol=tol, random_state=seed,
    )
    clf.fit(Ztr, ytr, sample_weight=wtr)
    return float(np.mean(clf.predict(Zte) == yte))


def fit_logreg_fixed(Xtr, ytr, Xte, yte, seed=0):
    """Fixed C=1.0 logistic (permutation control only)."""
    scaler = StandardScaler()
    Ztr = scaler.fit_transform(Xtr)
    Zte = scaler.transform(Xte)
    clf = LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000, tol=1e-4,
                             random_state=seed)
    clf.fit(Ztr, ytr)
    return float(np.mean(clf.predict(Zte) == yte))


def task_residual(diff_type, layer, fold_k, tr_idx, te_idx, F, y, w, tol):
    ftr = F[tr_idx, layer]
    fte = F[te_idx, layer]
    if diff_type == "abs":
        ftr, fte = np.abs(ftr), np.abs(fte)
    acc = fit_logregcv(ftr, y[tr_idx], w[tr_idx], fte, y[te_idx], tol=tol)
    return diff_type, layer, fold_k, acc


def task_permutation(layer, fold_k, tr_idx, te_idx, F, y, rng_seed):
    """Shuffled-label control: fixed-C logistic, train labels permuted."""
    rng = np.random.default_rng(rng_seed + fold_k)
    y_perm = y.copy()
    y_perm[tr_idx] = rng.permutation(y[tr_idx])
    acc = fit_logreg_fixed(F[tr_idx, layer], y_perm[tr_idx],
                           F[te_idx, layer], y_perm[te_idx])
    return layer, fold_k, acc


def task_heads(diff_type, layer, fold_k, tr_idx, te_idx, F, y, w, tol):
    accs = []
    for h in range(F.shape[2]):
        ftr = F[tr_idx, layer, h]
        fte = F[te_idx, layer, h]
        if diff_type == "abs":
            ftr, fte = np.abs(ftr), np.abs(fte)
        accs.append(fit_logregcv(ftr, y[tr_idx], w[tr_idx], fte, y[te_idx], tol=tol))
    return diff_type, layer, fold_k, accs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--reps", default=str(DEFAULT_REPS))
    ap.add_argument("--unit-stats", default=str(DEFAULT_STATS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--figdir", default=str(DEFAULT_FIGDIR))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--layers", default=None, help="comma list (smoke tests)")
    ap.add_argument("--limit-heads", type=int, default=None,
                    help="only the first N heads (smoke tests)")
    ap.add_argument("--limit-folds", type=int, default=None,
                    help="only the first N folds (smoke tests)")
    ap.add_argument("--skip-permutation", action="store_true")
    ap.add_argument("--skip-heads-abs", action="store_true",
                    help="skip the slow absolute-difference head probes")
    ap.add_argument("--tol", type=float, default=1e-4,
                    help="lbfgs tolerance (raise to 1e-3 if abs features "
                         "converge slowly)")
    args = ap.parse_args()

    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    reps = np.load(args.reps)
    statsf = np.load(args.unit_stats)

    texts = list(reps["sentence_texts"])
    types = list(reps["sentence_types"])
    roles = list(reps["sentence_roles"])
    set_ids = list(reps["set_ids"])
    n_layers = reps["resid"].shape[1]
    n_heads = reps["head"].shape[2]
    layers = np.arange(n_layers) if args.layers is None else \
        np.array([int(s) for s in args.layers.split(",")])
    heads = range(n_heads if args.limit_heads is None else args.limit_heads)

    # sentence index: (set_id, type, role) -> global index
    sidx = {}
    for i in range(len(texts)):
        sidx[(int(set_ids[i]), types[i], roles[i])] = i

    # build the 24 pairs per set from the taxonomy table (skip sets absent
    # from a partial extraction, e.g. pilots)
    present_sets = [st for st in data["sets"]
                    if all((st["set_id"], s["type"], s["role"]) in sidx
                           for s in st["sentences"])]
    pairs = []  # (i, j, y, weight, set_id)
    for st in present_sets:
        for t1, r1, t2, r2, y, w in PAIR_TABLE:
            i = sidx[(st["set_id"], t1, r1)]
            j = sidx[(st["set_id"], t2, r2)]
            pairs.append((i, j, y, w, st["set_id"]))
    pairs = np.array(pairs)  # [1200, 5]
    y = pairs[:, 2].astype(int)
    w = pairs[:, 3].astype(float)
    pair_sets = pairs[:, 4].astype(int)
    pair_types = np.array([[types[int(i)], types[int(j)]] for i, j in pairs[:, :2]])
    n_pairs = len(pairs)
    print(f"pairs: {n_pairs} (pos {int(y.sum())}, neg {int((1 - y).sum())})", flush=True)

    # 20 joint folds: 4 held-out types x 5 vocab folds (10 sets each).
    # Fold (t, v): train = pairs whose sets are outside vocab fold v AND
    # that do not involve type t (40 sets x 3 types = 480 pairs in the full
    # run); test = pairs from vocab fold v that involve type t (120 pairs).
    # NOTE: folds overlap by design (a pair of types (AS, CS) sits in the
    # test sets of both the AS fold and the CS fold of its vocab fold); each
    # fold is evaluated independently with its own train/test split.
    # Empty folds are dropped so partial extractions (pilots) still work.
    involves_t = {t: (pair_types[:, 0] == t) | (pair_types[:, 1] == t)
                  for t in ["AS", "CS", "PS", "CO"]}
    folds = []  # (t_hold, v, tr_idx, te_idx)
    for t_hold in ["AS", "CS", "PS", "CO"]:
        for v in range(N_VOCAB_FOLDS):
            in_vocab = (pair_sets // 10) == v
            te = in_vocab & involves_t[t_hold]
            tr = ~in_vocab & ~involves_t[t_hold]
            if te.sum() > 0 and tr.sum() > 0:
                folds.append((t_hold, v, np.nonzero(tr)[0], np.nonzero(te)[0]))
    if args.limit_folds:
        folds = folds[: args.limit_folds]
    print(f"folds: {len(folds)}; train/test pairs per fold: "
          f"{[(len(tr), len(te)) for _, _, tr, te in folds]}", flush=True)

    # z-scored pair features (signed; abs computed inside the tasks)
    zres = (reps["resid"] - statsf["residual_mean"][None]) / statsf["residual_sd"][None]
    zhead = (reps["head"] - statsf["head_mean"][None]) / statsf["head_sd"][None]
    F_resid = zres[pairs[:, 0].astype(int)] - zres[pairs[:, 1].astype(int)]  # [1200,28,1536]
    F_head = zhead[pairs[:, 0].astype(int)] - zhead[pairs[:, 1].astype(int)]  # [1200,28,12,128]

    t0 = datetime.now()
    # residual stream: signed + abs
    res_acc = {d: {} for d in ["signed", "abs"]}
    for d in ["signed", "abs"]:
        rows = Parallel(n_jobs=args.jobs)(
            delayed(task_residual)(d, int(l), int(k), folds[k][2], folds[k][3],
                                   F_resid, y, w, args.tol)
            for l in layers for k in range(len(folds))
        )
        for d_, layer, fold, acc in rows:
            res_acc[d_][(layer, fold)] = acc
        print(f"  residual {d}: {datetime.now() - t0}", flush=True)
    # heads: signed + abs (abs is slow on lbfgs; can be skipped)
    head_acc = {d: {} for d in ["signed", "abs"]}  # (layer, fold) -> [n_heads]
    for d in ["signed", "abs"]:
        if d == "abs" and args.skip_heads_abs:
            print("  heads abs: skipped (--skip-heads-abs)", flush=True)
            continue
        rows = Parallel(n_jobs=args.jobs)(
            delayed(task_heads)(d, int(l), int(k), folds[k][2], folds[k][3],
                                F_head, y, w, args.tol)
            for l in layers for k in range(len(folds))
        )
        for d_, layer, fold, accs in rows:
            head_acc[d_][(layer, fold)] = accs
        print(f"  heads {d}: {datetime.now() - t0}", flush=True)

    # permutation control (signed, residual, fixed C)
    perm_acc = {}
    if not args.skip_permutation:
        rows = Parallel(n_jobs=args.jobs)(
            delayed(task_permutation)(int(l), int(k), folds[k][2], folds[k][3],
                                      F_resid, y, 12345)
            for l in layers for k in range(len(folds))
        )
        for layer, fold, acc in rows:
            perm_acc[(layer, fold)] = acc
        print(f"  permutation: {datetime.now() - t0}", flush=True)

    def fold_accs(acc_dict, layer):
        return np.array([acc_dict[(int(layer), k)] for k in range(len(folds))])

    n_folds = len(folds)
    n_resid_tests = len(layers)
    n_head_tests = len(layers) * n_heads
    out = {"metadata": {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(statsf["model"]),
        "n_pairs": n_pairs, "n_folds": n_folds,
        "cv": "20 joint folds (4 held-out sentence types x 5 vocab folds of "
              "10 sets); test pairs involve the unseen type from unseen sets",
        "features": "signed and absolute differences of sentence-final reps, "
                    "COCA z-scored",
        "classifier": "LogisticRegressionCV (lbfgs, Cs=logspace(-2,2,5), "
                      "inner 5-fold stratified, sample_weight 2.0:1.0)",
        "chance": 0.5,
        "stats": "one-sample t-test vs 0.5 over folds, Bonferroni",
        "shortcut": "name-order shortcut locked at 50% by the 2.0:1.0 weights",
    }, "residual": {}, "heads": {}, "h3": {}, "permutation": {}}

    for d in ["signed", "abs"]:
        per_layer = {}
        for l in layers:
            accs = fold_accs(res_acc[d], l)
            t, p = stats.ttest_1samp(accs, 0.5, alternative="greater")
            per_layer[str(l)] = {
                "mean": float(accs.mean()), "sd": float(accs.std(ddof=1)),
                "min": float(accs.min()), "max": float(accs.max()),
                "t": float(t), "p": float(p),
                "p_bonferroni": min(1.0, float(p) * n_resid_tests),
            }
        out["residual"][d] = per_layer

    head_per = {d: {} for d in ["signed", "abs"]}  # (layer, head) -> stats
    for d in ["signed", "abs"]:
        for l in layers:
            for h in heads:
                accs = np.array([head_acc[d][(int(l), k)][h] for k in range(n_folds)])
                t, p = stats.ttest_1samp(accs, 0.5, alternative="greater")
                head_per[d][(int(l), h)] = {
                    "mean": float(accs.mean()), "t": float(t), "p": float(p),
                    "p_bonferroni": min(1.0, float(p) * n_head_tests),
                }
        out["heads"][d] = {f"{l},{h}": head_per[d][(l, h)]
                           for l, h in head_per[d]}
    best = max(head_per["signed"], key=lambda k: head_per["signed"][k]["mean"])
    out["best_head_signed"] = {"layer": best[0], "head": best[1],
                               "mean": head_per["signed"][best]["mean"],
                               "p_bonferroni": head_per["signed"][best]["p_bonferroni"]}

    # H3: top-1 head vs same-layer residual (signed), per layer
    for l in layers:
        resid_fold = fold_accs(res_acc["signed"], l)
        ranked = sorted(heads, key=lambda h: head_per["signed"][(int(l), h)]["mean"],
                        reverse=True)
        top1 = np.array([head_acc["signed"][(int(l), k)][ranked[0]] for k in range(n_folds)])
        top3 = np.array([np.mean([head_acc["signed"][(int(l), k)][h] for h in ranked[:3]])
                         for k in range(n_folds)])
        w1, p1 = stats.wilcoxon(top1 - resid_fold, alternative="greater")
        w3, p3 = stats.wilcoxon(top3 - resid_fold, alternative="greater")
        out["h3"][str(l)] = {
            "residual_mean": float(resid_fold.mean()),
            "top1_head_mean": float(top1.mean()),
            "top3_head_mean": float(top3.mean()),
            "top1_head_id": ranked[0],
            "wilcoxon_top1_vs_resid_p": float(p1),
            "wilcoxon_top3_vs_resid_p": float(p3),
        }

    if perm_acc:
        pm = {str(l): float(fold_accs(perm_acc, l).mean()) for l in layers}
        out["permutation"]["mean_per_layer_fixedC"] = pm
        out["permutation"]["grand_mean"] = float(np.mean(list(pm.values())))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # --- console summary ----------------------------------------------------
    print("\nresidual stream mean acc by layer (signed / abs):")
    for l in layers:
        rs = out["residual"]["signed"][str(l)]
        ra = out["residual"]["abs"][str(l)]
        print(f"  layer {int(l):>2}: {rs['mean']:.1%} / {ra['mean']:.1%} "
              f"(signed p_bonf={rs['p_bonferroni']:.2e})")
    print(f"\nbest head (signed): layer {best[0]}, head {best[1]}, "
          f"acc {head_per['signed'][best]['mean']:.1%} "
          f"(p_bonf={head_per['signed'][best]['p_bonferroni']:.2e})")
    if perm_acc:
        print(f"permutation control grand mean: {out['permutation']['grand_mean']:.1%}")
    print("H3 (top-1 head vs same-layer residual, signed):")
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

    # Fig 1: residual accuracy per layer, signed vs abs + permutation
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axhline(chance, color=INK_SEC, linestyle="--", linewidth=1, zorder=1)
    ax.annotate("chance (50%)", xy=(ls[0], chance), xytext=(4, 7),
                textcoords="offset points", color=INK_SEC, fontsize=8, va="bottom")
    ax.plot(ls, [out["residual"]["signed"][str(l)]["mean"] for l in ls],
            color=BLUE, linewidth=2, marker="o", markersize=3,
            label="signed difference", zorder=3)
    ax.plot(ls, [out["residual"]["abs"][str(l)]["mean"] for l in ls],
            color=ORANGE, linewidth=2, marker="o", markersize=3,
            label="absolute difference", zorder=3)
    if out["permutation"].get("mean_per_layer_fixedC"):
        pm = out["permutation"]["mean_per_layer_fixedC"]
        ax.plot(ls, [pm[str(l)] for l in ls], color=AQUA, linewidth=2,
                marker="o", markersize=3, label="shuffled labels", zorder=3)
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

    # Fig 2: head accuracy heatmap (signed)
    mat = np.full((n_heads, len(ls)), np.nan)
    for l in ls:
        for h in range(n_heads):
            if (l, h) in head_per["signed"]:
                mat[h, ls.index(l)] = head_per["signed"][(l, h)]["mean"]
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

    # Fig 3: H3 - top-1 head vs same-layer residual (signed)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axhline(chance, color=INK_SEC, linestyle="--", linewidth=1, zorder=1)
    ax.plot(ls, [out["h3"][str(l)]["top1_head_mean"] for l in ls],
            color=ORANGE, linewidth=2, marker="o", markersize=3,
            label="best head (128-d)", zorder=3)
    ax.plot(ls, [out["h3"][str(l)]["residual_mean"] for l in ls],
            color=BLUE, linewidth=2, marker="o", markersize=3,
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
