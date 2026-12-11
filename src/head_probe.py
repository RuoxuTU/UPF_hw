"""Attention-head-output role-pair decoding (design v2).

Probes each attention head's sentence-final OUTPUT vector (128-d, 12 heads
x 28 layers, the o_proj input) for whether a sentence PAIR shares or swaps
its agent/patient assignment, with 20 joint OOD folds (unseen sentence
type x unseen vocabulary). Classifier: LogisticRegressionCV (inner 5-fold
C search, 2.0:1.0 shortcut-locking sample weights) - the same protocol as
residual_probe.py.

Difference types, each stored in its own JSON (results/):
  - standard run:        heads_signed.json (also carries the H3
                         head-vs-residual comparison and best-head summary)
                         and heads_abs.json (MAIN result)
  - --flip-train-order:  heads_flipped.json (order-randomization control)
  - --centered-abs:      heads_centered.json (syntax-mean-centered abs)

Figures are generated separately from these JSONs by
src/make_result_figures.py (head_heatmap_{signed,abs,flipped,centered}.png,
head_vs_residual.png).

Usage:
    python src/head_probe.py --jobs -1            # standard run
    python src/head_probe.py --flip-train-order --jobs -1
    python src/head_probe.py --centered-abs --jobs -1
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats

import utils as pc

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"


def task_heads(diff_type, layer, fold_k, tr_idx, te_idx, F, y, w, tol,
               flip_seed=None):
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


def head_stats(acc, layers, heads, n_folds):
    n_head_tests = len(layers) * len(heads)
    out = {}
    for l in layers:
        for h in heads:
            accs = np.array([acc[(int(l), k)][h] for k in range(n_folds)])
            t, p = stats.ttest_1samp(accs, 0.5, alternative="greater")
            out[(int(l), h)] = {
                "mean": float(accs.mean()), "t": float(t), "p": float(p),
                "p_bonferroni": min(1.0, float(p) * n_head_tests),
            }
    return out


def base_metadata(E, n_folds, features):
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(E["statsf"]["model"]),
        "n_pairs": E["n_pairs"], "n_folds": n_folds,
        "cv": "20 joint folds (4 held-out sentence types x 5 vocab folds)",
        "features": features,
        "classifier": "LogisticRegressionCV (same protocol as residual_probe)",
        "chance": 0.5,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(pc.DEFAULT_DATA))
    ap.add_argument("--reps", default=str(pc.DEFAULT_REPS))
    ap.add_argument("--unit-stats", default=str(pc.DEFAULT_STATS))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"pairs: {E['n_pairs']}; folds: {len(folds)}; heads: {len(heads)}",
          flush=True)

    # ---------- centered-abs mode ------------------------------------------
    if args.centered_abs:
        pairs_idx = E["pairs"][:, :2].astype(int)
        stypes = np.array(E["sent_types"])
        zhead = E["zhead"]
        sent_sets = np.array(E["sent_set_ids"])
        t0 = datetime.now()
        fold_means = {}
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
        hs = head_stats(acc, layers, heads, len(folds))
        best = max(hs, key=lambda k: hs[k]["mean"])
        out = {"metadata": base_metadata(
                   E, len(folds),
                   "absolute difference of syntax-mean-centered head outputs; "
                   "type means estimated on the training vocab sets only "
                   "(leak-safe)"),
               "heads": {f"{l},{h}": hs[(l, h)] for l, h in hs},
               "best_head_centered": {"layer": best[0], "head": best[1],
                                      "mean": hs[best]["mean"],
                                      "p_bonferroni": hs[best]["p_bonferroni"]}}
        with open(out_dir / "heads_centered.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        accs_all = [v["mean"] for v in hs.values()]
        n_sig = sum(1 for v in hs.values() if v["p_bonferroni"] < 0.05)
        print(f"\ncentered heads: mean {np.mean(accs_all):.1%}, range "
              f"{min(accs_all):.1%}-{max(accs_all):.1%}, sig: {n_sig}/{len(hs)}")
        print(f"best centered head: layer {best[0]}, head {best[1]}, "
              f"acc {hs[best]['mean']:.1%} (p_bonf={hs[best]['p_bonferroni']:.2e})")
        print(f"Wrote {out_dir / 'heads_centered.json'}")
        return

    # ---------- standard / flip mode ---------------------------------------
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

    n_folds = len(folds)
    hs = head_stats(head_acc["signed"], layers, heads, n_folds)
    best = max(hs, key=lambda k: hs[k]["mean"])

    if args.flip_train_order:
        out = {"metadata": base_metadata(
                   E, n_folds,
                   "signed differences with a random half of the TRAINING "
                   "pairs negated per fold (subtraction-order randomization)"),
               "heads": {f"{l},{h}": hs[(l, h)] for l, h in hs},
               "best_head_flipped": {"layer": best[0], "head": best[1],
                                     "mean": hs[best]["mean"],
                                     "p_bonferroni": hs[best]["p_bonferroni"]}}
        out["metadata"]["order_flipped"] = True
        with open(out_dir / "heads_flipped.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        accs_all = [v["mean"] for v in hs.values()]
        n_sig = sum(1 for v in hs.values() if v["p_bonferroni"] < 0.05)
        print(f"\nflipped heads: mean {np.mean(accs_all):.1%}, range "
              f"{min(accs_all):.1%}-{max(accs_all):.1%}, sig: {n_sig}/{len(hs)}")
        print(f"Wrote {out_dir / 'heads_flipped.json'}")
        return

    # head-vs-residual comparison (signed): top-1 head vs same-layer residual
    comp = {}
    for l in layers:
        resid_fold = np.array([resid_acc[(int(l), k)] for k in range(n_folds)])
        ranked = sorted(heads, key=lambda h: hs[(int(l), h)]["mean"], reverse=True)
        top1 = np.array([head_acc["signed"][(int(l), k)][ranked[0]]
                         for k in range(n_folds)])
        top3 = np.array([np.mean([head_acc["signed"][(int(l), k)][h]
                                  for h in ranked[:3]]) for k in range(n_folds)])
        w1, p1 = stats.wilcoxon(top1 - resid_fold, alternative="greater")
        w3, p3 = stats.wilcoxon(top3 - resid_fold, alternative="greater")
        comp[str(l)] = {
            "residual_mean": float(resid_fold.mean()),
            "top1_head_mean": float(top1.mean()),
            "top3_head_mean": float(top3.mean()),
            "top1_head_id": ranked[0],
            "wilcoxon_top1_vs_resid_p": float(p1),
            "wilcoxon_top3_vs_resid_p": float(p3),
        }

    out_signed = {"metadata": base_metadata(
                      E, n_folds,
                      "signed differences of head outputs, COCA z-scored"),
                  "heads": {f"{l},{h}": hs[(l, h)] for l, h in hs},
                  "best_head_signed": {"layer": best[0], "head": best[1],
                                       "mean": hs[best]["mean"],
                                       "p_bonferroni": hs[best]["p_bonferroni"]},
                  "compare_head_residual": comp}
    with open(out_dir / "heads_signed.json", "w", encoding="utf-8") as f:
        json.dump(out_signed, f, indent=2)

    if head_acc["abs"]:
        hs_abs = head_stats(head_acc["abs"], layers, heads, n_folds)
        out_abs = {"metadata": base_metadata(
                       E, n_folds,
                       "absolute differences of head outputs, COCA z-scored"),
                   "heads": {f"{l},{h}": hs_abs[(l, h)] for l, h in hs_abs}}
        with open(out_dir / "heads_abs.json", "w", encoding="utf-8") as f:
            json.dump(out_abs, f, indent=2)

    accs_all = [v["mean"] for v in hs.values()]
    n_sig = sum(1 for v in hs.values() if v["p_bonferroni"] < 0.05)
    print(f"\nbest head (signed): layer {best[0]}, head {best[1]}, "
          f"acc {hs[best]['mean']:.1%} (p_bonf={hs[best]['p_bonferroni']:.2e}); "
          f"{n_sig}/{len(hs)} heads significant")
    print("H3 (top-1 head vs same-layer residual, signed):")
    for l in layers:
        h = comp[str(l)]
        print(f"  layer {int(l):>2}: head {h['top1_head_mean']:.1%} vs resid "
              f"{h['residual_mean']:.1%} (p={h['wilcoxon_top1_vs_resid_p']:.3f})")
    print(f"Wrote {out_dir / 'heads_signed.json'} and "
          f"{out_dir / 'heads_abs.json'}")


if __name__ == "__main__":
    main()
