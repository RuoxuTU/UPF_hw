"""Residual-stream role-pair decoding (design v2).

Probes the full residual stream (1536-d, 28 layers) at the sentence-final
token for whether a sentence PAIR shares or swaps its agent/patient
assignment, with 20 joint OOD folds (unseen sentence type x unseen
vocabulary). Classifier: LogisticRegressionCV (inner 5-fold C search,
2.0:1.0 shortcut-locking sample weights).

Difference types, each stored in its own JSON (results/):
  - standard run:        residual_signed.json  (main comparison) and
                         residual_abs.json    (MAIN result)
  - --flip-train-order:  residual_flipped.json (order-randomization control)
  # - --centered-abs:      residual_centered.json (syntax-mean-centered abs)
  #                          (commented out)

Figures are generated separately from these JSONs by
src/make_result_figures.py (residual_abs.png, residual_comparison.png).

Usage:
    python src/residual_probe.py --jobs -1            # standard run
    python src/residual_probe.py --flip-train-order --jobs -1
    # python src/residual_probe.py --centered-abs --jobs -1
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


# def task_centered_abs(layer, fold_k, tr_idx, te_idx, pairs_idx, stypes, zres,
#                       fold_means, y, w, tol):
#     """Syntax-mean-centered absolute difference probe (leak-safe).
# 
#     Each sentence's z-scored vector is centered by the mean of its sentence
#     type, where the type means are computed on the TRAINING vocab sets of
#     that fold only; the pair feature is the absolute difference of the two
#     centered vectors.
#     """
#     m = fold_means[fold_k]  # {type: [n_layers, hidden]}
# 
#     def feat(pidx):
#         i = pairs_idx[pidx, 0]
#         j = pairs_idx[pidx, 1]
#         mi = np.stack([m[stypes[x]][layer] for x in i])
#         mj = np.stack([m[stypes[x]][layer] for x in j])
#         return np.abs((zres[i, layer] - mi) - (zres[j, layer] - mj))
# 
#     ftr = feat(tr_idx)
#     fte = feat(te_idx)
#     acc = pc.fit_logregcv(ftr, y[tr_idx], w[tr_idx], fte, y[te_idx], tol=tol)
#     return layer, fold_k, acc
# 
# 
# def task_permutation(layer, fold_k, tr_idx, te_idx, F, y, rng_seed):
#     rng = np.random.default_rng(rng_seed + fold_k)
#     y_perm = y.copy()
#     y_perm[tr_idx] = rng.permutation(y[tr_idx])
#     acc = pc.fit_logreg_fixed(F[tr_idx, layer], y_perm[tr_idx],
#                               F[te_idx, layer], y_perm[te_idx])
#     return layer, fold_k, acc


def layer_stats(acc_dict, layers, folds, n_tests):
    out = {}
    for l in layers:
        accs = np.array([acc_dict[(int(l), k)] for k in range(len(folds))])
        t, p = stats.ttest_1samp(accs, 0.5, alternative="greater")
        out[str(l)] = {
            "mean": float(accs.mean()), "sd": float(accs.std(ddof=1)),
            "min": float(accs.min()), "max": float(accs.max()),
            "t": float(t), "p": float(p),
            "p_bonferroni": min(1.0, float(p) * n_tests),
        }
    return out


def base_metadata(E, n_folds, extra_features=None):
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(E["statsf"]["model"]),
        "n_pairs": E["n_pairs"], "n_folds": n_folds,
        "cv": "20 joint folds (4 held-out sentence types x 5 vocab folds)",
        "features": extra_features or "signed differences, COCA z-scored",
        "classifier": "LogisticRegressionCV (lbfgs, Cs=logspace(-2,2,5), "
                      "inner 5-fold, sample_weight 2.0:1.0)",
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
    ap.add_argument("--limit-folds", type=int, default=None)
    # ap.add_argument("--skip-permutation", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--flip-train-order", action="store_true",
                    help="order-randomization control: negate a random half "
                         "of the training pairs' signed features per fold "
                         "(signed probe only; abs skipped)")
    # ap.add_argument("--centered-abs", action="store_true",
    #                 help="syntax-mean-centering control: remove each sentence "
    #                      "type's training-set mean before the absolute-"
    #                      "difference readout (leak-safe; dedicated run)")
    args = ap.parse_args()

    E = pc.load_experiment(args.data, args.reps, args.unit_stats)
    layers = np.arange(E["n_layers"]) if args.layers is None else \
        np.array([int(s) for s in args.layers.split(",")])
    folds = E["folds"][: args.limit_folds] if args.limit_folds else E["folds"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"pairs: {E['n_pairs']} (pos {int(E['y'].sum())}, neg "
          f"{int((1 - E['y']).sum())}); folds: {len(folds)}", flush=True)

    # ---------- centered-abs mode ------------------------------------------
#     if args.centered_abs:
#         pairs_idx = E["pairs"][:, :2].astype(int)
#         stypes = np.array(E["sent_types"])
#         zres = E["zres"]
#         sent_sets = np.array(E["sent_set_ids"])
#         t0 = datetime.now()
#         fold_means = {}
#         for k, (t_hold, v, tr_idx, te_idx) in enumerate(folds):
#             in_train_vocab = ~((sent_sets // 10) == v)
#             m = {}
#             for t in pc.SENT_TYPES:
#                 idx = np.nonzero(in_train_vocab & (stypes == t))[0]
#                 m[t] = zres[idx].mean(axis=0)
#             fold_means[k] = m
#         rows = Parallel(n_jobs=args.jobs)(
#             delayed(task_centered_abs)(int(l), int(k), folds[k][2], folds[k][3],
#                                        pairs_idx, stypes, zres, fold_means,
#                                        E["y"], E["w"], args.tol)
#             for l in layers for k in range(len(folds))
#         )
#         acc = {}
#         for layer, fold_k, a in rows:
#             acc[(layer, fold_k)] = a
#         print(f"  centered abs: {datetime.now() - t0}", flush=True)
#         out = {"metadata": base_metadata(
#                    E, len(folds),
#                    "absolute difference of syntax-mean-centered residuals; "
#                    "type means estimated on the training vocab sets only "
#                    "(leak-safe)"),
#                "centered_abs": layer_stats(acc, layers, folds, len(layers))}
#         with open(out_dir / "residual_centered.json", "w", encoding="utf-8") as f:
#             json.dump(out, f, indent=2)
#         print_summary(out["centered_abs"], layers, "centered abs")
#         print(f"Wrote {out_dir / 'residual_centered.json'}")
#         return
# 
#     # ---------- standard / flip mode ---------------------------------------
    t0 = datetime.now()
    diffs = ["signed"] if args.flip_train_order else ["signed", "abs"]
    flip_seed = 999 if args.flip_train_order else None
    res_acc = {d: {} for d in ["signed", "abs"]}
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

    # perm_acc = {}
    # if not args.skip_permutation and not args.flip_train_order:
    #     rows = Parallel(n_jobs=args.jobs)(
    #         delayed(task_permutation)(int(l), int(k), folds[k][2], folds[k][3],
    #                                   E["F_resid"], E["y"], 12345)
    #         for l in layers for k in range(len(folds))
    #     )
    #     for layer, fold, acc in rows:
    #         perm_acc[(layer, fold)] = acc
    #     print(f"  permutation: {datetime.now() - t0}", flush=True)

    if args.flip_train_order:
        out = {"metadata": base_metadata(
                   E, len(folds),
                   "signed differences with a random half of the TRAINING "
                   "pairs negated per fold (subtraction-order randomization)"),
               "signed": layer_stats(res_acc["signed"], layers, folds, len(layers))}
        out["metadata"]["order_flipped"] = True
        with open(out_dir / "residual_flipped.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print_summary(out["signed"], layers, "signed (order-flipped)")
        print(f"Wrote {out_dir / 'residual_flipped.json'}")
        return

    out_signed = {"metadata": base_metadata(E, len(folds)),
                  "signed": layer_stats(res_acc["signed"], layers, folds, len(layers))}
    #                   "permutation": {}}   # (commented out)
    out_abs = {"metadata": base_metadata(E, len(folds),
                                         "absolute differences, COCA z-scored"),
               "abs": layer_stats(res_acc["abs"], layers, folds, len(layers))}
    # if perm_acc:
    #     per_layer = {str(l): float(np.mean([perm_acc[(int(l), k)]
    #                                         for k in range(len(folds))]))
    #                  for l in layers}
    #     out_signed["permutation"]["mean_per_layer_fixedC"] = per_layer
    #     out_signed["permutation"]["grand_mean"] = float(np.mean(list(per_layer.values())))
    with open(out_dir / "residual_signed.json", "w", encoding="utf-8") as f:
        json.dump(out_signed, f, indent=2)
    with open(out_dir / "residual_abs.json", "w", encoding="utf-8") as f:
        json.dump(out_abs, f, indent=2)

    print_summary(out_signed["signed"], layers, "signed")
    print_summary(out_abs["abs"], layers, "abs")
    # if perm_acc:
    #     print(f"permutation control grand mean: "
    #           f"{out_signed['permutation']['grand_mean']:.1%}")
    print(f"Wrote {out_dir / 'residual_signed.json'} and "
          f"{out_dir / 'residual_abs.json'}")


def print_summary(accs, layers, label):
    print(f"\nresidual {label} mean acc by layer:")
    for l in layers:
        r = accs[str(l)]
        print(f"  layer {int(l):>2}: {r['mean']:.1%} (p_bonf={r['p_bonferroni']:.2e})")


if __name__ == "__main__":
    main()
