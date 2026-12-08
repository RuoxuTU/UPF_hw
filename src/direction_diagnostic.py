"""Direction-breakdown diagnostic for the signed-difference probe.

Potential confound (identified in review): within every sentence-type
combo, the y=1 (same-role) pairs always subtract in one fixed direction
(t1 - t2), while the y=0 (swapped-role) pairs split 50/50 between the
fixed direction and its reverse. A classifier that only learned "the
syntax-direction sign is positive => y=1, negative => y=0" would reach
100% on y=1 and 50% on y=0 - a weighted ceiling of 75% - without any
role knowledge.

Decisive test: for the TEST pairs of every fold, record each pair's
(label, subtraction direction) and the probe's prediction, then report
accuracy per cell:
  (y=1, dir+)   (y=0, dir+)   (y=0, dir-)
  [there are no (y=1, dir-) pairs by construction]
- pure shortcut hypothesis: (y=0, dir+) ~ 0%, (y=0, dir-) ~ 100%
- role hypothesis:        (y=0, dir+) and (y=0, dir-) both high

We use the same training protocol as residual_probe.py (signed
differences, LogisticRegressionCV, 20 joint OOD folds) and only report
aggregated TEST-pair accuracies.

Usage:
    python src/direction_diagnostic.py --jobs -1 --tol 1e-3
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import utils as pc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_OUT = ROOT / "results" / "direction_diagnostic.json"


def fit_predict(Xtr, ytr, wtr, Xte, seed=0, tol=1e-4):
    scaler = StandardScaler()
    Ztr = scaler.fit_transform(Xtr)
    Zte = scaler.transform(Xte)
    clf = LogisticRegressionCV(
        Cs=pc.CS_GRID, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        solver="lbfgs", max_iter=2000, tol=tol, random_state=seed,
    )
    clf.fit(Ztr, ytr, sample_weight=wtr)
    return clf.predict(Zte).astype(int)


def task(layer, fold_k, tr_idx, te_idx, F, y, w, tol):
    pred = fit_predict(F[tr_idx, layer], y[tr_idx], w[tr_idx],
                       F[te_idx, layer], tol=tol)
    return layer, fold_k, pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--layers", default=None, help="comma list (smoke tests)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    E = pc.load_experiment()
    layers = np.arange(E["n_layers"]) if args.layers is None else \
        np.array([int(s) for s in args.layers.split(",")])
    folds = E["folds"]
    pairs = E["pairs"]
    y = E["y"]
    w = E["w"]

    # canonical direction per combo: the (type1, type2) order used by the
    # y=1 rows of the pair table (every combo has y=1 pairs in one fixed
    # direction only)
    combo_dir = {}
    for t1, r1, t2, r2, yy, ww in pc.PAIR_TABLE:
        key = frozenset((t1, t2))
        if yy == 1:
            combo_dir.setdefault(key, (t1, t2))
    pair_types = np.array([[E["sent_types"][int(i)], E["sent_types"][int(j)]]
                           for i, j in pairs[:, :2]])
    dir_sign = np.array([
        1 if (a, b) == combo_dir[frozenset((a, b))] else 0
        for a, b in pair_types
    ])  # 1 = fixed/canonical direction, 0 = reversed

    t0 = datetime.now()
    rows = Parallel(n_jobs=args.jobs)(
        delayed(task)(int(l), int(k), folds[k][2], folds[k][3],
                      E["F_resid"], y, w, args.tol)
        for l in layers for k in range(len(folds))
    )
    print(f"fits: {datetime.now() - t0}", flush=True)

    # collect test predictions per fold
    pred = {}  # (layer, fold) -> array over test pairs
    for layer, fold_k, p in rows:
        pred[(layer, fold_k)] = p

    out = {"metadata": {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(E["statsf"]["model"]),
        "cells": ["(y=1,dir+)", "(y=0,dir+)", "(y=0,dir-)"],
        "shortcut_ceiling": 0.75,
        "interpretation": ("pure shortcut: (y=0,dir+) ~ 0 and (y=0,dir-) ~ 1; "
                           "role: both y=0 cells high"),
    }, "layers": {}}
    print(f"\n{'layer':>5} {'overall':>8} {'(1,+)':>8} {'(0,+)':>8} {'(0,-)':>8} "
          f"{'shortcut-consistent?':>20}")
    for l in layers:
        ys, ps, ds = [], [], []
        for k in range(len(folds)):
            te_idx = folds[k][3]
            ys.append(y[te_idx])
            ps.append(pred[(int(l), k)])
            ds.append(dir_sign[te_idx])
        ys = np.concatenate(ys)
        ps = np.concatenate(ps)
        ds = np.concatenate(ds)
        overall = (ps == ys).mean()
        cells = {}
        for cell in [(1, 1), (0, 1), (0, 0)]:
            m = (ys == cell[0]) & (ds == cell[1])
            cells[f"y{cell[0]}_d{cell[1]}"] = float((ps[m] == ys[m]).mean()) if m.sum() else np.nan
        c11, c01, c00 = cells["y1_d1"], cells["y0_d1"], cells["y0_d0"]
        shortcut_consistent = "YES" if (c11 > 0.9 and c01 < 0.2 and c00 > 0.9) else "no"
        out["layers"][str(l)] = {"overall": float(overall),
                                 "y1_dir+": c11, "y0_dir+": c01, "y0_dir-": c00}
        print(f"{int(l):>5} {overall:>8.1%} {c11:>8.1%} {c01:>8.1%} {c00:>8.1%} "
              f"{shortcut_consistent:>20}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
