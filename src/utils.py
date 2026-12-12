"""Shared machinery for the probe analyses (design v2, report/experiment_design.md).

- pair taxonomy with the 2.0:1.0 shortcut-locking weights;
- 20 joint OOD folds (4 held-out sentence types x 5 vocab folds of 10
  sets); folds overlap by design (a pair of types (AS, CS) sits in the
  test sets of both the AS and CS folds of its vocab fold) and each fold
  is evaluated independently with its own train/test split;
- COCA z-scored signed-difference features for the residual stream and
  for attention-head outputs (absolute differences are computed in the
  probe scripts);
- L2 logistic regression with an inner cross-validated C search
  (LogisticRegressionCV), identical for heads and residual, plus a
  fixed-C variant for the permutation control.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "stimuli.json"
DEFAULT_REPS = ROOT / "data" / "representations.npz"
DEFAULT_STATS = ROOT / "data" / "rdc_unit_stats.npz"

CS_GRID = np.logspace(-2, 2, 5)  # unified C search grid (inner CV)
W_HIGH = 2.0  # weight for the shortcut-consistent quadrants
W_LOW = 1.0
N_VOCAB_FOLDS = 5
SENT_TYPES = ["AS", "CS", "PS", "CO"]

# palette (dataviz reference palette, light surface; high contrast)
INK, INK_SEC, GRID, BASE, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE = "#257de0"      # slot 1 blue      (signed / residual)
ORANGE = "#f47230"    # slot 2 orange    (abs / best head)
AQUA = "#00b894"      # slot 3 aqua      (shuffled labels)
OCHRE = "#f2a600"     # slot 4 yellow    (order-flipped)
MAGENTA = "#ee7fac"   # slot 5 magenta   (centered abs)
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


# def fit_logreg_fixed(Xtr, ytr, Xte, yte, seed=0):
#     """Fixed C=1.0 logistic (permutation control only)."""
#     scaler = StandardScaler()
#     Ztr = scaler.fit_transform(Xtr)
#     Zte = scaler.transform(Xte)
#     clf = LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000, tol=1e-4,
#                              random_state=seed)
#     clf.fit(Ztr, ytr)
#     return float(np.mean(clf.predict(Zte) == yte))


def load_experiment(data_path=None, reps_path=None, stats_path=None):
    """Load stimuli, representations and unit stats; return everything the
    probe scripts need, including the pair table and the 20 joint folds.
    Skips sets absent from a partial extraction (pilots)."""
    with open(data_path or str(DEFAULT_DATA), encoding="utf-8") as f:
        data = json.load(f)
    reps = np.load(reps_path or str(DEFAULT_REPS))
    statsf = np.load(stats_path or str(DEFAULT_STATS))

    texts = list(reps["sentence_texts"])
    types = list(reps["sentence_types"])
    roles = list(reps["sentence_roles"])
    set_ids = list(reps["set_ids"])
    sidx = {(int(set_ids[i]), types[i], roles[i]): i for i in range(len(texts))}

    present_sets = [st for st in data["sets"]
                    if all((st["set_id"], s["type"], s["role"]) in sidx
                           for s in st["sentences"])]
    pairs = []  # (i, j, y, weight, set_id)
    for st in present_sets:
        for t1, r1, t2, r2, y, w in PAIR_TABLE:
            pairs.append((sidx[(st["set_id"], t1, r1)], sidx[(st["set_id"], t2, r2)],
                          y, w, st["set_id"]))
    pairs = np.array(pairs)  # [n_pairs, 5]
    y = pairs[:, 2].astype(int)
    w = pairs[:, 3].astype(float)
    pair_sets = pairs[:, 4].astype(int)
    pair_types = np.array([[types[int(i)], types[int(j)]] for i, j in pairs[:, :2]])

    involves_t = {t: (pair_types[:, 0] == t) | (pair_types[:, 1] == t)
                  for t in SENT_TYPES}
    folds = []  # (t_hold, v, tr_idx, te_idx)
    for t_hold in SENT_TYPES:
        for v in range(N_VOCAB_FOLDS):
            in_vocab = (pair_sets // 10) == v
            te = in_vocab & involves_t[t_hold]
            tr = ~in_vocab & ~involves_t[t_hold]
            if te.sum() > 0 and tr.sum() > 0:
                folds.append((t_hold, v, np.nonzero(tr)[0], np.nonzero(te)[0]))

    zres = (reps["resid"] - statsf["residual_mean"][None]) / statsf["residual_sd"][None]
    zhead = (reps["head"] - statsf["head_mean"][None]) / statsf["head_sd"][None]
    F_resid = zres[pairs[:, 0].astype(int)] - zres[pairs[:, 1].astype(int)]
    F_head = zhead[pairs[:, 0].astype(int)] - zhead[pairs[:, 1].astype(int)]
    return dict(data=data, reps=reps, statsf=statsf, pairs=pairs, y=y, w=w,
                folds=folds, F_resid=F_resid, F_head=F_head,
                zres=zres, zhead=zhead, sent_types=types,
                sent_set_ids=[int(s) for s in set_ids],
                n_pairs=len(pairs), n_layers=reps["resid"].shape[1],
                n_heads=reps["head"].shape[2])
