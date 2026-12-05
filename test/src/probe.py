"""Linear probes on hidden states (Task 4.2).

Hypothesis (see ../report/experiment_design.md): the sentence-final (period)
hidden state retains linearly decodable information about the identity of the
first-mentioned person (subject).

Analyses, all with leave-one-verb-out (LOOVO) cross-validation (training and
test sentences never share a verb):
  A (main):      final token (position 3, the period) -> subject, all layers
  B (control):   final token -> object, all layers
  C (positions): token position p -> subject, p in 0..3, all layers
                 (p=0, the subject token itself, is the probe sanity check:
                 it must be near-ceiling)

Classifier: sklearn LogisticRegression (multinomial, lbfgs, C=1.0, fixed),
features standardized per (fold, layer, position) on the training fold only.
Chance = 1/8 = 12.5%.

Usage:
    python test/src/probe.py                                # full run
    python test/src/probe.py --hiddens /tmp/smoke.npz --layers 0,13,27 --jobs 1
    python test/src/probe.py --jobs -1                      # GPU server (many cores)
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "data" / "dataset.json"
DEFAULT_HIDDEN = HERE.parent / "data" / "hidden_states.npz"
DEFAULT_OUT = HERE.parent / "results" / "probe_results.json"
DEFAULT_FIGDIR = HERE.parent / "results" / "figures"

C = 1.0  # fixed regularization, not tuned (tuning listed as fuller-study control)

# --- palette (dataviz skill reference palette, light surface) ---------------
INK = "#191919"
INK_SEC = "#666666"
GRID = "#e7e7e7"
BASE = "#c2c2c2"
SURFACE = "#ffffff"
SERIES_SUBJ = "#257de0"  # slot 1 blue
SERIES_OBJ = "#f47230"   # slot 2 orange
BLUE_STEPS = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
              "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
              "#0e3d7e"]


def fit_probe(X_tr, y_tr, X_te, y_te, seed=0):
    """Standardize on train, fit logistic regression, return test accuracy."""
    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(X_tr)
    Z_te = scaler.transform(X_te)
    clf = LogisticRegression(
        solver="lbfgs", C=C, max_iter=2000, tol=1e-4, random_state=seed,
    )
    clf.fit(Z_tr, y_tr)
    return float(np.mean(clf.predict(Z_te) == y_te))


def task_fold_layer(args_common, verb, layer, kind, X, y_subj, y_obj, verbs, verb_idx):
    """One (fold, layer, analysis) fit. Returns (verb, layer, kind, accuracy)."""
    tr = np.nonzero(verbs != verb_idx)[0]
    te = np.nonzero(verbs == verb_idx)[0]
    if kind == "subj":
        feats_tr = X[np.ix_(tr, [layer], [X.shape[2] - 1])][:, 0, 0, :]
        feats_te = X[np.ix_(te, [layer], [X.shape[2] - 1])][:, 0, 0, :]
        y_tr, y_te, target = y_subj[tr], y_subj[te], y_subj
        acc = fit_probe(feats_tr, target[tr], feats_te, target[te])
    elif kind == "obj":
        feats_tr = X[np.ix_(tr, [layer], [X.shape[2] - 1])][:, 0, 0, :]
        feats_te = X[np.ix_(te, [layer], [X.shape[2] - 1])][:, 0, 0, :]
        acc = fit_probe(feats_tr, y_obj[tr], feats_te, y_obj[te])
    else:  # "pos<i>"
        p = int(kind[3:])
        feats_tr = X[np.ix_(tr, [layer], [p])][:, 0, 0, :]
        feats_te = X[np.ix_(te, [layer], [p])][:, 0, 0, :]
        acc = fit_probe(feats_tr, y_subj[tr], feats_te, y_subj[te])
    return verb, layer, kind, acc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--hiddens", default=str(DEFAULT_HIDDEN))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--figdir", default=str(DEFAULT_FIGDIR))
    ap.add_argument("--layers", default=None,
                    help="comma list of layers to probe (default: all)")
    ap.add_argument("--jobs", type=int, default=1, help="joblib n_jobs (-1 = all cores)")
    ap.add_argument("--limit", type=int, default=None,
                    help="use only the first N dataset sentences "
                         "(must match a --limit extraction; smoke tests)")
    args = ap.parse_args()

    with open(args.data, encoding="utf-8") as f:
        dataset = json.load(f)
    names = dataset["metadata"]["names"]
    verbs = dataset["metadata"]["verbs"]
    sentences = dataset["sentences"][: args.limit] if args.limit else dataset["sentences"]
    chance = 1 / len(names)

    z = np.load(args.hiddens)
    X = z["hidden"]  # [n, layers, positions, dim]
    n_layers = X.shape[1]
    n_positions = X.shape[2]
    layers = np.arange(n_layers) if args.layers is None else \
        np.array([int(s) for s in args.layers.split(",")])
    if X.shape[0] != len(sentences):
        raise SystemExit(
            f"hiddens have {X.shape[0]} sentences but dataset has {len(sentences)}; "
            "re-extract hidden states on the current dataset"
        )

    name_to_idx = {n: i for i, n in enumerate(names)}
    verb_to_idx = {v: i for i, v in enumerate(verbs)}
    y_subj = np.array([name_to_idx[s["subject"]] for s in sentences])
    y_obj = np.array([name_to_idx[s["object"]] for s in sentences])
    verbs_arr = np.array([verb_to_idx[s["verb"]] for s in sentences])

    kinds = ["subj", "obj"] + [f"pos{p}" for p in range(n_positions)]
    print(f"probing: {len(verbs)} folds x {len(layers)} layers x {len(kinds)} "
          f"analyses = {len(verbs) * len(layers) * len(kinds)} fits "
          f"(n_jobs={args.jobs}, C={C})", flush=True)

    t0 = datetime.now()
    results = {}  # kind -> {verb: {layer: acc}}
    for kind in kinds:
        results[kind] = {}
        for verb_idx, verb in enumerate(verbs):
            # fit the whole (verb, layer) row in parallel
            row = Parallel(n_jobs=args.jobs)(
                delayed(task_fold_layer)(None, verb, int(layer), kind,
                                         X, y_subj, y_obj, verbs_arr, verb_idx)
                for layer in layers
            )
            for verb_, layer_, kind_, acc in row:
                results[kind_].setdefault(verb_, {})[int(layer_)] = acc
        print(f"  done {kind} ({datetime.now() - t0})", flush=True)

    # --- summaries ----------------------------------------------------------
    def mean_over_folds(kind):
        m = {}
        for layer in layers:
            m[int(layer)] = float(np.mean([results[kind][v][int(layer)]
                                           for v in verbs]))
        return m

    summary = {
        "metadata": {
            "created": datetime.now().isoformat(timespec="seconds"),
            "data": str(Path(args.data).name),
            "hiddens": str(Path(args.hiddens).name),
            "model": str(z["model"]),
            "names": names,
            "verbs": verbs,
            "layers": [int(l) for l in layers],
            "chance": chance,
            "classifier": "LogisticRegression(lbfgs, C=1.0; multinomial multiclass loss, the sklearn 1.9 default)",
            "cv": "leave-one-verb-out (6 folds)",
        },
        "subject_final": {"per_fold": results["subj"], "mean": mean_over_folds("subj")},
        "object_final": {"per_fold": results["obj"], "mean": mean_over_folds("obj")},
        "subject_pos": {
            f"pos{p}": {"per_fold": results[f"pos{p}"], "mean": mean_over_folds(f"pos{p}")}
            for p in range(n_positions)
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    # --- console summary ----------------------------------------------------
    print(f"\nfinal-token decoding accuracy, mean over folds (chance={chance:.1%})")
    print(f"{'layer':>6} {'subject':>9} {'object':>9}")
    for layer in layers:
        print(f"{int(layer):>6} {summary['subject_final']['mean'][int(layer)]:>9.1%} "
              f"{summary['object_final']['mean'][int(layer)]:>9.1%}")
    print("\nposition -> subject accuracy, mean over folds (layer=last)")
    print(f"{'pos':>4} {'token':>8} {'acc':>9}")
    for p in range(n_positions):
        acc = summary["subject_pos"][f"pos{p}"]["mean"][int(layers[-1])]
        print(f"{p:>4} {'n/a':>8} {acc:>9.1%}")

    make_figures(summary, names, verbs, layers, n_positions, args.figdir)


def make_figures(summary, names, verbs, layers, n_positions, figdir):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["system-ui", "-apple-system", "Segoe UI", "DejaVu Sans"],
        "text.color": INK,
        "axes.edgecolor": BASE,
        "axes.labelcolor": INK_SEC,
        "xtick.color": INK_SEC,
        "ytick.color": INK_SEC,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    })
    chance = summary["metadata"]["chance"]
    ls = [int(l) for l in layers]
    subj = [summary["subject_final"]["mean"][l] for l in ls]
    obj = [summary["object_final"]["mean"][l] for l in ls]

    # --- Fig 1: final-token accuracy per layer ------------------------------
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.axhline(chance, color=INK_SEC, linestyle="--", linewidth=1,
               zorder=1)
    ax.annotate(f"chance ({chance:.1%})", xy=(ls[-1], chance),
                xytext=(4, 7), textcoords="offset points",
                color=INK_SEC, fontsize=8, ha="right", va="bottom")
    ax.plot(ls, subj, color=SERIES_SUBJ, linewidth=2, marker="o",
            markersize=3, label="subject (first-mentioned)", zorder=3)
    ax.plot(ls, obj, color=SERIES_OBJ, linewidth=2, marker="o",
            markersize=3, label="object (second-mentioned)", zorder=3)
    ax.annotate("subject", xy=(ls[-1], subj[-1]), xytext=(4, 0),
                textcoords="offset points", color=INK, fontsize=9, va="center")
    ax.annotate("object", xy=(ls[-1], obj[-1]), xytext=(4, 0),
                textcoords="offset points", color=INK, fontsize=9, va="center")
    ax.set_xlabel("layer")
    ax.set_ylabel("decoding accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(list(range(0, max(ls) + 1, 3)))
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    out1 = Path(figdir) / "probe_final_token.png"
    out1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out1, dpi=200)
    plt.close(fig)

    # --- Fig 2: position x layer heatmap (subject decoding) -----------------
    pos_labels = ["subj", "verb", "obj", "."][:n_positions]
    mat = np.array([[summary["subject_pos"][f"pos{p}"]["mean"][l]
                     for l in ls] for p in range(n_positions)])  # [pos, layer]
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_STEPS)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=chance, vmax=1.0,
                   interpolation="nearest")
    ax.set_xticks(range(len(ls)))
    ax.set_xticklabels([str(l) for l in ls])
    ax.set_xlabel("layer")
    ax.set_yticks(range(len(pos_labels)))
    ax.set_yticklabels(pos_labels)
    ax.set_ylabel("token position")
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("subject decoding accuracy", color=INK_SEC, fontsize=8)
    cbar.ax.tick_params(colors=INK_SEC, labelsize=8)
    cbar.outline.set_edgecolor(BASE)
    fig.text(0.99, 0.01, f"lightest = chance ({chance:.1%})", color=INK_SEC,
             fontsize=7, ha="right")
    fig.tight_layout()
    out2 = Path(figdir) / "probe_position_heatmap.png"
    fig.savefig(out2, dpi=200)
    plt.close(fig)

    print(f"Wrote figures to {out1} and {out2}")


if __name__ == "__main__":
    main()
