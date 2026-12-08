# How to run (design v2)

All scripts auto-detect the device (CUDA if available) and accept
`--device cuda|mps|cpu`. Run from the repo root, in an env created from
`requirements.txt` (Python 3.13). Design rationale: `report/experiment_design.md`.

```bash
# 0. dataset (deterministic, SEED=0; committed at data/stimuli.json,
#    regenerate anytime): 50 sets x (4 types x 2 roles) = 400 sentences
python src/generate_stimuli.py

# 1. unit normalization stats on the COCA corpus (1,000 sentences sampled,
#    rogue-dimension control, Denning-style; batched, GPU-friendly,
#    embedding output skipped; also collects attention-head stats)
#    NOTE: recompute on the server; the local data/rdc_unit_stats.npz is a
#    1000-sentence pilot version
python src/rogue_dimension_control.py --device cuda
#    -> data/rdc_unit_stats.npz + Qwen-Qwen2.5-1.5B_unit_means/sds.tsv

# 2. behavioural check: all 4 sentence types, 400 checks
#    (construction-matched pseudo-likelihood readout; pilot 78/80 = 97.5%)
python src/behavioural_check.py --device cuda
#    -> results/behavioural_check.txt

# 3. sentence-final representations (residual + attention-head outputs)
python src/extract_representations.py --device cuda
#    -> data/representations.npz (~230 MB, gitignored)

# 4a. residual-stream probe: signed vs absolute differences + permutation.
#     Run from src/ so the utils module is importable in the joblib workers.
#     Controls (recommended):
#       python residual_probe.py --jobs -1 --flip-train-order \
#           --out ../results/residual_probe_flipped.json
#       (random half of training pairs negated; observed 45-52%)
#       python residual_probe.py --centered-abs --jobs -1 \
#           --out ../results/residual_probe_centered_abs.json
#       (syntax-mean-centered abs diff, leak-safe; observed 43-51%)
#       python head_probe.py --centered-abs --jobs -1 \
#           --out ../results/head_probe_centered_abs.json
#       (same on heads; observed mean 49.3%, best 56.7%)
cd src
python residual_probe.py --jobs -1
#    -> ../results/residual_probe_results.json + ../results/figures/residual_probe.png

# 4b. head-output probe + best-head-vs-residual comparison (--skip-heads-abs
#     halves the runtime; absolute features are at chance anyway)
python head_probe.py --jobs -1
#    -> ../results/head_probe_results.json + ../results/figures/head_probe_heatmap.png,
#       head_vs_residual.png
```

Notes:
- First run downloads `Qwen/Qwen2.5-1.5B` (~3 GB) to the HF cache
  (`HF_HOME` to relocate).
- Smoke tests: `--limit` (behavioural: sets; extraction: sentences),
  `residual_probe.py --layers 0,13,27 --limit-folds 4` and
  `head_probe.py --layers 0,13,27 --limit-heads 3 --limit-folds 4`.
- Reproducibility: stimuli generation deterministic (SEED=0); unit-stat
  corpus sampling SEED=0; extraction `torch.manual_seed(0)`; classifier
  and inner-CV seeds fixed (random_state=0). GPU float32 forwards may
  differ in last bits across devices; accuracies are insensitive to this.
