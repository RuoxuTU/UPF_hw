# How to run

All scripts auto-detect the device (CUDA if available) and accept
`--device cuda|mps|cpu`. Run from the repo root, in an env created from
`requirements.txt` (Python 3.13). Design rationale: `report/experiment_design.md`.

```bash
# 0. dataset (deterministic, SEED=0; committed at data/stimuli.json,
#    regenerate anytime): 50 sets x (4 types x 2 roles) = 400 sentences
python src/generate_stimuli.py

# 1. unit normalization stats on the COCA corpus (1,000 sentences
#    sampled, 888 kept after length filtering)
python src/rogue_dimension_control.py --device cuda
#    -> data/rdc_unit_stats.npz + Qwen-Qwen2.5-1.5B_unit_means/sds.tsv

# 2. behavioural check: all 4 sentence types, 400 checks; uniform
#    pseudo-likelihood readout ("X is the one who <verb> the other
#    person."); full run 281/400 = 70.2%
python src/behavioural_check.py --device cuda
#    -> results/behavioural_check.txt

# 3. sentence-final representations (residual + attention-head outputs)
python src/extract_representations.py --device cuda
#    -> data/representations.npz (~230 MB, gitignored)

# 4. probes (each difference type stored in its own JSON; run from src/
#    so the utils module is importable in the joblib workers)
cd src
python residual_probe.py --jobs -1
#    -> ../results/residual_signed.json + residual_abs.json  (abs = main)
python head_probe.py --jobs -1
#    -> ../results/heads_signed.json + heads_abs.json       (abs = main)
python residual_probe.py --flip-train-order --jobs -1
#    -> ../results/residual_flipped.json                    (appendix control)
python head_probe.py --flip-train-order --jobs -1
#    -> ../results/heads_flipped.json                       (appendix control)
#    (the syntax-mean-centered variant and the permutation control are
#     commented out in the scripts)

# 4b. figures (from the JSONs above)
python make_result_figures.py
#    -> ../results/figures/residual_abs.png (main),
#       residual_comparison.png (three-way comparison),
#       head_heatmap_{signed,abs,flipped}.png, head_vs_residual.png
```

Notes:
- First run downloads `Qwen/Qwen2.5-1.5B` (~3 GB) to the HF cache
  (`HF_HOME` to relocate).
- Smoke tests: `--limit` (behavioural: sets; extraction: sentences),
  `residual_probe.py --layers 0,13,27 --limit-folds 4` and
  `head_probe.py --layers 0,13,27 --limit-heads 3 --limit-folds 4`.
- Reproducibility: stimuli generation deterministic (SEED=0); unit-stat
  corpus sampling SEED=0; extraction `torch.manual_seed(0)`; classifier
  and inner-CV seeds fixed (random_state=0).
- Indices in the result JSONs are 0-based (layers 0-27, heads 0-11);
  figure axes and the report use 1-based numbering.
