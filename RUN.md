# How to run (full experiment, GPU server recommended)

All scripts auto-detect the device (CUDA if available) and accept
`--device cuda|mps|cpu`. Run from the repo root, in an env created from
`requirements.txt` (Python 3.13):

```bash
# 0. dataset (deterministic; committed at data/stimuli.json, regenerate anytime)
python src/generate_stimuli.py

# 1. unit normalization stats on the COCA corpus (5000 sentences, default;
#    rogue-dimension control, Denning-style; batched, GPU-friendly,
#    embedding output skipped, also collects attention-head stats)
#    NOTE: recompute on the server; the local data/unit_stats.npz is a
#    1000-sentence pilot version
python src/representation_similarity_analysis/normalization_activation_getter.py --device cuda
#    -> data/unit_stats.npz + Qwen-Qwen2.5-1.5B_unit_means/sds.tsv
#    (src/compute_unit_stats.py is an equivalent earlier implementation)

# 2. behavioural check (240 checks = 120 groups x 2 active sentences)
python src/behavioural_check.py --device cuda
#    -> results/behavioural_check.txt

# 3. sentence-final representations (residual + attention head outputs)
python src/extract_representations.py --device cuda
#    -> data/representations.npz (~250 MB, gitignored)

# 4. H1: cosine similarity + Fisher z + Wilcoxon/Bonferroni + bootstrap CIs
python src/analysis_h1.py
#    -> results/h1_results.json + results/figures/h1_similarity.png

# 5. H2/H3: role-pair decoding, 25 corner-block folds, heads vs residual
python src/analysis_h2h3.py --jobs -1
#    -> results/h2h3_results.json + results/figures/h2_residual.png,
#       h2_heads.png, h3_head_vs_residual.png
```

Steps 1-3 need the model (GPU; ~5-15 min total on a T4-class GPU). Steps
4-5 are CPU-side (sklearn/scipy); `--jobs -1` uses all cores.

Pilots (validated locally, base model):
- behavioural check: 40/40 on the first 20 groups (pseudo-likelihood readout)
- H1 direction at layers 1-5: same-syntax > same-roles (p=0.027 uncorrected,
  n=10 pilot groups)
- H2/H3: layer 0 exactly chance; residual 65-97.5% above layer 0; heads
  82.5-95%, mostly above same-layer residual

Notes:
- First run downloads `Qwen/Qwen2.5-1.5B` (~3 GB) to the HF cache
  (`HF_HOME` to relocate).
- `--limit N` (behavioural: groups; extraction: sentences) for smoke tests;
  `analysis_h2h3.py --layers 0,13,27` for a quick subset.
- Reproducibility: stimuli generation is deterministic (SEED=0, recorded in
  stimuli.json); extraction runs in inference mode with `torch.manual_seed(0)`;
  probe/statistics seeds are fixed (random_state=0, rng seed 0).
