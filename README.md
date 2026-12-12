# DeCoR candidate research exercise: thematic roles in a small language model

Does a 1.5B model trained only on word prediction know "who did what to
whom"? We probe **Qwen2.5-1.5B (base)** on controlled active/passive
sentence quadruples with joint out-of-distribution cross-validation
(unseen sentence types × unseen vocabulary), extending Denning et al.
(2026). Full report: [report/report.pdf](report/report.pdf) (4 pages);
design rationale: [report/experiment_design.md](report/experiment_design.md).

## Headline results

- Behavioural check (pseudo-likelihood readout): **281/400 = 70.2%**
- Attention-head outputs decode role consistency OOD: **best head 68.0%**
  (57/336 heads significant after Bonferroni)
- Residual stream peaks at **71.1%** (layers 13–15): heads extract,
  residual integrates
- The role signal is a **pure direction**: absolute, syntax-centered
  absolute, and order-flipped readouts all at chance <!-- ; shuffled labels 48.6% (permutation control commented out) -->

## Repository

```
├── src/               # pipeline: generate_stimuli, rogue_dimension_control,
│   │                  #   behavioural_check, extract_representations,
│   │                  #   residual_probe, head_probe, utils
├── data/              # stimuli.json + generated artifacts
├── results/           # probe results (JSON) + figures
├── report/            # experiment_design.md + report.tex/pdf
├── 0_given_task/      # assignment text + starter sanity check
├── 0_given_hypothesis_auto/  # earlier pilot experiment (reference)
├── z_denning_code/    # Denning et al. paper + code (reference)
├── RUN.md             # full run instructions
└── requirements.txt / environment.yml
```

## Environment

Python 3.13; CPU suffices (GPU optional). From `environment.yml`
(`conda env create -f environment.yml`) or `pip install -r requirements.txt`.
First run downloads `Qwen/Qwen2.5-1.5B` (~3 GB) to the HF cache.

## Run

See [RUN.md](RUN.md) for the five-step pipeline (stimuli → COCA unit
stats → behavioural check → extraction → probes). Quick start:

```bash
python src/generate_stimuli.py
python src/rogue_dimension_control.py --device cuda   # or CPU
python src/behavioural_check.py --device cuda
python src/extract_representations.py --device cuda
cd src && python residual_probe.py --jobs -1 && python head_probe.py --jobs -1
```
