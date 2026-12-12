# DeCoR candidate research exercise: probing thematic roles in a small language model

Does a 1.5B unidirectional base model know "who's the agent"? We (me, Gemini Neon, GPT Luna, DeepSeek V4.1 Flash, and DeepSeek V4 Pro) probe Qwen2.5-1.5B (base) on controlled sentence quadruples, extending Denning et al. (2026)'s work.

## TL;DR

- Behavioural check (uniform pseudo-likelihood readout): **281/400 = 70.2%**
- Main probe (absolute differences, 20-fold joint OOD): the residual
  stream does not decode thematic roles above chance (peak 51.0%); only
  one attention head is marginally significant (53.9%, Bonferroni)
- Appendix comparison: signed differences decode strongly (residual peak
  71.1%, best head 68.0%), but the order-invariant controls (absolute,
  order-flipped) are at chance — the signed signal is a directional
  artefact of the subtraction convention rather than abstract role
  encoding

## Repository

```
├── src/               # pipeline: generate_stimuli, rogue_dimension_control,
│   │                  #   behavioural_check, extract_representations,
│   │                  #   residual_probe, head_probe, utils,
│   │                  #   make_result_figures
├── data/              # stimuli.json + generated artifacts
├── results/           # per-difference-type JSONs + figures
├── 0_given_task/      # assignment text + starter sanity check
├── z_denning_code/    # Denning et al. paper + code (reference) (This is stored locally and haven't been uploaded)
├── RUN.md             # full run instructions
└── requirements.txt / environment.yml
```

## Environment

Python 3.13; CPU's fine (GPU optional). From `environment.yml`
(`conda env create -f environment.yml`) or `pip install -r requirements.txt`.
First run downloads `Qwen/Qwen2.5-1.5B` (~3 GB) to the HF cache.

## Run

See [RUN.md](RUN.md) for the pipeline (stimuli → COCA unit stats (for
rogue dimension control) → behavioural check → extraction → probes →
figures). Quick start:

```bash
python src/generate_stimuli.py
python src/rogue_dimension_control.py --device cuda   # or CPU
python src/behavioural_check.py --device cuda
python src/extract_representations.py --device cuda
cd src && python residual_probe.py --jobs -1 && python head_probe.py --jobs -1 \
        && python make_result_figures.py
```
