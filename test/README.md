# Experiment version (working directory)

This folder contains the current version of the DeCoR exercise experiment,
organized with the same framework as the repository root:

```
test/
├── README.md              # this file
├── src/                   # our scripts (data generation, behavioural check,
│   │                      #   hidden-state extraction, probes)
│   ├── generate_dataset.py        # builds the minimal-pair dataset
│   ├── behavioural_check.py       # adapted starter sanity check on our data
│   ├── extract_hidden_states.py   # forward passes, saves all-layer hiddens
│   └── probe.py                   # linear probes (logistic regression, LOOVO)
├── data/                  # generated datasets (dataset.json; hidden_states.npz
│   │                      #   is large and regenerable, not committed)
├── results/               # experiment outputs (behavioural_check.txt,
│   │                      #   probe_results.json, figures/)
└── report/                # experiment design (experiment_design.md) and
                           #   the final report
```

- The starter material provided by the DeCoR team lives at the repo root in
  `original/` (the sanity check script was lightly edited to save its output
  to a file).
- Full design rationale (hypothesis, dataset choices, analysis, workflow):
  see [report/experiment_design.md](report/experiment_design.md).
- Final report (results, interpretation, limitations, AI-tool statement):
  [report/report.pdf](report/report.pdf) (source: `report/report.tex`).

## Dataset (already generated and committed)

`data/dataset.json`: 392 sentences = 28 unordered name pairs × 7 verbs × 2 orders.
8 single-token names (gender-balanced) × 7 verbs, all single-token in sentence
context, so every sentence tokenizes to `[subj, verb, obj, .]` (4 tokens).
Regenerate anytime with:

```bash
python test/src/generate_dataset.py
```

## Running the experiment

All scripts auto-detect the device (CUDA if available, else MPS/CPU) and accept
`--device cuda|mps|cpu` explicitly. From the repo root, in the `upf_hw` env:

```bash
# 1. Behavioural check (full run; ~10 s per item on this laptop's CPU,
#    much faster on a GPU server)
python test/src/behavioural_check.py                     # -> test/results/behavioural_check.txt
python test/src/behavioural_check.py --limit 14 --out /tmp/smoke.txt   # smoke test

# 2. Hidden-state extraction (batched forward passes, no chat template)
python test/src/extract_hidden_states.py                 # -> test/data/hidden_states.npz (~270 MB)
python test/src/extract_hidden_states.py --limit 12 --out /tmp/hidden_smoke.npz

# 3. Probes (logistic regression, leave-one-verb-out; parallelize with --jobs -1)
python test/src/probe.py --jobs -1                       # -> test/results/probe_results.json + figures
python test/src/probe.py --hiddens /tmp/hidden_smoke.npz --limit 12 --layers 0,13,27 --jobs 1   # smoke test
```

GPU server notes:

- `pip install -r requirements.txt` from the repo root (the pinned `torch`
  wheel bundles CUDA on Linux). If you prefer a different CUDA/torch build,
  install it manually first, then `pip install -r requirements.txt` still
  pins everything else.
- First run downloads `Qwen/Qwen2.5-1.5B-Instruct` (~3 GB) into the HF cache;
  set `HF_HOME` to control the location.
- Extraction batches by default (`--batch-size 64`); on GPU, raise it (e.g.
  `--batch-size 392`) to make it a single forward pass.
- `probe.py --jobs -1` uses all CPU cores (sklearn fits are CPU-side).
- All scripts print progress with flush, so they are safe to run under
  `nohup ... > run.log 2>&1 &`.

Reproducibility: dataset generation is deterministic (seed recorded in
`dataset.json` metadata). Forward passes run in inference mode with
`torch.manual_seed(0)`; GPU float32 forward passes are deterministic per-op
but run-to-run reproducibility of exact floats is not guaranteed across
devices — the reported accuracies are insensitive to this.
