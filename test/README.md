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

- The original starter material stays unmodified at the repo root in `starter/`.
- The baseline sanity check output stays at the repo root in `results/`.
- Full design rationale (hypothesis, dataset choices, analysis, workflow):
  see [report/experiment_design.md](report/experiment_design.md).
