# DeCoR candidate research exercise: argument representation in language models

Investigation of how a small language model internally distinguishes role-reversed
minimal pairs such as *"Alice likes Bob."* vs. *"Bob likes Alice."*, building on the
behavioural sanity check provided by the DeCoR team (see `starter/`).

## Repository structure

```
├── README.md              # this file
├── requirements.txt       # exact pip dependency pins
├── environment.yml        # conda environment definition
├── starter/               # original material provided by the DeCoR team (unmodified)
│   ├── decor_homework_outline.txt   # assignment text
│   └── binding_sanity_check.py      # behavioural sanity check
├── results/               # baseline sanity check output (starter script)
└── test/                  # our experiment (same framework: src/data/results/report)
    ├── README.md          # experiment run instructions (incl. GPU server notes)
    ├── src/               # generate_dataset, behavioural_check,
    │   │                  #   extract_hidden_states, probe
    ├── data/              # generated datasets
    ├── results/           # experiment outputs
    └── report/            # experiment design + final report
```

## Environment setup

Tested on **macOS (Apple Silicon), CPU only**, with **Python 3.13.18**.
The sanity check runs in a few minutes on CPU; no GPU is required.

**Option A — from the conda definition:**

```bash
conda env create -f environment.yml
conda activate upf_hw
```

**Option B — into an existing conda env:**

```bash
conda create -n upf_hw python=3.13 pip
conda activate upf_hw
pip install -r requirements.txt
```

## Running the sanity check

```bash
python starter/binding_sanity_check.py
```

On first run, `transformers` downloads `Qwen/Qwen2.5-1.5B-Instruct` (~3 GB) from the
HuggingFace Hub into `~/.cache/huggingface`. Set `HF_HOME` to change the cache location.

The script generates 18 minimal pairs (4 names × 3 verbs), asks "Who \<verb\> the other
person?" for each sentence and its role-reversed partner, and reports per-item
correctness and overall accuracy by comparing next-token probabilities of the two names.

## Notes

- The model is loaded in `float32`; script limits inference to 4 threads.
- Versions in `requirements.txt` were exported from the tested environment
  (`pip freeze`) to guarantee reproducibility.
