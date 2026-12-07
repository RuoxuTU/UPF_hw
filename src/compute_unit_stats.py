"""Compute per-unit normalization statistics on an external corpus.

Follows Denning et al.: hidden-unit activations are z-scored with means/SDs
estimated on 5,000 sentences from an external corpus (COCA), NOT on the
experimental stimuli - this controls "rogue dimensions" (units with extreme
activations that distort cosine geometry) without washing out stimulus-driven
variance (Timkey & van Schijndel 2021).

The COCA sentence file ships with the Denning archive
(denning_code/t4raz-osfstorage-archive/Data/coca_test_from_r.csv).

Outputs data/unit_stats.npz:
    residual_mean/sd [n_layers, hidden]     for the residual stream
    head_mean/sd     [n_layers, n_heads, head_dim]  for attention head outputs
Both are computed from the same corpus pass (head units from the o_proj
input at every position of every token).

Usage:  python src/compute_unit_stats.py
"""

import argparse
import csv
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_CORPUS = ROOT / "denning_code" / "t4raz-osfstorage-archive" / "Data" / "coca_test_from_r.csv"
DEFAULT_OUT = ROOT / "data" / "unit_stats.npz"
MODEL = "Qwen/Qwen2.5-1.5B"
SEED = 0
N_SENTENCES = 5000
MAX_TOKENS = 512


def pick_device(arg):
    if arg:
        return arg
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-sentences", type=int, default=N_SENTENCES)
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu":
        torch.set_num_threads(4)
    random.seed(SEED)
    torch.manual_seed(SEED)

    with open(args.corpus, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        col = "sentences" if "sentences" in (reader.fieldnames or []) else (reader.fieldnames or [""])[0]
        sentences = [row[col] for row in reader
                     if isinstance(row.get(col), str) and 2 < len(row[col]) < 400]
    if len(sentences) > args.n_sentences:
        sentences = random.sample(sentences, args.n_sentences)
    print(f"corpus sentences sampled: {len(sentences)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval().to(device)
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    n_heads = model.config.num_attention_heads
    head_dim = hidden // n_heads

    # accumulate sums and sumsq for residual units and head units
    resid_sum = np.zeros((n_layers, hidden), dtype=np.float64)
    resid_sq = np.zeros((n_layers, hidden), dtype=np.float64)
    head_sum = np.zeros((n_layers, n_heads, head_dim), dtype=np.float64)
    head_sq = np.zeros((n_layers, n_heads, head_dim), dtype=np.float64)
    n_tokens = 0

    oproj_inputs = {}

    def make_hook(layer_idx):
        def hook(module, args):
            oproj_inputs[layer_idx] = args[0].detach()  # [b, s, hidden]
        return hook

    handles = [model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_hook(l))
               for l in range(n_layers)]

    t0 = datetime.now()
    try:
        with torch.inference_mode():
            for i in range(0, len(sentences), args.batch_size):
                batch = sentences[i : i + args.batch_size]
                enc = tokenizer(batch, return_tensors="pt", padding=True,
                                truncation=True, max_length=MAX_TOKENS)
                mask = enc["attention_mask"]
                out = model(enc["input_ids"].to(device), attention_mask=mask.to(device),
                            output_hidden_states=True, use_cache=False)
                mask_np = mask.numpy().astype(np.float64)  # [b, s]
                n_tokens += int(mask_np.sum())
                for l in range(n_layers):
                    # hidden_states[0] is the embedding output; index l+1 is layer l
                    h = out.hidden_states[l + 1].float().cpu().numpy()  # [b, s, hidden]
                    w = mask_np[:, :, None]
                    resid_sum[l] += (h * w).sum(axis=(0, 1))
                    resid_sq[l] += (h ** 2 * w).sum(axis=(0, 1))
                    hp = oproj_inputs[l].float().cpu().numpy()  # [b, s, hidden]
                    hp = hp.reshape(hp.shape[0], hp.shape[1], n_heads, head_dim)
                    w4 = mask_np[:, :, None, None]  # [b, s, 1, 1]
                    head_sum[l] += (hp * w4).sum(axis=(0, 1))
                    head_sq[l] += (hp ** 2 * w4).sum(axis=(0, 1))
                if (i // args.batch_size) % 25 == 0:
                    print(f"  [{datetime.now():%H:%M:%S}] {min(i + args.batch_size, len(sentences))}/{len(sentences)} sentences", flush=True)
    finally:
        for hdl in handles:
            hdl.remove()

    def mean_sd(s, sq, n):
        mean = s / n
        var = sq / n - mean ** 2
        var = np.maximum(var, 0.0)
        sd = np.sqrt(var * n / (n - 1))  # sample SD (ddof=1), as in Denning et al.
        return mean.astype(np.float32), sd.astype(np.float32)

    rm, rsd = mean_sd(resid_sum, resid_sq, n_tokens)
    hm, hsd = mean_sd(head_sum, head_sq, n_tokens)
    np.savez(
        args.out,
        residual_mean=rm, residual_sd=rsd,
        head_mean=hm, head_sd=hsd,
        n_sentences=len(sentences), n_tokens=n_tokens,
        model=args.model, seed=SEED,
        created=datetime.now().isoformat(timespec="seconds"),
    )
    print(f"wall time: {datetime.now() - t0}", flush=True)
    print(f"Wrote unit stats ({n_tokens} tokens) to {args.out}", flush=True)


if __name__ == "__main__":
    main()
