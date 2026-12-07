"""Per-unit normalization statistics on an external corpus (rogue-dimension
control), following Denning et al.'s design (their script of the same name).

Hidden-unit activations are z-scored with means/SDs estimated on 5,000
sentences from an external corpus (COCA), NOT on the experimental stimuli -
this controls "rogue dimensions" (units with extreme activations that distort
cosine geometry) without washing out stimulus-driven variance (Timkey & van
Schijndel 2021).

Differences from the Denning original (adapted for Qwen2.5-1.5B on GPU):
  - batched forward passes (padding + attention-mask weighting) instead of
    5,000 single-sentence passes; batch size is a CLI argument;
  - statistics are accumulated incrementally (sum / sum-of-squares), so the
    full activation tensor is never materialized (the original cat
    would need ~18 GB for Qwen's 1536 hidden units);
  - the embedding output (hidden_states[0]) is skipped: rows 0..27
    correspond to transformer layers 0..27;
  - attention-head output statistics are also collected (input to each
    layer's o_proj, reshaped [n_heads, head_dim]) so the probing analyses
    can normalize head outputs the same way;
  - deterministic (SEED=0) corpus sampling.

Outputs (data/):
  unit_stats.npz                    residual + head means/SDs (pipeline input)
  Qwen2.5-1.5B_unit_means.tsv        residual means only (Denning-style)
  Qwen2.5-1.5B_unit_sds.tsv          residual SDs only   (Denning-style)

Usage:
  python src/representation_similarity_analysis/normalization_activation_getter.py
  python src/representation_similarity_analysis/normalization_activation_getter.py --batch-size 128 --device cuda
"""

import argparse
import csv
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = ROOT / "data" / "coca_test_from_r.csv"
OUT_NPZ = ROOT / "data" / "unit_stats.npz"
MODEL_NAME = "Qwen/Qwen2.5-1.5B"
SEED = 0
N_SENTENCES = 5000
MAX_TOKENS = 512


def pick_device(arg):
    if arg:
        return arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--out", default=str(OUT_NPZ))
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=64,
                    help="sentences per forward pass; 64 is plenty on a "
                         "96GB card (even 256 fits), the bottleneck is not VRAM")
    ap.add_argument("--n-sentences", type=int, default=N_SENTENCES)
    args = ap.parse_args()

    device = pick_device(args.device)
    random.seed(SEED)
    torch.manual_seed(SEED)

    # --- corpus: same filtering as the Denning original --------------------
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

    # tokenize once, keep sentences in the length window, sort by length so
    # batches waste little space on padding
    encodings = []
    for s in sentences:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if 2 < len(ids) <= MAX_TOKENS:
            encodings.append(ids)
    encodings.sort(key=len)
    print(f"sentences kept after length filter: {len(encodings)}", flush=True)

    # incremental accumulators (float64 on CPU; totals are small)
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

    start_time = time.time()
    try:
        with torch.inference_mode():
            for i in range(0, len(encodings), args.batch_size):
                chunk = encodings[i : i + args.batch_size]
                max_len = max(len(ids) for ids in chunk)
                padded = torch.zeros(len(chunk), max_len, dtype=torch.long)
                mask = torch.zeros(len(chunk), max_len, dtype=torch.long)
                for j, ids in enumerate(chunk):
                    padded[j, : len(ids)] = torch.tensor(ids)
                    mask[j, : len(ids)] = 1
                out = model(padded.to(device), attention_mask=mask.to(device),
                            output_hidden_states=True, use_cache=False)
                w = mask.numpy().astype(np.float64)
                for l in range(n_layers):
                    # hidden_states[0] is the embedding output; skip it
                    h = out.hidden_states[l + 1].float().cpu().numpy()
                    w2 = w[:, :, None]
                    resid_sum[l] += (h * w2).sum(axis=(0, 1))
                    resid_sq[l] += (h ** 2 * w2).sum(axis=(0, 1))
                    hp = oproj_inputs[l].float().cpu().numpy()
                    hp = hp.reshape(len(chunk), -1, n_heads, head_dim)
                    w4 = w[:, :, None, None]
                    head_sum[l] += (hp * w4).sum(axis=(0, 1))
                    head_sq[l] += (hp ** 2 * w4).sum(axis=(0, 1))
                n_tokens += int(w.sum())
                if (i // args.batch_size) % 10 == 0:
                    print(f"--- {time.time() - start_time:6.1f} seconds --- "
                          f"{min(i + args.batch_size, len(encodings))}/{len(encodings)} "
                          f"sentences", flush=True)
    finally:
        for hdl in handles:
            hdl.remove()

    def mean_sd(s, sq, n):
        mean = s / n
        var = np.maximum(sq / n - mean ** 2, 0.0)
        sd = np.sqrt(var * n / (n - 1))  # sample SD (ddof=1), as in Denning et al.
        return mean.astype(np.float32), sd.astype(np.float32)

    rm, rsd = mean_sd(resid_sum, resid_sq, n_tokens)
    hm, hsd = mean_sd(head_sum, head_sq, n_tokens)

    np.savez(
        args.out,
        residual_mean=rm, residual_sd=rsd,
        head_mean=hm, head_sd=hsd,
        n_sentences=len(encodings), n_tokens=n_tokens,
        model=args.model, seed=SEED,
        created=datetime.now().isoformat(timespec="seconds"),
    )
    # Denning-style TSVs (residual only; sanitize the "/" in the model name)
    safe = args.model.replace("/", "-")
    np.savetxt(ROOT / "data" / f"{safe}_unit_means.tsv", rm, delimiter="\t")
    np.savetxt(ROOT / "data" / f"{safe}_unit_sds.tsv", rsd, delimiter="\t")

    print(f"wall time: {time.time() - start_time:.1f}s; tokens: {n_tokens}", flush=True)
    print(f"Wrote {args.out} + {safe}_unit_means/sds.tsv", flush=True)


if __name__ == "__main__":
    main()
