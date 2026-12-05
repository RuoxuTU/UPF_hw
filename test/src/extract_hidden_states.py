"""Extract all-layer hidden states for every dataset sentence (Task 4.1).

Runs a forward pass on each BARE sentence (no chat template — we study the
representation of the declarative sentence itself), collecting hidden states
from all 28 layers at all 4 token positions ([subj, verb, obj, .]).

Output: <out>.npz with
    hidden   [n_sentences, n_layers, 4, hidden_size]  float32
    token_ids [n_sentences, 4]  int64
plus metadata (model, device, layers, names, verbs, sentence ids).
The npz is large (~230 MB) and gitignored; it is fully regenerable.

Usage:
    python test/src/extract_hidden_states.py                 # full run
    python test/src/extract_hidden_states.py --limit 12 --out /tmp/smoke.npz
    python test/src/extract_hidden_states.py --device cuda   # GPU server
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "data" / "dataset.json"
DEFAULT_OUT = HERE.parent / "data" / "hidden_states.npz"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
N_TOKENS = 4  # [subj, verb, obj, .] — guaranteed by dataset design


def pick_device(arg: str | None) -> str:
    if arg:
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--device", default=None,
                    help="cuda / mps / cpu (default: cuda if available else mps/cpu)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None,
                    help="run only the first N sentences (smoke tests)")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu":
        torch.set_num_threads(4)
    torch.manual_seed(0)

    with open(args.data, encoding="utf-8") as f:
        dataset = json.load(f)
    sentences = dataset["sentences"][: args.limit] if args.limit else dataset["sentences"]
    n = len(sentences)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval().to(device)
    n_layers = model.config.num_hidden_layers
    hidden_size = model.config.hidden_size

    # Tokenize all sentences; design guarantees exactly 5 tokens each.
    all_ids, all_tokens = [], []
    for s in sentences:
        ids = tokenizer.encode(s["sentence"], add_special_tokens=False)
        toks = tokenizer.convert_ids_to_tokens(ids)
        assert len(ids) == N_TOKENS, (
            f"Sentence {s['sentence']!r} tokenizes to {len(ids)} tokens "
            f"({toks}); expected {N_TOKENS}."
        )
        all_ids.append(ids)
        all_tokens.append(toks)
    ids_t = torch.tensor(all_ids, dtype=torch.long)  # [n, 5]

    hidden = np.empty((n, n_layers, N_TOKENS, hidden_size), dtype=np.float32)
    t0 = datetime.now()
    with torch.inference_mode():
        for i in range(0, n, args.batch_size):
            chunk = ids_t[i : i + args.batch_size].to(device)
            out = model(chunk, use_cache=False, output_hidden_states=True)
            for layer in range(n_layers):
                hidden[i : i + chunk.shape[0], layer] = (
                    out.hidden_states[layer].float().cpu().numpy()
                )
            print(f"  [{datetime.now():%H:%M:%S}] {min(i + args.batch_size, n)}/{n} sentences",
                  flush=True)
    print(f"extraction wall time: {datetime.now() - t0}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        hidden=hidden,
        token_ids=np.asarray(all_ids, dtype=np.int64),
        sentence_ids=np.arange(n, dtype=np.int64),
        model=args.model,
        device=device,
        layers=np.arange(n_layers),
        n_tokens=N_TOKENS,
        names=np.asarray(dataset["metadata"]["names"]),
        verbs=np.asarray(dataset["metadata"]["verbs"]),
        token_strings=np.asarray(all_tokens),
        created=datetime.now().isoformat(timespec="seconds"),
        torch_version=torch.__version__,
    )
    print(f"Wrote {hidden.shape} (≈{hidden.nbytes / 1e6:.0f} MB) to {args.out}", flush=True)


if __name__ == "__main__":
    main()
