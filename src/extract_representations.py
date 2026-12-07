"""Extract sentence-final representations: residual stream + attention head outputs.

For each of the 400 stimulus sentences (50 sets x 4 types x 2 roles) we run
a forward pass on the BARE sentence (no chat template; Qwen2.5 has no BOS
token) and record, at the last token (the period):
  - the residual-stream hidden state of all 28 layers (1536-d);
  - each attention head's output, captured as the input to the layer's
    o_proj projection reshaped to [12 heads, 128-d] per layer.

Outputs data/representations.npz (raw activations; normalization with the
COCA unit stats happens in the analysis scripts):
    resid  [n_sent, 28, 1536]   head  [n_sent, 28, 12, 128]

Usage:
    python src/extract_representations.py
    python src/extract_representations.py --device cuda
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA = ROOT / "data" / "stimuli.json"
DEFAULT_OUT = ROOT / "data" / "representations.npz"
MODEL = "Qwen/Qwen2.5-1.5B"


def pick_device(arg):
    if arg:
        return arg
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None,
                    help="extract only the first N sentences (smoke tests)")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu":
        torch.set_num_threads(4)
    torch.manual_seed(0)

    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    sentence_items = []
    for st in data["sets"]:
        for s in st["sentences"]:
            s = dict(s)
            s["set_id"] = st["set_id"]
            sentence_items.append(s)
    if args.limit:
        sentence_items = sentence_items[: args.limit]
    texts = [s["text"] for s in sentence_items]
    n = len(texts)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval().to(device)
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    n_heads = model.config.num_attention_heads
    head_dim = hidden // n_heads

    oproj_inputs = {}

    def make_hook(layer_idx):
        def hook(module, args):
            oproj_inputs[layer_idx] = args[0].detach()
        return hook

    handles = [model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_hook(l))
               for l in range(n_layers)]

    resid = np.empty((n, n_layers, hidden), dtype=np.float32)
    head = np.empty((n, n_layers, n_heads, head_dim), dtype=np.float32)
    last_pos = np.empty(n, dtype=np.int64)

    t0 = datetime.now()
    try:
        with torch.inference_mode():
            for i in range(0, n, args.batch_size):
                batch = texts[i : i + args.batch_size]
                enc = tokenizer(batch, return_tensors="pt", padding=True,
                                add_special_tokens=False)
                mask = enc["attention_mask"]
                last_idx = mask.sum(dim=1) - 1  # last real token per sentence
                out = model(enc["input_ids"].to(device), attention_mask=mask.to(device),
                            output_hidden_states=True, use_cache=False)
                for l in range(n_layers):
                    # hidden_states[0] is the embedding output; index l+1 is layer l
                    hl = out.hidden_states[l + 1].float().cpu().numpy()  # [b, s, hidden]
                    resid[i : i + len(batch), l] = hl[np.arange(len(batch)), last_idx.numpy()]
                    hp = oproj_inputs[l].float().cpu().numpy()  # [b, s, hidden]
                    hp = hp.reshape(len(batch), -1, n_heads, head_dim)
                    head[i : i + len(batch), l] = hp[np.arange(len(batch)), last_idx.numpy()]
                last_pos[i : i + len(batch)] = last_idx.numpy()
                print(f"  [{datetime.now():%H:%M:%S}] {min(i + args.batch_size, n)}/{n} sentences",
                      flush=True)
    finally:
        for hdl in handles:
            hdl.remove()

    assert (last_pos >= 0).all(), "empty sentence encountered"
    np.savez(
        args.out,
        resid=resid, head=head,
        sentence_texts=np.asarray([s["text"] for s in sentence_items]),
        sentence_types=np.asarray([s["type"] for s in sentence_items]),
        sentence_roles=np.asarray([s["role"] for s in sentence_items]),
        set_ids=np.asarray([s["set_id"] for s in sentence_items]),
        agents=np.asarray([s["agent"] for s in sentence_items]),
        patients=np.asarray([s["patient"] for s in sentence_items]),
        model=args.model, device=device, n_layers=n_layers,
        n_heads=n_heads, head_dim=head_dim,
        created=datetime.now().isoformat(timespec="seconds"),
        torch_version=torch.__version__,
    )
    print(f"extraction wall time: {datetime.now() - t0}", flush=True)
    print(f"Wrote resid {resid.shape} + head {head.shape} to {args.out}", flush=True)


if __name__ == "__main__":
    main()
