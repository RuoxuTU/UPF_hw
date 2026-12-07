"""Behavioural sanity check on our stimuli, adapted for the BASE model.

The starter script's chat template only makes sense for instruction-tuned
models. For the base model we use a pseudo-likelihood readout: given the
sentence, we compare the mean conditional log-probability of the two
continuations
    "<agent> is the one who <verb> the other person."
    "<patient> is the one who <verb> the other person."
and predict the name of the more probable continuation. The two candidates
have identical surface form except for the name, and pilot testing showed
this readout at 40/40 on the first 20 groups, whereas open-ended
("Answer:") and two-option ("Answer: X or Y.") next-token readouts suffer
from response biases toward individual names in this base model.

We run the active sentences of our quadruples (A1 vs A2 role-reversed
minimal pairs; 240 checks = 120 groups x 2). A minimal pair passes only if
BOTH sentences get the correct answer.

Usage:
    python src/behavioural_check.py               # full run (240 items)
    python src/behavioural_check.py --limit 20    # pilot
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA = ROOT / "data" / "stimuli.json"
DEFAULT_OUT = ROOT / "results" / "behavioural_check.txt"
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
    ap.add_argument("--limit", type=int, default=None,
                    help="run only the first N groups (pilot)")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu":
        torch.set_num_threads(4)

    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    groups = data["groups"][: args.limit] if args.limit else data["groups"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval().to(device)

    def cond_logp_mean(context, continuation):
        """Mean conditional log-prob of the continuation tokens given context."""
        full = context + continuation
        ids = tokenizer(full, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        cids = tokenizer(context, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        n = len(cids)
        with torch.inference_mode():
            out = model(ids.unsqueeze(0).to(device), use_cache=False).logits[0]
        total = 0.0
        for t in range(n, len(ids)):
            total += torch.log_softmax(out[t - 1], dim=-1)[ids[t]].item()
        return total / (len(ids) - n)

    def predict(sentence, verb, agent, patient):
        ctx = sentence + " "
        lp_agent = cond_logp_mean(ctx, f"{agent} is the one who {verb} the other person.")
        lp_patient = cond_logp_mean(ctx, f"{patient} is the one who {verb} the other person.")
        return (agent if lp_agent >= lp_patient else patient), lp_agent - lp_patient

    header = (
        f"# Behavioural check on our stimuli (base model, pseudo-likelihood readout)\n"
        f"# Date: {datetime.now():%Y-%m-%d %H:%M}\n"
        f"# Model: {args.model}, float32, device: {device}\n"
        f"# torch {torch.__version__}, transformers {transformers.__version__}\n"
        f"# Items: {len(groups) * 2} active role-reversed checks "
        f"(chance per question: 50%)\n"
    )
    lines = [header]
    print(header, end="", flush=True)

    t0 = datetime.now()
    results, pair_pass, per_verb = [], 0, {}
    for g in groups:
        verb, participle = g["verb"], g["participle"]
        x, y = g["names"]
        group_correct = []
        for kind in ("A1", "A2"):
            s = next(s for s in g["sentences"] if s["kind"] == kind)
            question = f"Who {verb} the other person?"
            pred, logp_diff = predict(s["text"], verb, s["agent"], s["patient"])
            ok = pred == s["agent"]
            results.append(ok)
            group_correct.append(ok)
            per_verb.setdefault(verb, [0, 0])
            per_verb[verb][1] += 1
            per_verb[verb][0] += int(ok)
            mark = "OK" if ok else "FAIL"
            line = (f"{mark:4} {s['text']:34} {question:30} "
                    f"expected={s['agent']:5} predicted={pred} logp_diff={logp_diff:.3f}\n")
            lines.append(line)
            print(line.rstrip(), flush=True)
        if all(group_correct):
            pair_pass += 1

    summary = [
        "\nSUMMARY (chance accuracy per question: 50%)",
        f"accuracy: {sum(results)}/{len(results)} = {sum(results)/len(results):.1%}",
        f"minimal pairs with both answers correct: {pair_pass}/{len(groups)}",
        "per-verb accuracy:",
    ]
    for v in data["metadata"]["verbs"]:
        c, t = per_verb.get(v, (0, 0))
        summary.append(f"  {v:12} {c}/{t} = {c / t:.1%}" if t else f"  {v:12} -")
    summary.append(f"wall time: {datetime.now() - t0}")
    for line in summary:
        print(line, flush=True)
        lines.append(line + "\n")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"\nWrote results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
