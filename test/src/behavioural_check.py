"""Behavioural sanity check on OUR dataset (Task 2).

Adapted from starter/binding_sanity_check.py: same prompt template and
next-token probability comparison, but over the generated dataset
(test/data/dataset.json) instead of the hardcoded 4x3 set.

For each sentence we ask "Who <verb> the other person?" and compare the
probabilities of the two names in the sentence (renormalized over the two
candidates, following the starter). A minimal pair passes only if BOTH
sentences of the pair are answered correctly.

Usage:
    python test/src/behavioural_check.py                 # full run
    python test/src/behavioural_check.py --limit 12      # smoke test
    python test/src/behavioural_check.py --device cuda   # GPU server
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "data" / "dataset.json"
DEFAULT_OUT = HERE.parent / "results" / "behavioural_check.txt"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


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
    ap.add_argument("--limit", type=int, default=None,
                    help="run only the first N items (smoke tests)")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu":
        torch.set_num_threads(4)

    with open(args.data, encoding="utf-8") as f:
        dataset = json.load(f)
    names = dataset["metadata"]["names"]
    sentences = dataset["sentences"][: args.limit] if args.limit else dataset["sentences"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval().to(device)

    # One-token names make the next-token comparison sufficient (as in starter).
    name_ids = {}
    for name in names:
        ids = tokenizer.encode(name, add_special_tokens=False)
        assert len(ids) == 1, f"Choose a single-token name instead of {name!r}."
        name_ids[name] = ids[0]

    def predict(sentence: str, question: str, choices: tuple[str, str]) -> str:
        message = (
            "Read the sentence and answer the question. "
            "Reply with only the person's name.\n"
            f"Sentence: {sentence}\nQuestion: {question}"
        )
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": message}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
        probs = logits[[name_ids[n] for n in choices]].softmax(dim=0).tolist()
        return choices[max(range(2), key=lambda i: probs[i])]

    t0 = datetime.now()
    header = (
        f"# Behavioural sanity check on our dataset ({args.data})\n"
        f"# Date: {datetime.now():%Y-%m-%d %H:%M}\n"
        f"# Model: {args.model}, float32, device: {device}\n"
        f"# torch {torch.__version__}, transformers {transformers.__version__}\n"
        f"# Items: {len(sentences)} (chance accuracy per question: 50%)\n"
    )
    lines = [header]
    print(header, end="", flush=True)

    per_item = []
    pair_key = {}  # (pair_id, verb) -> [correct? x2]
    per_verb = {v: [0, 0] for v in dataset["metadata"]["verbs"]}  # correct / total

    for s in sentences:
        question = f"Who {s['verb']} the other person?"
        prediction = predict(s["sentence"], question, (s["subject"], s["object"]))
        correct = prediction == s["subject"]
        per_item.append(correct)
        per_verb[s["verb"]][1] += 1
        per_verb[s["verb"]][0] += int(correct)
        key = (s["pair_id"], s["verb"])
        pair_key.setdefault(key, []).append(correct)
        mark = "OK" if correct else "FAIL"
        line = (f"{mark:4} {s['sentence']:22} {question:28} "
                f"expected={s['subject']:5} predicted={prediction}\n")
        lines.append(line)
        print(line.rstrip(), flush=True)

    n = len(per_item)
    acc = sum(per_item) / n
    pairs_pass = sum(all(v) for v in pair_key.values())
    summary = [
        "\nSUMMARY (chance accuracy per question: 50%)",
        f"accuracy: {sum(per_item)}/{n} = {acc:.1%}",
        f"minimal pairs with both answers correct: {pairs_pass}/{len(pair_key)}",
    ]
    summary.append("per-verb accuracy:")
    for v, (c, t) in per_verb.items():
        summary.append(f"  {v:8} {c}/{t} = {c / t:.1%}")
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
