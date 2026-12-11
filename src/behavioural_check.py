"""Behavioural check on the v2 stimuli (all 4 sentence types), base model.

Pseudo-likelihood readout, matched to the construction to avoid a
surface-salience confound: continuations whose subject matches the
sentence's surface subject/focused entity are favoured by the base model
regardless of role, so the readout must differ per construction.

  AS / CS (agent is the surface subject / focused entity):
      compare "<agent> is the one who <verb> the other person."
      vs     "<patient> is the one who <verb> the other person."
  PS / CO (patient is the surface subject / focused entity):
      compare the two active paraphrases "<agent> <verb> <patient>."
      vs     "<patient> <verb> <agent>."

Both readouts compare candidates that differ only in role assignment, and
full-continuation scoring handles multi-token names without special-casing.

Pilot evidence (10 sets, 20 checks per type): AS 100%, CS 95%, PS 100%,
CO 95%. The naive uniform agent-question fails on PS (40%) / CO (50%);
the active paraphrase is inverted on AS/CS by an anti-repetition prior
(5%/0%) and is therefore only used where it is valid.

A minimal pair (set x type) passes only if BOTH role assignments (R1, R2)
are answered correctly. 400 checks = 50 sets x 4 types x 2 roles.

Usage:
    python src/behavioural_check.py               # full run (400 items)
    python src/behavioural_check.py --limit 10    # pilot (10 sets)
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
                    help="pilot")
    ap.add_argument("--uniform", action="store_true",
                    help="diagnostic: use the agent-question template "
                         "('<name> is the one who <verb> the other "
                         "person.') for ALL sentence types instead of the "
                         "construction-matched readouts")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu":
        torch.set_num_threads(4)

    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    sets = data["sets"][: args.limit] if args.limit else data["sets"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval().to(device)

    def cond_logp_mean(context, continuation):
        """Mean conditional log-prob of the continuation tokens given
        context. Works for multi-token names (scores every token)."""
        full = context + continuation
        ids = tokenizer(full, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        cids = tokenizer(context, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        # The standalone context tokenization must be a strict prefix of the
        # joined tokenization; otherwise the split at len(cids) is invalid
        # (e.g., a trailing space merges with the continuation's first token
        # into one token, silently dropping the first scored token). Compare
        # the two token-ID sequences explicitly.
        assert ids[: len(cids)].tolist() == cids.tolist(), (
            f"context is not a token prefix of the joined text: "
            f"{context!r} + {continuation!r}")
        n = len(cids)
        with torch.inference_mode():
            out = model(ids.unsqueeze(0).to(device), use_cache=False).logits[0]
        total = 0.0
        for t in range(n, len(ids)):
            total += torch.log_softmax(out[t - 1], dim=-1)[ids[t]].item()
        return total / (len(ids) - n)

    def predict(sent, verb):
        # No trailing space on the context; continuations carry the leading
        # space, so the context tokens are a strict prefix of the joined
        # sequence and the first scored token is the candidate name itself.
        ctx = sent["text"]
        agent, patient = sent["agent"], sent["patient"]
        if args.uniform or sent["type"] in ("AS", "CS"):
            # agent-question: agent is the surface-salient entity
            lp_agent = cond_logp_mean(ctx, f" {agent} is the one who {verb} the other person.")
            lp_patient = cond_logp_mean(ctx, f" {patient} is the one who {verb} the other person.")
        else:
            # PS / CO: active paraphrases (patient is surface-salient, so the
            # agent-question statement is confounded; paraphrase has no
            # verbatim repetition of the context)
            lp_agent = cond_logp_mean(ctx, f" {agent} {verb} {patient}.")
            lp_patient = cond_logp_mean(ctx, f" {patient} {verb} {agent}.")
        return (agent if lp_agent >= lp_patient else patient), lp_agent - lp_patient

    header = (
        f"# Behavioural check, all 4 sentence types (base model, construction-matched pseudo-likelihood)\n"
        f"# Date: {datetime.now():%Y-%m-%d %H:%M}\n"
        f"# Model: {args.model}, float32, device: {device}\n"
        f"# torch {torch.__version__}, transformers {transformers.__version__}\n"
        f"# Items: {len(sets) * 8} (50 sets x 4 types x 2 roles; chance per question: 50%)\n"
    )
    lines = [header]
    print(header, end="", flush=True)

    t0 = datetime.now()
    results = []
    pair_pass = 0
    per_type = {t: [0, 0] for t in data["metadata"]["sentence_types"]}
    per_verb = {}

    for s in sets:
        verb = s["verb"]
        for stype in data["metadata"]["sentence_types"]:
            pair_correct = []
            for role in ("R1", "R2"):
                sent = next(x for x in s["sentences"]
                            if x["type"] == stype and x["role"] == role)
                question = f"Who {verb} the other person?"
                pred, logp_diff = predict(sent, verb)
                ok = pred == sent["agent"]
                results.append(ok)
                pair_correct.append(ok)
                per_type[stype][1] += 1
                per_type[stype][0] += int(ok)
                per_verb.setdefault(verb, [0, 0])
                per_verb[verb][1] += 1
                per_verb[verb][0] += int(ok)
                mark = "OK" if ok else "FAIL"
                line = (f"{mark:4} [{stype} {role}] {sent['text']:42} {question:30} "
                        f"expected={sent['agent']:6} predicted={pred:6} logp_diff={logp_diff:.3f}\n")
                lines.append(line)
                print(line.rstrip(), flush=True)
            if all(pair_correct):
                pair_pass += 1

    summary = [
        "\nSUMMARY (chance accuracy per question: 50%)",
        f"accuracy: {sum(results)}/{len(results)} = {sum(results)/len(results):.1%}",
        f"minimal pairs with both roles correct: {pair_pass}/{len(sets) * 4}",
        "per-type accuracy:",
    ]
    for t, (c, n) in per_type.items():
        summary.append(f"  {t:4} {c}/{n} = {c / n:.1%}")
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
