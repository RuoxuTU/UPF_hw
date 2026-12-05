"""Generate the minimal-pair dataset for the DeCoR representational experiment.

Design rationale: see ../report/experiment_design.md (Task 1).

- 8 single-token names, gender-balanced (4F/4M). Tokenization of every name was
  verified against the Qwen2.5-1.5B-Instruct tokenizer on 2026-12-05.
- 7 verbs, each a single token IN SENTENCE CONTEXT (verified by tokenizing the
  full sentence "Alice <verb> Bob."), so every sentence has the identical
  token structure [subj, verb, obj, .] and positional analyses align across
  sentences. (Caution: encoding a bare verb without the leading space splits
  it, e.g. encode("hates") -> 2 tokens; the in-context form is one token.)
- Full factorial: all unordered name pairs (8*7/2 = 28) x 7 verbs x 2 orders
  = 392 sentences. Each sentence is paired with its role-reversed counterpart.

The generation is deterministic (no sampling); SEED is recorded for
completeness. Reproduce with:  python test/src/generate_dataset.py
"""

import itertools
import json
from datetime import date
from pathlib import Path

SEED = 0
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
NAMES = ["Alice", "Mary", "Anna", "Emma", "Bob", "John", "David", "Tom"]
VERBS = ["likes", "hates", "helps", "knows", "sees", "meets", "trusts"]

OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "dataset.json"


def main() -> None:
    sentences = []
    # pair_id indexes the unordered name pair; both orders share it.
    for pair_id, (name1, name2) in enumerate(itertools.combinations(NAMES, 2)):
        for verb in VERBS:
            for subject, obj in [(name1, name2), (name2, name1)]:
                sentences.append(
                    {
                        "id": len(sentences),
                        "sentence": f"{subject} {verb} {obj}.",
                        "subject": subject,
                        "object": obj,
                        "verb": verb,
                        "pair_id": pair_id,
                    }
                )

    # --- balance self-check -------------------------------------------------
    expected_per_role = len(NAMES) - 1  # each name meets every other name once
    problems = []
    for verb in VERBS:
        subj_counts = {n: 0 for n in NAMES}
        obj_counts = {n: 0 for n in NAMES}
        for s in sentences:
            if s["verb"] == verb:
                subj_counts[s["subject"]] += 1
                obj_counts[s["object"]] += 1
        for n in NAMES:
            if subj_counts[n] != expected_per_role:
                problems.append(f"{verb}: {n} as subject {subj_counts[n]} != {expected_per_role}")
            if obj_counts[n] != expected_per_role:
                problems.append(f"{verb}: {n} as object {obj_counts[n]} != {expected_per_role}")
    assert all(s["subject"] != s["object"] for s in sentences), "same-name pair found"
    assert len({s["sentence"] for s in sentences}) == len(sentences), "duplicate sentences"
    assert len(sentences) == len(NAMES) * (len(NAMES) - 1) * len(VERBS)

    dataset = {
        "metadata": {
            "created": date.today().isoformat(),
            "seed": SEED,
            "model": MODEL,
            "names": NAMES,
            "verbs": VERBS,
            "note": (
                "Names and verbs are single tokens in sentence context "
                "(verified 2026-12-05), so all sentences tokenize to "
                "[subj, verb, obj, .] (4 tokens)."
            ),
            "n_sentences": len(sentences),
        },
        "sentences": sentences,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Wrote {len(sentences)} sentences to {OUT_PATH}")
    print(f"  names ({len(NAMES)}): {', '.join(NAMES)}")
    print(f"  verbs ({len(VERBS)}): {', '.join(VERBS)}")
    print(f"  unordered pairs: {len(sentences) // len(VERBS) // 2}, "
          f"sentences per verb: {len(sentences) // len(VERBS)}")
    print(f"  balance check (each name: {expected_per_role} as subject, "
          f"{expected_per_role} as object, per verb): "
          f"{'PASS' if not problems else 'FAIL'}")
    if problems:
        for p in problems:
            print("   ", p)
        raise SystemExit(1)
    print("  self-check: PASS")


if __name__ == "__main__":
    main()
