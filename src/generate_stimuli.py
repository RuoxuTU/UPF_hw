"""Generate active/passive quadruple stimuli (Denning-style, adapted).

Design (see report/experiment_design.md):
- 5 name pairs x 24 reversible action/psych verbs = 120 groups, 480 sentences.
- Each group has 4 sentences forming the quadruple:
    A1: "Note: X V Y."            (agent X)
    P1: "Note: Y is V-ed by X."   (agent X - same roles as A1)
    A2: "Note: Y V X."            (agent Y)
    P2: "Note: X is V-ed by Y."   (agent Y - same roles as A2)
- "Note: " prefix absorbs the attention sink in unidirectional models.
- Role pairs for probing (one active + one passive each, so a probe cannot
  cheat on active/passive markers):
    same-role   (label 1): (A1, P1), (A2, P2)
    swapped-role(label 0): (A1, P2), (P1, A2)
- Cross-validation: 25 corner-block folds (5 name-pair blocks x 5 verb
  blocks); each fold tests groups whose name pair AND verb block were both
  unseen in training.

Tokenization notes (verified 2026-12-07 against Qwen/Qwen2.5-1.5B):
- All names are single tokens in sentence context.
- All passive participles below are single tokens in context ("imitated"
  and "insulted" split and were replaced by "advised").
- Sentence lengths: active 6 tokens, passive 8 tokens; analyses use the
  final token, so this does not matter.

Deterministic (no sampling); SEED recorded for completeness.
Usage:  python src/generate_stimuli.py
"""

import json
from datetime import date
from pathlib import Path

SEED = 0
MODEL = "Qwen/Qwen2.5-1.5B"  # base model (no instruction tuning / RLHF)
PREFIX = "Note: "

NAME_PAIRS = [
    ("Alice", "Bob"),
    ("Emma", "David"),
    ("Sarah", "Liam"),
    ("Anna", "Tom"),
    ("Mary", "John"),
]
# reversible action/psych verbs -> past participle (single tokens, verified)
VERBS = {
    "likes": "liked",
    "hates": "hated",
    "admires": "admired",
    "praises": "praised",
    "blames": "blamed",
    "helps": "helped",
    "sees": "seen",
    "meets": "met",
    "trusts": "trusted",
    "calls": "called",
    "greets": "greeted",
    "watches": "watched",
    "follows": "followed",
    "remembers": "remembered",
    "teaches": "taught",
    "warns": "warned",
    "thanks": "thanked",
    "visits": "visited",
    "joins": "joined",
    "notices": "noticed",
    "fears": "feared",
    "respects": "respected",
    "advises": "advised",
    "recognizes": "recognized",
}

OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "stimuli.json"


def main() -> None:
    groups = []
    for pair_id, (x, y) in enumerate(NAME_PAIRS):
        for verb, participle in VERBS.items():
            group = {
                "group_id": len(groups),
                "pair_id": pair_id,
                "names": [x, y],
                "verb": verb,
                "participle": participle,
                "sentences": [
                    {"kind": "A1", "text": f"{PREFIX}{x} {verb} {y}.",
                     "agent": x, "patient": y},
                    {"kind": "P1", "text": f"{PREFIX}{y} is {participle} by {x}.",
                     "agent": x, "patient": y},
                    {"kind": "A2", "text": f"{PREFIX}{y} {verb} {x}.",
                     "agent": y, "patient": x},
                    {"kind": "P2", "text": f"{PREFIX}{x} is {participle} by {y}.",
                     "agent": y, "patient": x},
                ],
            }
            groups.append(group)

    # --- self-checks --------------------------------------------------------
    assert len(groups) == len(NAME_PAIRS) * len(VERBS) == 120
    n_sentences = sum(len(g["sentences"]) for g in groups)
    assert n_sentences == 480
    all_names = [n for pair in NAME_PAIRS for n in pair]
    for g in groups:
        kinds = [s["kind"] for s in g["sentences"]]
        assert kinds == ["A1", "P1", "A2", "P2"]
        # roles: A1/P1 share roles; A2/P2 share roles; A1/P2 and P1/A2 swap
        assert g["sentences"][0]["agent"] == g["sentences"][1]["agent"]
        assert g["sentences"][2]["agent"] == g["sentences"][3]["agent"]
        assert g["sentences"][0]["agent"] != g["sentences"][3]["agent"]
    # each name: agent in 24 verbs x 2 orders... A1+... -> per name per verb:
    # as agent once in A1 (when first) + once in P2; per verb per name 2x agent
    for name in all_names:
        for verb in VERBS:
            agent_count = sum(
                1 for g in groups if g["verb"] == verb
                for s in g["sentences"] if s["agent"] == name
            )
            assert agent_count == 2, (name, verb, agent_count)
    # no duplicate sentences
    texts = [s["text"] for g in groups for s in g["sentences"]]
    assert len(set(texts)) == len(texts)

    dataset = {
        "metadata": {
            "created": date.today().isoformat(),
            "seed": SEED,
            "model": MODEL,
            "prefix": PREFIX,
            "name_pairs": [list(p) for p in NAME_PAIRS],
            "verbs": list(VERBS.keys()),
            "n_groups": len(groups),
            "n_sentences": n_sentences,
            "note": (
                "Active/passive quadruples; attention-sink prefix 'Note: '; "
                "all names and passive participles are single tokens in "
                "context (verified 2026-12-07). Positive role pairs: "
                "(A1,P1),(A2,P2); negative: (A1,P2),(P1,A2)."
            ),
        },
        "groups": groups,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Wrote {len(groups)} groups / {n_sentences} sentences to {OUT_PATH}")
    print(f"  name pairs ({len(NAME_PAIRS)}): {NAME_PAIRS}")
    print(f"  verbs ({len(VERBS)}): {len(VERBS)}")
    print("  self-checks: PASS")


if __name__ == "__main__":
    main()
