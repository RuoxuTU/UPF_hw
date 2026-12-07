"""Generate the 4-type x 2-role stimulus sets (design v2, see
report/experiment_design.md).

50 sets; each set = one verb + one pair of names (content words never
overlap across sets). Each set has 4 sentence types x 2 role assignments
(R1: A->B, R2: B->A) = 8 sentences, all with the attention-sink prefix
"Note: " and a final period:

    AS  active simple:        Note: {agent} {verb} {patient}.
    CS  subject cleft:        Note: It is {agent} who {verb} {patient}.
    PS  passive simple:       Note: {patient} is {participle} by {agent}.
    CO  object cleft:         Note: It is {patient} who {agent} {verb}.

Names may be MULTI-TOKEN (single-token names are not required for the
probe, whose target is role-consistency labels, not name identity; the
behavioural check scores full continuations, so it handles multi-token
names too).

Total: 50 sets x 8 = 400 sentences. Deterministic (SEED=0).

Usage:  python src/generate_stimuli.py
"""

import json
from datetime import date
from pathlib import Path

SEED = 0
MODEL = "Qwen/Qwen2.5-1.5B"
PREFIX = "Note: "
N_SETS = 50

# 50 reversible action/psych verbs -> past participle (passive form)
VERBS = [
    ("likes", "liked"), ("hates", "hated"), ("admires", "admired"),
    ("praises", "praised"), ("blames", "blamed"), ("helps", "helped"),
    ("sees", "seen"), ("meets", "met"), ("trusts", "trusted"),
    ("calls", "called"), ("greets", "greeted"), ("watches", "watched"),
    ("follows", "followed"), ("remembers", "remembered"),
    ("teaches", "taught"), ("warns", "warned"), ("thanks", "thanked"),
    ("visits", "visited"), ("joins", "joined"), ("notices", "noticed"),
    ("fears", "feared"), ("respects", "respected"), ("advises", "advised"),
    ("recognizes", "recognized"), ("supports", "supported"),
    ("questions", "questioned"), ("judges", "judged"), ("ignores", "ignored"),
    ("encourages", "encouraged"), ("mocks", "mocked"),
    ("challenges", "challenged"), ("confronts", "confronted"),
    ("avoids", "avoided"), ("approaches", "approached"),
    ("invites", "invited"), ("deceives", "deceived"), ("envies", "envied"),
    ("consults", "consulted"), ("comforts", "comforted"), ("pushes", "pushed"),
    ("pulls", "pulled"), ("hugs", "hugged"), ("kisses", "kissed"),
    ("loves", "loved"), ("saves", "saved"), ("rescues", "rescued"),
    ("protects", "protected"), ("chases", "chased"), ("finds", "found"),
    ("defends", "defended"),
]

# 100 common English names (multi-token names allowed; all distinct,
# roughly gender-balanced). Order is deterministic.
NAMES = [
    "Alice", "Bob", "Mary", "John", "Emma", "David", "Anna", "Tom",
    "Sarah", "Liam", "Kate", "Paul", "Grace", "Henry", "Susan", "Peter",
    "Jane", "Sam", "Mark", "Jack", "Rose", "Frank", "Laura", "James",
    "Julia", "Mike", "Maria", "Carlos", "Lucy", "Oliver",
    "Charlotte", "Noah", "Amelia", "Lucas", "Isabella", "Ethan",
    "Sophia", "Mason", "Mia", "Logan", "Harper", "Daniel", "Evelyn",
    "Jacob", "Abigail", "William", "Emily", "Benjamin", "Elizabeth",
    "Alexander", "Chloe", "Michael", "Ella", "Matthew", "Scarlett",
    "Joseph", "Victoria", "Samuel", "Lily", "Christopher", "Nora",
    "Andrew", "Madison", "Joshua", "Hannah", "Nicholas", "Avery",
    "Jonathan", "Zoey", "Ryan", "Addison", "Tyler", "Audrey",
    "Brandon", "Sofia", "Kevin", "Claire", "Justin", "Brooklyn",
    "Eric", "Katherine", "Adam", "Natalie", "Robert", "Eleanor",
    "Patrick", "Stella", "Raymond", "Violet", "Steven", "Penelope",
    "Timothy", "Aurora", "George", "Hazel", "Edward", "Leah",
    "Anthony", "Delilah", "Willow",
]

OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "stimuli.json"


def main() -> None:
    assert len(VERBS) == N_SETS, f"need {N_SETS} verbs, have {len(VERBS)}"
    assert len(NAMES) == 2 * N_SETS, f"need {2 * N_SETS} names, have {len(NAMES)}"
    assert len(set(NAMES)) == len(NAMES), "duplicate names"

    sets = []
    for set_id in range(N_SETS):
        verb, participle = VERBS[set_id]
        a, b = NAMES[2 * set_id], NAMES[2 * set_id + 1]
        sentences = []
        for role, (agent, patient) in [("R1", (a, b)), ("R2", (b, a))]:
            sentences += [
                {"type": "AS", "role": role,
                 "text": f"{PREFIX}{agent} {verb} {patient}.",
                 "agent": agent, "patient": patient},
                {"type": "CS", "role": role,
                 "text": f"{PREFIX}It is {agent} who {verb} {patient}.",
                 "agent": agent, "patient": patient},
                {"type": "PS", "role": role,
                 "text": f"{PREFIX}{patient} is {participle} by {agent}.",
                 "agent": agent, "patient": patient},
                {"type": "CO", "role": role,
                 "text": f"{PREFIX}It is {patient} who {agent} {verb}.",
                 "agent": agent, "patient": patient},
            ]
        sets.append({"set_id": set_id, "verb": verb, "participle": participle,
                     "names": [a, b], "sentences": sentences})

    # --- self-checks --------------------------------------------------------
    assert len(sets) == N_SETS
    assert all(len(s["sentences"]) == 8 for s in sets)
    assert sum(len(s["sentences"]) for s in sets) == 400
    # content words never overlap across sets (verbs and names all distinct)
    all_verbs = [s["verb"] for s in sets]
    all_names = [n for s in sets for n in s["names"]]
    assert len(set(all_verbs)) == N_SETS
    assert len(set(all_names)) == 2 * N_SETS
    # roles consistent per sentence
    for s in sets:
        for sent in s["sentences"]:
            if sent["role"] == "R1":
                assert sent["agent"] == s["names"][0]
                assert sent["patient"] == s["names"][1]
            else:
                assert sent["agent"] == s["names"][1]
                assert sent["patient"] == s["names"][0]
    # every sentence has the prefix and ends with a period
    for s in sets:
        for sent in s["sentences"]:
            assert sent["text"].startswith(PREFIX) and sent["text"].endswith(".")
    texts = [t["text"] for s in sets for t in s["sentences"]]
    assert len(set(texts)) == len(texts), "duplicate sentences"

    dataset = {
        "metadata": {
            "created": date.today().isoformat(),
            "seed": SEED,
            "model": MODEL,
            "prefix": PREFIX,
            "n_sets": N_SETS,
            "n_sentences": sum(len(s["sentences"]) for s in sets),
            "sentence_types": ["AS", "CS", "PS", "CO"],
            "note": (
                "4 sentence types x 2 role assignments per set; content "
                "words (verbs, names) never overlap across sets; names may "
                "be multi-token; probe target is role-consistency of pairs, "
                "not name identity."
            ),
        },
        "sets": sets,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Wrote {N_SETS} sets / {len(texts)} sentences to {OUT_PATH}")
    print(f"  verbs: {N_SETS} unique | names: {2 * N_SETS} unique "
          f"(multi-token allowed) | types: AS CS PS CO")
    print("  self-checks: PASS")


if __name__ == "__main__":
    main()
