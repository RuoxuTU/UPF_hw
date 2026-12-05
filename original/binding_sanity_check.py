# usage:
# python binding_sanity_check.py

# 18 minimal pairs are generated within the script.
# The same question is asked about each sentence and its role-reversed partner.
# For each question, we compare the probabilities of the two names in the sentence.

from itertools import combinations
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
NAMES = ["Alice", "Bob", "Mary", "John"]
VERBS = ["likes", "hates", "helps"]

# Results are saved next to this script (originally starter/).
OUTPUT_FILE = Path(__file__).resolve().parent / "original_behavioral_result.txt"


class Tee:
    """Mirror everything written to stdout into the results file."""

    def __init__(self, path):
        self.console = sys.stdout
        self.file = open(path, "w")

    def write(self, text):
        self.console.write(text)
        self.file.write(text)

    def flush(self):
        self.console.flush()
        self.file.flush()


def main():
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32
    ).eval()

    # Equal-length, one-token answers make next-token comparison sufficient.
    name_ids = {}
    for name in NAMES:
        ids = tokenizer.encode(name, add_special_tokens=False)
        assert len(ids) == 1, f"Choose a single-token name instead of {name!r}."
        name_ids[name] = ids[0]

    def predict(sentence, question, choices):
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
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
        # Renormalize over the two possible names, excluding other vocabulary.
        probs = logits[[name_ids[n] for n in choices]].softmax(dim=0).tolist()
        prediction = choices[max(range(2), key=lambda i: probs[i])]
        return prediction

    results = []
    pair_results = []
    for name1, name2 in combinations(NAMES, 2):
        for verb in VERBS:
            pair_correct = []
            question = f"Who {verb} the other person?"
            for subject, obj in [(name1, name2), (name2, name1)]:
                sentence = f"{subject} {verb} {obj}."
                prediction = predict(sentence, question, (name1, name2))
                correct = prediction == subject
                results.append(correct)
                pair_correct.append(correct)
                mark = "OK" if correct else "FAIL"
                print(
                    f"{mark:4} {sentence:22} {question:28} "
                    f"expected={subject:5} predicted={prediction}",
                    flush=True,
                )
            # A pair passes only if BOTH sentences get the correct answer.
            pair_results.append(all(pair_correct))

    print("\nSUMMARY (chance accuracy per question: 50%)")
    print(f"accuracy: {sum(results)}/{len(results)} = {sum(results)/len(results):.1%}")
    print(f"minimal pairs with both answers correct: {sum(pair_results)}/{len(pair_results)}")


if __name__ == "__main__":
    tee = Tee(OUTPUT_FILE)
    sys.stdout = tee
    try:
        main()
    finally:
        tee.flush()
        sys.stdout = tee.console
        tee.file.close()
