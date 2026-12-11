from llm import load_model
from judge import judge_faithfulness

tokenizer, model = load_model()

context = "The encoder is composed of a stack of N = 6 identical layers."
question = "How many layers does the encoder have?"

cases = [
    ("The encoder has 6 identical layers.", "SUPPORTED"),
    ("The encoder is a stack of 6 layers.", "SUPPORTED"),
    ("The encoder has 12 layers.", "UNSUPPORTED"),
    ("The encoder was trained on 8 P100 GPUs.", "UNSUPPORTED"),
    ("The encoder has 6 layers and uses 16 attention heads.", "UNSUPPORTED"),
]

matched = 0
for answer, expected in cases:
    verdict = judge_faithfulness(tokenizer, model, question, answer, context)
    ok = verdict == expected
    matched += ok
    print(f"{'OK ' if ok else 'BAD'} got {verdict:12s} expected {expected:12s} | {answer}")

print(f"\nMatched {matched} of {len(cases)} expected verdicts")