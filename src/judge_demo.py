from llm import load_model
from judge import judge_faithfulness

tokenizer, model = load_model()

context = "The encoder is composed of a stack of N = 6 identical layers."
question = "How many layers does the encoder have?"

cases = [
    ("The encoder has 6 identical layers.", "should be SUPPORTED"),
    ("The encoder has 12 layers.", "should be UNSUPPORTED"),
    ("The encoder was trained on 8 P100 GPUs.", "should be UNSUPPORTED"),
]
for answer, expected in cases:
    verdict = judge_faithfulness(tokenizer, model, question, answer, context)
    print(f"{verdict:12s} ({expected})  <- {answer}")