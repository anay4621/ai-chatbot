from pdf_loader import load_pdf
from llm import load_model
from quiz_generator import generate_quiz

pages = load_pdf("data/sample.pdf")
tokenizer, model = load_model()

print("Generating quiz from pages 2-3...")
quiz = generate_quiz(pages[1:3], tokenizer, model, n_questions=3)

if not quiz:
    print("The model did not produce a valid quiz. Try running again.")

score = 0
for n, q in enumerate(quiz, start=1):
    print(f"\nQ{n}. {q['question']}")
    for i, option in enumerate(q["options"]):
        print(f"   {'ABCD'[i]}) {option}")

    choice = input("Your answer (A/B/C/D): ").strip().upper()
    correct = "ABCD"[q["answer"]]
    if choice == correct:
        score += 1
        print("Correct!")
    else:
        print(f"Not quite. The answer is {correct}.")
    print("Explanation:", q.get("explanation", ""))

if quiz:
    print(f"\nScore: {score}/{len(quiz)}")