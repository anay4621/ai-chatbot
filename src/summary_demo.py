import time
from pdf_loader import load_pdf
from llm import load_model
from summarizer import summarize_pages

pages = load_pdf("data/sample.pdf")
tokenizer, model = load_model()

start = time.time()
summary = summarize_pages(pages, tokenizer, model)
print(summary)
print(f"\nDone in {time.time() - start:.0f} seconds.")