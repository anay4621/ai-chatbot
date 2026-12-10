from pdf_loader import load_pdf
from chunker import chunk_pages

pages = load_pdf("data/sample.pdf")
chunks = chunk_pages(pages)

print("Pages:", len(pages))
print("Chunks:", len(chunks))
print("Average chunk length:", sum(len(c["text"]) for c in chunks) // len(chunks))
print("\n--- First chunk ---\n", chunks[0])
print("\n--- Second chunk ---\n", chunks[1])