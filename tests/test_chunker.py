import pytest
from chunker import chunk_text, chunk_pages, chunk_sentences


def test_chunk_count_matches_formula():
    # n = ceil((L - O) / (C - O)) = ceil(1900 / 400) = 5
    chunks = chunk_text("a" * 2000, chunk_size=500, overlap=100)
    assert len(chunks) == 5


def test_overlap_is_shared_between_neighbours():
    text = "".join(str(i % 10) for i in range(2000))
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    assert chunks[0][-100:] == chunks[1][:100]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=100, overlap=100)


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []


def test_chunk_pages_keeps_page_numbers_and_ids():
    pages = [{"page": 3, "text": "x" * 600}]
    chunks = chunk_pages(pages)
    assert all(c["page"] == 3 for c in chunks)
    assert [c["id"] for c in chunks] == list(range(len(chunks)))


def test_sentence_chunks_do_not_cut_sentences():
    text = "First sentence here. Second sentence here. Third sentence here."
    chunks = chunk_sentences(text, chunk_size=45)
    assert all(c.endswith(".") for c in chunks)


def test_sentence_chunks_never_lose_text():
    text = "Alpha one. Beta two. Gamma three. Delta four."
    joined = " ".join(chunk_sentences(text, chunk_size=25))
    for word in ["Alpha", "Beta", "Gamma", "Delta"]:
        assert word in joined