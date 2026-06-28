"""Split raw text into overlapping word-based chunks.

Word-based (not char-based) so chunk_size roughly tracks token count,
which is what actually matters for embedding quality and LLM context.
"""


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 20) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    step = chunk_size - overlap
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += step
    return chunks