from typing import List
import logfire


def _hard_split(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split an oversized block on whitespace into windows of <= chunk_size."""
    pieces: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer to break at whitespace rather than mid-word.
            space = text.rfind(" ", start + chunk_size // 2, end)
            if space != -1:
                end = space
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def _tail(text: str, overlap: int) -> str:
    """Last ~overlap chars of text, starting at a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1:] if space != -1 else tail


def chunk_text(text: str, chunk_size: int = 1500, overlap: int = 200) -> List[str]:
    """
    Paragraph-aware chunker.

    - Packs whole paragraphs into chunks of at most `chunk_size` characters.
    - Paragraphs longer than `chunk_size` (common in PDFs with no blank lines)
      are hard-split on whitespace instead of producing one giant chunk.
    - Each chunk starts with the last `overlap` characters of the previous one,
      so facts spanning a boundary remain retrievable.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    with logfire.span("✂️ Text Chunking", text_length=len(text)):
        if not text.strip():
            return []

        units: List[str] = []
        for p in text.split("\n\n"):
            p = p.strip()
            if not p:
                continue
            if len(p) > chunk_size:
                units.extend(_hard_split(p, chunk_size - overlap, 0))
            else:
                units.append(p)

        chunks: List[str] = []
        current = ""
        for unit in units:
            candidate = f"{current}\n\n{unit}" if current else unit
            if len(candidate) <= chunk_size:
                current = candidate
                continue
            if current:
                chunks.append(current)
                carry = _tail(current, overlap)
                current = f"{carry}\n\n{unit}" if carry and len(carry) + 2 + len(unit) <= chunk_size else unit
            else:
                current = unit
        if current.strip():
            chunks.append(current)

        logfire.info(f"✅ Generated {len(chunks)} chunks")
        return chunks
