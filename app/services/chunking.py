"""Chunking strategies (Strategy pattern).

Two interchangeable implementations of :class:`Chunker`:

* :class:`FixedSizeChunker` - fixed-length character windows with overlap. Fast and predictable,
  but blind to structure: it can cut sentences in half.
* :class:`RecursiveChunker` - splits on the coarsest natural boundary that fits (paragraph, line,
  sentence, word, character) and then greedily packs pieces into chunks with overlap. Chunks
  respect document structure, which usually improves retrieval quality.
"""

from typing import Final, Protocol, runtime_checkable

from app.schemas.documents import ChunkStrategy


@runtime_checkable
class Chunker(Protocol):
    def split(self, text: str) -> list[str]: ...


def _validate(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")


class FixedSizeChunker:
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        _validate(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[str]:
        step = self.chunk_size - self.chunk_overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size].strip()
            if chunk:
                chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break
        return chunks


class RecursiveChunker:
    DEFAULT_SEPARATORS: Final[tuple[str, ...]] = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ", "")

    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        _validate(chunk_size, chunk_overlap)
        if not separators or separators[-1] != "":
            raise ValueError("separators must end with '' (character-level fallback)")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def split(self, text: str) -> list[str]:
        return self._merge(self._split_pieces(text, self.separators))

    def _split_pieces(self, text: str, separators: tuple[str, ...]) -> list[str]:
        """Break text into pieces no longer than ``chunk_size``, using the coarsest separator."""
        if len(text) <= self.chunk_size:
            return [text] if text else []
        separator, finer = separators[0], separators[1:]
        if separator == "":
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        if separator not in text:
            return self._split_pieces(text, finer)

        parts = text.split(separator)
        # Keep the separator attached so that joining pieces reproduces the original text.
        pieces = [part + separator for part in parts[:-1]] + [parts[-1]]
        result: list[str] = []
        for piece in pieces:
            if not piece:
                continue
            if len(piece) <= self.chunk_size:
                result.append(piece)
            else:
                result.extend(self._split_pieces(piece, finer))
        return result

    def _merge(self, pieces: list[str]) -> list[str]:
        """Greedily pack pieces into chunks, carrying trailing pieces over as overlap."""
        chunks: list[str] = []
        window: list[str] = []
        window_len = 0
        for piece in pieces:
            if window and window_len + len(piece) > self.chunk_size:
                chunks.append("".join(window).strip())
                # Drop pieces from the front until what remains fits the overlap budget
                # and leaves room for the incoming piece.
                while window and (
                    window_len > self.chunk_overlap or window_len + len(piece) > self.chunk_size
                ):
                    window_len -= len(window.pop(0))
            window.append(piece)
            window_len += len(piece)
        if window:
            chunks.append("".join(window).strip())
        return [chunk for chunk in chunks if chunk]


def get_chunker(strategy: ChunkStrategy, chunk_size: int, chunk_overlap: int) -> Chunker:
    """Factory returning the chunker for the requested strategy."""
    match strategy:
        case ChunkStrategy.FIXED:
            return FixedSizeChunker(chunk_size, chunk_overlap)
        case ChunkStrategy.RECURSIVE:
            return RecursiveChunker(chunk_size, chunk_overlap)
