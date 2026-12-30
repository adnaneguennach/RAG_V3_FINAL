"""BM25 ranking over character-addressed chunks."""

from collections import Counter
from pathlib import Path
import math

from .models import MinimalSource


class BM25:
    """Score chunks against a query with the BM25 ranking function."""
    def __init__(self, chunks: list[MinimalSource]) -> None:
        """Read and tokenize every chunk and count document frequencies.

        Args:
            chunks: Chunk locations (file path and character range).
        """
        self.k = 1.5
        self.b = 0.7
        self.chunks = chunks
        self.tokenized_chunks = []
        for chunk in chunks:
            content = Path(chunk.file_path).read_text()[
                chunk.first_character_index:chunk.last_character_index
            ]
            path = chunk.file_path
            data = f"{path} {path} {path} {path} {content}"
            self.tokenized_chunks.append(self.tokenizer(data))
        self.N = len(self.tokenized_chunks)
        total = sum([len(c) for c in self.tokenized_chunks])
        self.avgdl = total / self.N if self.N > 0 else 1
        self.df: Counter[str] = Counter()
        for tokens in self.tokenized_chunks:
            for token in set(tokens):
                self.df[token] += 1

    def tokenizer(self, chunks: str) -> list[str]:
        """Split text into lowercase words, skipping common stop words.

        Words containing underscores are kept and also split into their parts.

        Args:
            chunks: Text to tokenize.

        Returns:
            The list of tokens.
        """
        cleaned_data = "".join(
            c if c.isalnum() or c == "_" else " "
            for c in chunks
        )
        words = []
        stop = set(
            "a an the is are was be to of in on for and or how what does do "
            "i it this that with when which can from by as why".split()
        )
        for word in cleaned_data.lower().split():
            if word in stop:
                continue
            words.append(word)
            if "_" in word:
                words.extend(word.split("_"))

        return words

    def get_score(self, query: list[str]) -> list[float]:
        """Compute the BM25 score of every chunk for a query.

        Args:
            query: Query tokens.

        Returns:
            One score per chunk, in the same order as ``self.chunks``.
        """
        scores = []

        for chunk in self.tokenized_chunks:
            tf = Counter(chunk)
            score = 0.0
            for term in query:
                if term in tf:
                    df = self.df[term]
                    idf = math.log(((self.N - df + 0.5) / df + 0.5) + 1)
                    len_norm = 1 - self.b + self.b * (len(chunk) / self.avgdl)
                    f = tf[term]
                    ttf = f * (self.k + 1) / (f + self.k * len_norm)

                    score += idf * ttf
            scores.append(score)

        return scores
