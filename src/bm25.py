from collections import Counter
from pathlib import Path

class BM25:
    def __init__(self, chunks):
        self.k = 0.75
        self.b = 1.5
        self.chunks = chunks
        self.chunks_tokenized = []
        for chunk in self.chunks:
            print(chunk)
            data = f'{chunk.file_path} {chunk.file_path} {Path(chunk.file_path).read_text()[chunk.first_character_index:chunk.last_character_index]}'
            self.chunks_tokenized.append(self.tokenizer(data))

        self.N = len(self.chunks_tokenized)
        self.avgdl = sum([len(c) for c in self.chunks_tokenized]) / self.N if self.N > 0 else 1
        self.doc_freq = Counter()
        for chunk_toks in self.chunks_tokenized:
            for tok in set(chunk_toks):
                self.doc_freq[tok] += 1

    def tokenizer(self, chunk):
        cleaned = "".join(
            c if c.isalnum() or c == "_" else " "
            for c in chunk
        )
        tokens = []
        for tkn in cleaned.lower().split(): #["hello", "world"]
            tokens.append(tkn)
            if "_" in tkn: #["word_ladder"]
                tokens.extend(tkn.split("_")) #["word", "ladder"]
        return tokens
