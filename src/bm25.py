
from collections import Counter
from pathlib import Path
import math

class BM25:
    def __init__(self, chunks):
        self.k = 0.75
        self.b = 1
        self.chunks = chunks
        self.tokenized_chunks = []
        for chunk in chunks:
            content = Path(chunk.file_path).read_text()[chunk.first_character_index:chunk.last_character_index]
            data = f"{chunk.file_path} {chunk.file_path} {content}"
            self.tokenized_chunks.append(self.tokenizer(data))
        self.N = len(self.tokenized_chunks)
        self.avgdl = sum([len(c) for c in self.tokenized_chunks]) / self.N if self.N > 0 else 1
        self.df = Counter()
        for chunk in self.tokenized_chunks:
            for token in set(chunk):
                self.df[token] += 1

    def tokenizer(self, chunks):
        cleaned_data = "".join(
            c if c.isalnum() or c == "_" else " "
            for c in chunks
        )
        words = []
        for word in cleaned_data.lower().split():
            words.append(word)
            if "_" in word:
                words.extend(word.split("_"))

        return words

    def get_score(self, query):
        scores = []

        for chunk in self.tokenized_chunks:
            tf = Counter(chunk)
            score = 0.0
            for term in query:
                if term in tf:
                    idf = math.log(((self.N - self.df[term] + 0.5) / self.df[term] + 0.5)+1)  
                    len_norm = (1 - self.b + self.b * (len(chunk)/ self.avgdl))
                    ttf = tf[term] * (self.k + 1) / tf[term] + (self.k * len_norm)    

                    score += idf * ttf
            scores.append(score)
        
        return scores

    