"""Retrieval against a saved BM25 index."""

import json
import os
import uuid
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .bm25 import BM25

from .models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults
)
import pickle

INDEX_DIR = "data/processed/indexes.pkl"
METADATA_PATH = f"{INDEX_DIR}/metadata.json"


def load_metadata() -> BM25:
    """Load chunk metadata from the JSON file produced by the indexer.

    Returns:
        A list of chunk metadata dicts, each with ``file_path``,
        ``first_character_index``, and ``last_character_index``.
    """
    with open(INDEX_DIR, "rb") as f:
        data: BM25 = pickle.load(f)
        return data


class RAG_search:
    """Perform BM25 retrieval against a pre-built index."""

    def __init__(self, k: int, path: str = INDEX_DIR) -> None:
        """Initialise the searcher.

        Args:
            k: Number of top chunks to retrieve per query.
            path: Directory containing the BM25 index and metadata file.
        """
        self.config_k = k
        self.results: list[Any] = []
        self.chunks: list[dict[str, Any]] = []
        try:
            self.metadata = load_metadata()
        except BaseException as e:
            print(e)
            exit()

    def search(self, query: str, flag: bool = True) -> list[dict[str, Any]]:
        """Retrieve the top-k chunks most relevant to a query.

        Args:
            query: The search query string.

        Returns:
            A list of chunk metadata dicts for the top-k results.

        Raises:
            SystemExit: If the index cannot be loaded or retrieval fails.
        """
        try:
            scores = self.metadata.get_score(
                self.metadata.tokenizer(query)
            )
            idxs = sorted(
                range(len(scores)), key=lambda i: scores[i], reverse=True
            )[:self.config_k]
            min_lst = []
            for i in idxs:
                chunk = self.metadata.chunks[i]
                min_lst.append(MinimalSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index,
                ))

            x = MinimalSearchResults(
                question_id=str(uuid.uuid4()),
                question=query,
                retrieved_sources=min_lst,
            )

            rs = StudentSearchResults(
                search_results=[x],
                k=self.config_k
            )
            save_dir = Path("data/output")
            save_dir.mkdir(parents=True, exist_ok=True)

            if flag:
                with open(save_dir / "output.json", "w") as f:
                    json.dump(rs.model_dump(), f, indent=4)

            return [s.model_dump() for s in min_lst]

        except BaseException as e:
            print(f"[SEARCH_ERROR]: {e}")
            exit()

    def search_dataset(self, path: str, save_directory: str) -> None:
        """Run retrieval for every question in a dataset and save results.

        Args:
            path: Path to the input JSON file containing ``rag_questions``.
            save_directory: Directory where the output file will be written.
                The output file shares the basename of *path*.

        Raises:
            SystemExit: If the dataset cannot be read or saved.
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                queries: dict[str, Any] = json.load(f)

            RagDataset(**queries)

            search_questions: list[MinimalSearchResults] = []
            for q in tqdm(queries["rag_questions"], desc="RAG_Questions"):
                search_questions.append(
                    MinimalSearchResults(
                        question_id=q["question_id"],
                        question=q["question"],
                        retrieved_sources=[
                            MinimalSource(**s)
                            for s in self.search(q["question"], False)
                        ],
                    )
                )

            obj = StudentSearchResults(
                search_results=search_questions,
                k=self.config_k,
            )

            sv_dir = Path(save_directory)
            sv_dir.mkdir(parents=True, exist_ok=True)

            save_path = sv_dir / os.path.basename(path)
            with open(save_path, "w") as f:
                json.dump(obj.model_dump(), f, indent=4)

        except BaseException as e:
            print(f"[DATASET_SEARCH_ERROR]: {e}!")
            exit()
