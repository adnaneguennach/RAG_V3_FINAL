"""Command-line entry point for the RAG pipeline."""

from typing import Optional, Union, Any

import fire

from .answer import RAG_answer
from .indexer import RAG_Indexer
from .search import RAG_search
import json
from .models import StudentSearchResults, RagDataset


class RAG:
    """Command-line interface for Retrieval-Augmented Generation operations."""

    def index(self, max_chunk_size: int = 2000) -> None:
        """Build and save a search index from the corpus.

        Args:
            max_chunk_size: Maximum character size of each document chunk.
        """
        try:
            if max_chunk_size > 2000:
                print("Max chunk size gotta be in the range")
                exit()
            index_obj = RAG_Indexer(max_chunk_size=max_chunk_size)
            raw_content, min_list = index_obj.index_corpus()

            index_obj.build_save_idx(raw_content, min_list)
        except BaseException as e:
            print(e)
            exit()

    def search(self, query: str, k: int) -> Optional[str]:
        """Search the index for documents relevant to a query

        Args:
            query: query of the search.
            k: Number of top results to retrieve per query. Must be
            greater than 0.

        Returns:
            String of results
        """
        try:
            if k <= 0:
                return "K must be valid"

            if len(query.strip()) == 0:
                return "Query must be not empty"

            search_obj = RAG_search(k=k)
            datas = search_obj.search(query=query)

            results = []
            for data in datas:
                file_path = data["file_path"]
                start = data["first_character_index"]
                end = data["last_character_index"]

                results.append(
                    f"{file_path} [{start}:{end}]"
                )

            return "\n".join(results)
        except BaseException as e:
            print(e)
            exit()

    def search_dataset(
        self, dataset_path: str, k: int, save_directory: str
    ) -> Optional[str]:
        """Run search over an entire dataset and save the results.

        Args:
            dataset_path: Path to the input dataset JSON file.
            k: Number of top results to retrieve per query. Must be
                greater than 0.
            save_directory: Directory where results will be written.

        Returns:
            An error string if k is 0, otherwise None.
        """
        try:
            if k <= 0 and k > 20:
                return "K must be valid"
            search_obj = RAG_search(k=k)
            search_obj.search_dataset(dataset_path, save_directory)
            return None
        except BaseException as e:
            print(e)
            exit()

    def answer(self, query: str, k: int) -> Union[str, None]:
        """Answer a single query using RAG.

        Args:
            query: The question to answer.
            k: Number of retrieved chunks to use as context. Must be
                greater than 0.

        Returns:
            The generated answer string, or an error string if k is 0.
        """
        try:
            if k <= 0:
                return "K must be valid"

            if len(query.strip()) == 0:
                return "Query must be not empty"

            answer_obj = RAG_answer()
            return answer_obj.answer_query(query, k)
        except BaseException as e:
            print(e)
            exit()

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        """Run answer generation over a dataset and save the results.

        Args:
            student_search_results_path: Path to the sr dataset file.
            save_directory: Directory where generated answers are saved.
        """
        try:
            answer_obj = RAG_answer()
            answer_obj.answer_dataset(
                student_search_results_path, save_directory
            )
        except BaseException as e:
            print(e)
            exit()

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> None:
        """Compute Recall@K metrics against ground truth.

        Args:
            student_search_results_path: Path to the student answer JSON file.
            dataset_path: Path to the ground-truth JSON file.

        Raises:
            SystemExit: If reading or evaluation fails.
        """
        try:
            student_path = student_search_results_path
            truth_path = dataset_path
            with open(student_path) as f:
                student_data: dict[str, Any] = json.load(f)
            with open(truth_path) as f:
                truth_data: dict[str, Any] = json.load(f)

            StudentSearchResults(**student_data)
            RagDataset(**truth_data)

            truth_dict: dict[str, list[dict[str, Any]]] = {
                q["question_id"]: q.get("sources", [])
                for q in truth_data["rag_questions"]
            }

            recalls: dict[int, float] = {1: 0, 3: 0, 5: 0, 10: 0}
            total_qs = 0

            for ans in student_data["search_results"]:
                truth_sources = truth_dict.get(ans["question_id"])
                if not truth_sources:
                    continue

                total_qs += 1

                for t in truth_sources:
                    for i, s in enumerate(ans["retrieved_sources"]):
                        if t["file_path"] != s["file_path"]:
                            continue

                        t_start = t["first_character_index"]
                        t_end = t["last_character_index"]
                        s_start = s["first_character_index"]
                        s_end = s["last_character_index"]

                        inter = max(
                            0, min(t_end, s_end) - max(t_start, s_start)
                        )
                        union = max(t_end, s_end) - min(t_start, s_start)

                        if union > 0 and (inter / union) >= 0.05:
                            for k in recalls:
                                if i < k:
                                    recalls[k] += 1 / len(truth_sources)
                            break

            if total_qs == 0:
                print("No valid questions found.")
                return

            for k, score in recalls.items():
                print(f"Recall@{k}: {score / total_qs:.1%}")

        except BaseException as e:
            print(f"[EVALUATOR_ERROR]: {e}")
            exit()


fire.Fire(RAG)
