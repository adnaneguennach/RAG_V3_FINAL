"""Answer generation from retrieved chunks."""

import json
from pathlib import Path
from typing import Any

from tqdm import tqdm
import os
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except BaseException as e:
    print(e)
    exit()

from .models import (
    MinimalAnswer,
    StudentSearchResultsAndAnswer, StudentSearchResults)
from .search import RAG_search


class RAG_answer:
    """Handle answer generation for RAG queries using a local causal LM."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        enable_thinking: bool = False,
        max_new_tokens: int = 2048,
    ) -> None:
        """Initialise the answer generator, loading the tokenizer and model.

        Args:
            model_name: HuggingFace model identifier to load.
            enable_thinking: Whether to enable chain-of-thought tokens.
            max_new_tokens: Maximum number of tokens to generate per response.
        """
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens

        self.tokenizer: Any = AutoTokenizer.from_pretrained(model_name)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_name
        )

    def generate(self, context: str, query: str) -> str:
        """Generate an answer conditioned on the provided context and query.

        Args:
            context: Retrieved document chunks as a single string.
            query: The question to answer.

        Returns:
            The model's generated answer with leading newlines stripped.
        """
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a coding assistant. "
                    "Answer the user's question using ONLY the text below.\n"
                    "Rules:\n"
                    "1. Use only the provided Context.\n"
                    "2. If the Context does not have the answer, "
                    "say exactly: 'I do not know.'\n"
                    "3. Be short and clear.\n\n"
                    "4. Be sure to check the full required context, "
                    "before the answer."
                    f"Context:\n{context}"
                ),
            },
            {"role": "user", "content": query},
        ]

        text: str = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )

        model_inputs = (
            self.tokenizer([text], return_tensors="pt")
        )

        generated_ids = self.model.generate(
            **model_inputs, max_new_tokens=self.max_new_tokens
        )

        output_ids: list[int] = generated_ids[0][
            len(model_inputs.input_ids[0]):
        ].tolist()

        content = self.tokenizer.decode(
            output_ids, skip_special_tokens=True
        ).strip("\n")

        return str(content)

    def answer_query(self, query: str, k: int) -> str:
        """Search the index and generate an answer for a single query.

        Args:
            query: The question to answer.
            k: Number of retrieved chunks to use as context.

        Returns:
            The generated answer string.
        """
        search_obj = RAG_search(k=k)
        search_data: list[dict[str, Any]] = search_obj.search(query)

        context = ""
        for chunk in search_data:
            path = Path(chunk["file_path"])
            content = path.read_text()
            start = chunk["first_character_index"]
            end = chunk["last_character_index"]
            context += f"CONTEXT FILE {path}: {content[start:end]}\n\n"

        return self.generate(context, query)

    def answer_dataset(
        self, student_sr_path: str, save_directory: str
    ) -> None:
        """Generate answers for every question in a search-results dataset.

        Args:
            student_sr_path: Path to the input JSON search-results file.
            save_directory: Directory where the answer file will be written.

        Raises:
            SystemExit: If reading, generation, or saving fails.
        """
        try:
            with open(student_sr_path, "r") as f:
                data: dict[str, Any] = json.load(f)

            StudentSearchResults(**data)
            min_answer: list[MinimalAnswer] = []
            for sr in tqdm(data["search_results"], desc="Answering"):
                question: str = sr["question"]
                min_lst: list[dict[str, Any]] = sr["retrieved_sources"]

                context = ""
                for chunk in min_lst:
                    chunk_path = Path(chunk["file_path"])
                    start = chunk["first_character_index"]
                    end = chunk["last_character_index"]
                    snippet = chunk_path.read_text()[start:end]
                    context += f"CONTEXT FILE {chunk_path}: {snippet}\n\n"

                answer_data = self.generate(context, question)
                min_answer.append(
                    MinimalAnswer(
                        question_id=sr["question_id"],
                        question=sr["question"],
                        retrieved_sources=sr["retrieved_sources"],
                        answer=answer_data,
                    )
                )

            save_data = StudentSearchResultsAndAnswer(
                search_results=min_answer, k=data["k"]
            )

            sv_dir = Path(save_directory)
            sv_dir.mkdir(parents=True, exist_ok=True)
            save_path = sv_dir / os.path.basename(student_sr_path)
            with open(save_path, "w") as f:
                json.dump(save_data.model_dump(), f, indent=4)

        except BaseException as e:
            print(f"[ANSWER_ERROR]: {e}")
            exit()
