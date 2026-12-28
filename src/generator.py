import json
from pathlib import Path
from typing import Any

from tqdm import tqdm
from transformers import pipeline

from src.augmenter import ContextAugmenter
from src.data_validation import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)

DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"


class AnswerGeneration:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME,
                 augmenter: ContextAugmenter | None = None) -> None:
        self.model_name = model_name
        self.augmenter = augmenter or ContextAugmenter()
        self.pipe = pipeline("text-generation",
                             model=model_name,
                             trust_remote_code=True,
                             device="cpu")

    def generate_answer(self, question: str, sources: list[MinimalSource],
                        max_new_tokens: int = 256) -> str:
        if not question or not question.strip():
            return "No question provided."

        context, prompt = self.augmenter.augment(
            question=question.strip(),
            sources=sources,
            tokenizer=self.pipe.tokenizer,
            model_config=getattr(
                getattr(self.pipe, "model", None), "config", None
                ),
            max_new_tokens=max_new_tokens,
        )
        if not context:
            return "Insufficient context to answer the question."

        outputs = self.pipe(
            prompt,
            max_new_tokens=max(1, max_new_tokens),
            do_sample=False,
            return_full_text=False,
        )
        generated = outputs[0]["generated_text"]
        if isinstance(generated, list):
            generated = generated[-1].get("content", "")
        return str(generated).strip()

    def answer_search_result(
        self, item: MinimalSearchResults, max_new_tokens: int = 256
    ) -> MinimalAnswer:
        return MinimalAnswer(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=item.retrieved_sources,
            answer=self.generate_answer(
                item.question, item.retrieved_sources, max_new_tokens),
        )

    def answer_dataset_payload(self, search_result_item: list[dict[str, Any]],
                               k: int,
                               max_new_tokens: int = 256
                               ) -> StudentSearchResultsAndAnswer:
        answered = [
            self.answer_search_result(
                MinimalSearchResults.model_validate(x), max_new_tokens)
            for x in tqdm(search_result_item, desc="Generating answers")
        ]
        return StudentSearchResultsAndAnswer(search_results=answered, k=k)

    def answer_dataset(self, student_search_results_path: str | Path,
                       save_directory: str | Path,
                       max_new_tokens: int = 256
                       ) -> StudentSearchResultsAndAnswer:
        in_path = Path(student_search_results_path)
        data = StudentSearchResults.model_validate(
            json.loads(in_path.read_text(encoding="utf-8"))
        )
        result = self.answer_dataset_payload(
            [x.model_dump() for x in data.search_results],
            k=data.k,
            max_new_tokens=max_new_tokens,
        )
        out_dir = Path(save_directory)
        if out_dir.suffix.lower() == ".json":
            out_file = out_dir
        else:
            out_file = out_dir / in_path.name
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2))
        return result
