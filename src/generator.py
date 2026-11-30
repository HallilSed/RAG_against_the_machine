import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        augmenter: ContextAugmenter | None = None,
    ) -> None:
        self.model_name = model_name
        self.augmenter = augmenter or ContextAugmenter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        kwargs: dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True}
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
            kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            kwargs["device_map"] = "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs).eval()

    def _max_input_tokens(self, max_new_tokens: int) -> int:
        cfg = getattr(self.model, "config", None)
        for attr in ("max_position_embeddings", "seq_length", "model_max_length"):
            val = getattr(cfg, attr, None) if cfg else None
            if isinstance(val, int) and 0 < val < 1_000_000:
                return max(512, val - max(1, max_new_tokens))
        return max(512, 2048 - max(1, max_new_tokens))

    def generate_answer(
        self,
        question: str,
        sources: list[MinimalSource],
        max_new_tokens: int = 256,
    ) -> str:
        if not question or not question.strip():
            return "No question provided."

        context, prompt = self.augmenter.augment(
            question=question.strip(),
            sources=sources,
            tokenizer=self.tokenizer,
        )
        if not context:
            return "Insufficient context to answer the question."

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_input_tokens(max_new_tokens),
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max(1, max_new_tokens),
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()

    def answer_search_result(
        self, item: MinimalSearchResults, max_new_tokens: int = 256
    ) -> MinimalAnswer:
        return MinimalAnswer(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=item.retrieved_sources,
            answer=self.generate_answer(item.question, item.retrieved_sources, max_new_tokens),
        )

    def answer_dataset_payload(
        self,
        search_result_items: list[dict[str, Any]],
        k: int,
        max_new_tokens: int = 256,
    ) -> StudentSearchResultsAndAnswer:
        answered = [
            self.answer_search_result(MinimalSearchResults.model_validate(x), max_new_tokens)
            for x in tqdm(search_result_items, desc="Generating answers")
        ]
        return StudentSearchResultsAndAnswer(search_results=answered, k=k)

    def answer_dataset(
        self,
        student_search_results_path: str | Path,
        save_directory: str | Path,
        max_new_tokens: int = 256,
    ) -> StudentSearchResultsAndAnswer:
        in_path = Path(student_search_results_path)
        data = StudentSearchResults.model_validate(json.loads(in_path.read_text(encoding="utf-8")))
        result = self.answer_dataset_payload(
            [x.model_dump() for x in data.search_results],
            k=data.k,
            max_new_tokens=max_new_tokens,
        )
        out_dir = Path(save_directory)
        out_file = out_dir if out_dir.suffix.lower() == ".json" else out_dir / in_path.name
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(result.model_dump(mode="json"), indent=2), encoding="utf-8")
        return result