import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_validation import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)

DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"


class AnswerGeneration:
    """Generates grounded answers from retrieved code or documentation sources."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        """Initialize the tokenizer and causal language model."""
        self.model_name = model_name
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )

            has_cuda = torch.cuda.is_available()
            model_kwargs: dict[str, Any] = {
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
            }
            if has_cuda:
                model_kwargs["device_map"] = "auto"
                model_kwargs["dtype"] = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
            else:
                model_kwargs["device_map"] = "cpu"
                model_kwargs["dtype"] = torch.float32

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs,
            ).eval()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load the model '{self.model_name}': {exc}"
            ) from exc

    def slice_source(self, source: MinimalSource, max_chars: int = 2000) -> str:
        """Read and slice a bounded text span from a MinimalSource."""
        path = Path(source.file_path)

        try:
            if not path.exists() or not path.is_file():
                return ""
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return ""

        start = max(0, source.first_character_index)
        end = min(len(text), source.last_character_index)

        if end <= start:
            return ""

        snippet = text[start:end]
        return snippet[:max_chars]

    def build_context(
        self,
        sources: list[MinimalSource],
        max_chars: int = 6000,
    ) -> str:
        """Assemble labeled source snippets within a character budget."""
        blocks: list[str] = []
        used_chars = 0

        for idx, src in enumerate(sources, start=1):
            snippet = self.slice_source(src).strip()
            if not snippet:
                continue

            header = (
                f"[Source {idx}] {src.file_path} "
                f"({src.first_character_index}:{src.last_character_index})\n"
            )
            sep_len = 2 if blocks else 0
            entry = f"{header}{snippet}"

            if used_chars + sep_len + len(entry) > max_chars:
                remaining = max_chars - used_chars - sep_len - len(header)
                if remaining > 100:
                    entry = f"{header}{snippet[:remaining]}"
                else:
                    break

            blocks.append(entry)
            used_chars += sep_len + len(entry)

        return "\n\n".join(blocks)

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        """Format chat messages with Qwen3's chat template, disabling thinking when supported."""
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                try:
                    return self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except (AttributeError, ValueError):
                    pass
            except (AttributeError, ValueError):
                pass

        return (
            f"{messages[0]['content']}\n\n"
            f"{messages[1]['content']}\n\nAnswer:"
        )

    def generate_answer(
        self,
        question: str,
        sources: list[MinimalSource],
        max_new_tokens: int = 256,
    ) -> str:
        """Generate an answer grounded in the provided sources."""
        clean_qst = question.strip()
        if not clean_qst:
            return "No question provided"

        context = self.build_context(sources)
        if not context:
            return "Insufficient context in the retrieved sources to answer the question"

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant answering questions about a codebase. "
                    "Rely strictly on the provided context. Do not invent facts or paths. "
                    "Be clear and concise."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{clean_qst}",
            },
        ]

        prompt = self._format_prompt(messages)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2084,
        )

        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = outputs[0][prompt_len:]

        return self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

    def answer_search_result(
        self,
        item: MinimalSearchResults,
        max_new_tokens: int = 256,
    ) -> MinimalAnswer:
        """Generate a MinimalAnswer for a single MinimalSearchResults item."""
        answer_text = self.generate_answer(
            question=item.question,
            sources=item.retrieved_sources,
            max_new_tokens=max_new_tokens,
        )

        return MinimalAnswer(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=item.retrieved_sources,
            answer=answer_text,
        )

    def answer_dataset_payload(
        self,
        search_result_items: list[dict[str, Any]],
        k: int,
        max_new_tokens: int = 256,
    ) -> StudentSearchResultsAndAnswer:
        """Validate search result items and generate answers for each entry."""
        answered: list[MinimalAnswer] = []

        for raw_item in tqdm(search_result_items, desc="Generating answers"):
            parsed_search = MinimalSearchResults.model_validate(raw_item)
            answered.append(
                self.answer_search_result(parsed_search, max_new_tokens=max_new_tokens)
            )

        return StudentSearchResultsAndAnswer(search_results=answered, k=k)

    def answer_dataset(
        self,
        student_search_results_path: str | Path,
        save_directory: str | Path,
        max_new_tokens: int = 256,
    ) -> StudentSearchResultsAndAnswer:
        """Load search results from disk, generate answers, and persist JSON."""
        input_path = Path(student_search_results_path)

        if not input_path.exists() or not input_path.is_file():
            raise FileNotFoundError(f"Search results file not found: {input_path}")

        try:
            raw_data = json.loads(input_path.read_text(encoding="utf-8"))
            validated_input = StudentSearchResults.model_validate(raw_data)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(
                f"Failed to load valid search results from '{input_path}': {exc}"
            ) from exc

        search_items = [item.model_dump() for item in validated_input.search_results]
        result = self.answer_dataset_payload(
            search_result_items=search_items,
            k=validated_input.k,
            max_new_tokens=max_new_tokens,
        )

        out_dir = Path(save_directory)
        out_file = (
            out_dir
            if out_dir.suffix.lower() == ".json"
            else out_dir / input_path.name
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved student_search_results_and_answer to {out_file}")
        return result