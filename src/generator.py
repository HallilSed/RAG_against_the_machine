import json
from pathlib import Path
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


class Augmenter:
    def __init__(self, max_source_chars: int = 2000, max_context_chars: int = 6000) -> None:
        self.max_source_chars = min(max_source_chars, 2000)
        self.max_context_chars = max_context_chars

    def slice_source(self, src: MinimalSource) -> str:
        p = Path(src.file_path)
        if not p.is_file():
            return ""
        text = p.read_text(encoding="utf-8", errors="ignore")
        s = max(0, src.first_character_index)
        e = min(len(text), src.last_character_index)
        return text[s:e][: self.max_source_chars] if e > s else ""

    def build_context(self, sources: list[MinimalSource]) -> str:
        parts: list[str] = []
        used = 0
        for i, src in enumerate(sources, 1):
            snip = self.slice_source(src).strip()
            if not snip:
                continue
            block = f"[{i}] {src.file_path} ({src.first_character_index}:{src.last_character_index})\n{snip}"
            if used + len(block) > self.max_context_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)


class AnswerGeneration:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, augmenter: Augmenter | None = None) -> None:
        self.augmenter = augmenter or Augmenter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, trust_remote_code=True, device_map="auto" if torch.cuda.is_available() else "cpu", dtype=dtype
        ).eval()

    def _prompt(self, question: str, context: str) -> str:
        msgs = [
            {"role": "system", "content": "Answer strictly from the context. Do not guess."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return f"{msgs[0]['content']}\n\n{msgs[1]['content']}\n\nAnswer:"

    def generate_answer(self, question: str, sources: list[MinimalSource], max_new_tokens: int = 256) -> str:
        q = question.strip()
        if not q:
            return "No question provided."
        ctx = self.augmenter.build_context(sources)
        if not ctx:
            return "No context available."
        inputs = self.tokenizer(self._prompt(q, ctx), return_tensors="pt", truncation=True, max_length=2084)
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def answer_dataset(self, student_search_results_path: str, save_directory: str, max_new_tokens: int = 256) -> StudentSearchResultsAndAnswer:
        in_path = Path(student_search_results_path)
        sr = StudentSearchResults.model_validate(json.loads(in_path.read_text(encoding="utf-8")))
        ans = [
            MinimalAnswer(
                question_id=x.question_id,
                question=x.question,
                retrieved_sources=x.retrieved_sources,
                answer=self.generate_answer(x.question, x.retrieved_sources, max_new_tokens),
            )
            for x in tqdm(sr.search_results, desc="Answering")
        ]
        payload = StudentSearchResultsAndAnswer(search_results=ans, k=sr.k)
        out_dir = Path(save_directory)
        out_file = out_dir if out_dir.suffix.lower() == ".json" else out_dir / in_path.name
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(payload.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")
        return payload