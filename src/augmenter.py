from pathlib import Path
from typing import Any

from src.data_validation import MinimalSource

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about a codebase. "
    "Rely strictly on the provided context. Do not invent facts or paths. "
    "Be clear and concise."
)


class ContextAugmenter:
    """Builds context from retrieved sources and formats the prompt."""

    def __init__(self, max_source_chars: int = 2000,
                 max_context_chars: int = 6000,
                 system_prompt: str = DEFAULT_SYSTEM_PROMPT
                 ) -> None:
        self.max_source_chars = max_source_chars
        self.max_context_chars = max_context_chars
        self.system_prompt = system_prompt

    def format_prompt(self, question: str, context: str,
                      tokenizer: Any | None
                      ) -> str:
        """Format system prompt, context, and question for the model."""
        user_msg = f"Context:\n{context}\n\nQuestion:\n{question}"
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_msg},
        ]

        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                return str(rendered)
            except Exception as e:
                print(e)

        return f"{self.system_prompt}\n\n{user_msg}\n\nAnswer:"

    def augment(self, question: str, sources: list[MinimalSource],
                tokenizer: Any | None = None, model_config: Any | None = None,
                max_new_tokens: int = 256
                ) -> tuple[str, str]:
        blocks: list[str] = []
        used_chars = 0

        for idx, src in enumerate(sources, start=1):
            try:
                content = Path(src.file_path).read_text(encoding="utf-8")
            except (Exception, OSError) as e:
                print(f"Missing file path: {e}")
                continue

            start = max(0, src.first_character_index)
            end = min(len(content), src.last_character_index)
            snippet = content[start:end][: self.max_source_chars].strip()
            if not snippet:
                continue

            header = (
                f"[Source {idx}] {src.file_path} "
                f"({src.first_character_index}:{src.last_character_index})\n"
            )
            entry = f"{header}{snippet}"
            if used_chars + len(entry) > self.max_context_chars:
                break

            blocks.append(entry)
            used_chars += len(entry) + 2

        context = "\n\n".join(blocks)
        if not context:
            return "", ""

        max_tokens = getattr(model_config, "max_position_embeddings", None)
        if (
            tokenizer is not None
            and hasattr(tokenizer, "encode")
            and isinstance(max_tokens, int)
            and max_tokens > 0
        ):
            limit = max(1, max_tokens - max(1, max_new_tokens))
            while blocks:
                context = "\n\n".join(blocks)
                prompt = self.format_prompt(
                    question=question,
                    context=context,
                    tokenizer=tokenizer,
                )
                enc = len(tokenizer.encode(prompt, add_special_tokens=False))
                if enc <= limit:
                    return context, prompt
                if len(blocks) > 1:
                    blocks.pop()
                else:
                    blocks[0] = blocks[0][: len(blocks[0]) // 2].strip()
                    if not blocks[0]:
                        return "", ""
            return "", ""

        prompt = self.format_prompt(
            question=question,
            context=context,
            tokenizer=tokenizer,
        )
        return context, prompt
