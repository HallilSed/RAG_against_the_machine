# from src.chunker import Chunker
# from pathlib import Path
# import json

# if __name__ == "__main__":
#     file_target = "data/raw/vllm-0.10.1"
#     output_dir = "data/processed/"

#     output_path = Path(output_dir)
#     output_path.mkdir(parents=True, exist_ok=True)

#     chunker = Chunker()

#     chunker.process_document(file_target)

#     chunks_file = output_path / "chunks.json"

#     chunks_data = [chunk.model_dump() for chunk in chunker.all_chunks]

#     with chunks_file.open("w", encoding="utf-8") as f:
#         json.dump(chunks_data, f, indent=2, ensure_ascii=False)

#     print(f"Ingestion complete! Indexed {len(chunker.all_chunks)} chunks to {chunks_file}")



from pathlib import Path
from typing import Any
import fire
from pydantic import ValidationError

from src.data_validation import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
)
from src.generator import AnswerGeneration, DEFAULT_MODEL_NAME
from src.my_indexer import CHUNKS_FILE, Index
from src.retriever import CorpusType, Retriever


class RagCLI:
    """Command-line interface for retrieval and answer generation."""

    def answer(
        self,
        query: str,
        k: int = 5,
        chunks_file: str = str(CHUNKS_FILE),
        corpus_type: CorpusType | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        """Retrieve top-k sources for a single query and generate an answer."""
        clean_query = query.strip() if isinstance(query, str) else ""
        if not clean_query:
            fallback = MinimalAnswer(
                question_id="q_single",
                question=query if isinstance(query, str) else "",
                retrieved_sources=[],
                answer="No question provided.",
            )
            print(fallback.answer)
            return fallback.model_dump()

        try:
            sources: list[MinimalSource] = []
            if k > 0:
                idx = Index()
                idx.filter_docs(Path(chunks_file))
                retriever = Retriever(index=idx, chunks_file=Path(chunks_file))
                resolved_corpus: CorpusType = corpus_type or "code"
                raw_sources = retriever.retrieve(
                    query=clean_query,
                    corpus_type=resolved_corpus,
                    k=k,
                )
                sources = [MinimalSource.model_validate(src) for src in raw_sources]

            generator = AnswerGeneration(model_name=model_name)
            search_item = MinimalSearchResults(
                question_id="q_single",
                question=clean_query,
                retrieved_sources=sources,
            )
            result = generator.answer_search_result(
                item=search_item,
                max_new_tokens=max_new_tokens,
            )
            print(result.answer)
            return result.model_dump()
        except Exception as exc:
            print(f"Error generating answer: {exc}")
            fallback = MinimalAnswer(
                question_id="q_single",
                question=clean_query,
                retrieved_sources=[],
                answer="Unable to generate an answer due to an internal error.",
            )
            return fallback.model_dump()

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
        model_name: str = DEFAULT_MODEL_NAME,
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        """Generate answers for a search results JSON file and save output."""
        try:
            generator = AnswerGeneration(model_name=model_name)
            result = generator.answer_dataset(
                student_search_results_path=student_search_results_path,
                save_directory=save_directory,
                max_new_tokens=max_new_tokens,
            )
            return result.model_dump(mode="json")
        except (FileNotFoundError, ValueError, ValidationError, OSError) as exc:
            print(f"Error in answer_dataset: {exc}")
            return {"search_results": [], "k": 0}
        except Exception as exc:
            print(f"Unexpected error in answer_dataset: {exc}")
            return {"search_results": [], "k": 0}


def main() -> None:
    """Run the Python Fire CLI."""
    fire.Fire(RagCLI)


if __name__ == "__main__":
    main()