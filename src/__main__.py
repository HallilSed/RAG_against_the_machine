import json
from pathlib import Path
from typing import Any, Literal

import fire
from pydantic import ValidationError

from src.chuncker import Chuncker
from src.data_validation import MinimalAnswer, MinimalSearchResults, MinimalSource
from src.generator import AnswerGeneration
from src.indexer import Index
from src.retriever import Retriever

CHUNKED_FILE = "data/processed/chunks.json"
TARGET_FILE = "data/raw/vllm-0.10.1"
DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"
CorpusType = Literal["code", "docs"]


class RagCLI:
    

    def _clean_query(self, query: str) -> str:
        return query.strip() if isinstance(query, str) else ""

    def _build_retriever(self, chunked_file: str | Path, k: int = 1) -> Retriever | None:
        if k <= 0:
            print(f"k={k} must be a positive integer")
            return None
        path = Path(chunked_file)
        if not path.is_file():
            print(f"Missing file {path}")
            return None
        idx = Index()
        idx.filter_docs(path)
        return Retriever(index=idx)

    def index(self, max_chunk_size: int = 1500, output_file: str | Path = CHUNKED_FILE,
              target_file: str | Path = TARGET_FILE) -> None:
        if not 600 < max_chunk_size <= 2000:
            raise ValueError("max_chunk_size must be between 600 and 2000")
        try:
            chunker = Chuncker(max_chunk_size=max_chunk_size)
            chunker.process_document(target_file)
            out_path = Path(output_file)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = [chunk.model_dump() for chunk in chunker.all_chunks]
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Ingestion complete! {len(payload)}")
        except Exception as e:
            print(f"An error occurred during ingestion: {e}")

    def search(self, query: str, k: int = 10, chunked_file: str | Path = CHUNKED_FILE,
               corpus_type: CorpusType | None = None) -> list[dict[str, Any]]:
        clean = self._clean_query(query)
        if not clean:
            print("Invalid empty query")
            return []
        retriever = self._build_retriever(chunked_file, k)
        if not retriever:
            return []
        try:
            ranked = retriever.retrieve(query=clean, corpus_type=corpus_type or "code", k=k)
            for item in ranked:
                print(
                    f"file_path: {item.get('file_path')}\n"
                    f"first_character_index: {item.get('first_character_index')}\n"
                    f"last_character_index: {item.get('last_character_index')}\n"
                )
            return ranked
        except Exception as e:
            print(f"Error during search: {e}")
            return []

    def search_dataset(self, dataset_path: str, k: int = 10, chunked_files: str = CHUNKED_FILE,
                       saved_directory: str = "data/output/search_results") -> None:
        retriever = self._build_retriever(chunked_files, k)
        if not retriever:
            return
        try:
            retriever.search_dataset(
                dataset_path=dataset_path, k=k, save_directory=saved_directory
            )
        except Exception as e:
            print(f"Error occurred during the search operation: {e}")

    def answer(self, query: str, k: int = 5, model_name: str = DEFAULT_MODEL_NAME,
               max_new_tokens: int = 256, corpus_type: CorpusType = "code") -> dict[str, Any]:
        clean = self._clean_query(query)
        if not clean:
            fallback = MinimalAnswer(
                question_id="q_1",
                question="",
                retrieved_sources=[],
                answer="No question provided.",
            )
            print(fallback.answer)
            return fallback.model_dump()

        sources: list[MinimalSource] = []
        retriever = self._build_retriever(CHUNKED_FILE, k)
        if retriever:
            try:
                raw = retriever.retrieve(query=clean, corpus_type=corpus_type or "code", k=k)
                sources = [MinimalSource.model_validate(src) for src in raw]
            except Exception as e:
                print(e)

        try:
            generator = AnswerGeneration(model_name=model_name)
            search_item = MinimalSearchResults(
                question_id="q_1", question=clean, retrieved_sources=sources
            )
            result = generator.answer_search_result(item=search_item, max_new_tokens=max_new_tokens)
            print(result.answer)
            return result.model_dump()
        except Exception:
            return MinimalAnswer(
                question_id="q_1",
                question=clean,
                retrieved_sources=sources,
                answer="Unable to generate an answer due to an internal error.",
            ).model_dump()

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str = "data/output/search_results_and_answer",
                       model_name: str = DEFAULT_MODEL_NAME,
                       max_new_tokens: int = 256) -> dict[str, Any]:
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
    fire.Fire(RagCLI)


if __name__ == "__main__":
    main()