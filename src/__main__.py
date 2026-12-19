import json
from pathlib import Path
from typing import Any, Literal, cast
from tqdm import tqdm

import fire
from pydantic import ValidationError

from src.chunker import Chunker
from src.data_validation import (
    MinimalSearchResults,
    MinimalSource
    )

from src.generator import AnswerGeneration
from src.indexer import Index
from src.retriever import Retriever

CHUNKED_FILE = "data/processed/chunks.json"
TARGET_FILE = "data/raw/vllm-0.10.1"
DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"
CorpusType = Literal["code", "docs"]
SAVED_DIRECTORY = "data/output/search_results_and_answer"


def _has_overlap_iou(gold: dict[str, Any], source: dict[str, Any]) -> bool:
    if gold.get("file_path") != source.get("file_path"):
        return False

    g_start = int(gold.get("first_character_index", 0))
    g_end = int(gold.get("last_character_index", 0))
    s_start = int(source.get("first_character_index", 0))
    s_end = int(source.get("last_character_index", 0))

    inter = min(g_end, s_end) - max(g_start, s_start)
    union = max(g_end, s_end) - min(g_start, s_start)
    return inter > 0 and union > 0 and (inter / union) >= 0.5


class RagCLI:

    def _clean_query(self, query: str) -> str:
        return query.strip() if isinstance(query, str) else ""

    def _build_retriever(self, chunked_file: str | Path, k: int = 1
                         ) -> Retriever | None:
        if k <= 0:
            print(f"k={k} must be a positive integer")
            return None
        path = Path(chunked_file)
        if not path.is_file():
            print(f"Missing file {path}")
            return None
        idx = Index()
        idx.filter_docs(path)
        return Retriever(index=idx, chunks_file=path)

    def index(self, max_chunk_size: int = 1500,
              output_file: str | Path = CHUNKED_FILE,
              target_file: str | Path = TARGET_FILE) -> None:
        if not 600 < max_chunk_size <= 2000:
            raise ValueError("max_chunk_size must be between 600 and 2000")
        try:
            chunker = Chunker(max_chunk_size=max_chunk_size)
            chunker.process_document(str(target_file))
            out_path = Path(output_file)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = [chunk.model_dump() for chunk in chunker.all_chunks]
            out_path.write_text(json.dumps(payload, indent=2))
            print(f"Ingestion complete! {len(payload)}")
        except Exception as e:
            print(f"An error occurred during ingestion: {e}")

    def search(self, query: str, k: int = 10,
               chunked_file: str | Path = CHUNKED_FILE,
               corpus_type: CorpusType | None = None) -> list[dict[str, Any]]:
        clean = self._clean_query(query)
        if not clean:
            print("Invalid empty query")
            return []
        retriever = self._build_retriever(chunked_file, k)
        if not retriever:
            return []
        try:
            ranked = retriever.retrieve(
                query=clean, corpus_type=corpus_type or "code", k=k)
            return ranked
        except Exception as e:
            print(f"Error during search: {e}")
            return []

    def search_dataset(self, dataset_path: str, k: int = 10,
                       chunked_files: str = CHUNKED_FILE,
                       saved_directory: str = "data/output/search_results"
                       ) -> None:
        retriever = self._build_retriever(chunked_files, k)
        if not retriever:
            return
        try:
            retriever.search_dataset(
                dataset_path=dataset_path, k=k, save_directory=saved_directory
            )
        except Exception as e:
            print(f"Error occurred during the search operation: {e}")

    def answer(self, query: str, k: int = 5,
               model_name: str = DEFAULT_MODEL_NAME,
               max_new_tokens: int = 256, corpus_type: CorpusType = "code",
               chunked_file: str | Path = CHUNKED_FILE
               ) -> dict[str, Any] | None:
        clean = self._clean_query(query)
        if not clean:
            msg = "No question provided"
            print(f"\nAnswer: {msg}\n")
            return None

        sources: list[MinimalSource] = []
        retriever = self._build_retriever(chunked_file, k)
        if retriever:
            try:
                raw = retriever.retrieve(
                    query=clean, corpus_type=corpus_type or "code", k=k)
                sources = [MinimalSource.model_validate(src) for src in raw]
            except Exception as e:
                print(e)

        try:
            generator = AnswerGeneration(model_name=model_name)
            search_item = MinimalSearchResults(
                question_id="q_1", question=clean, retrieved_sources=sources
            )
            result = generator.answer_search_result(
                item=search_item, max_new_tokens=max_new_tokens)
            print(result.answer)
            payload = cast(dict[str, Any], result.model_dump())
            return payload
        except Exception as e:
            msg = f"Error generating answer: {e}"
            print(msg)
            return None

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str = SAVED_DIRECTORY,
                       model_name: str = DEFAULT_MODEL_NAME,
                       max_new_tokens: int = 256) -> dict[str, Any]:
        try:
            generator = AnswerGeneration(model_name=model_name)
            result = generator.answer_dataset(
                student_search_results_path=student_search_results_path,
                save_directory=save_directory,
                max_new_tokens=max_new_tokens,
            )
            dumped = cast(dict[str, Any], result.model_dump(mode="json"))
            return dumped
        except (FileNotFoundError, ValueError, ValidationError, OSError) as e:
            print(f"Error in answer_dataset: {e}")
            return {"search_results": [], "k": 0}
        except Exception as e:
            print(f"Unexpected error in answer_dataset: {e}")
            return {"search_results": [], "k": 0}

    def evaluate(self, student_search_results_path: str,
                 dataset_path: str, k: int = 5
                 ) -> dict[str, float]:
        try:
            pred = json.loads(
                Path(student_search_results_path).read_text(encoding="utf-8")
            )
            gt = json.loads(Path(dataset_path).read_text(encoding="utf-8"))

            gt_items = (
                gt.get("rag_questions", gt) if isinstance(gt, dict) else gt
            )
            gt_map = {
                str(q.get("question_id")): q.get("sources", [])
                for q in gt_items
                if isinstance(q, dict)
            }

            cutoff = k if k > 0 else 5
            recalls: list[float] = []
            results = (
                pred.get("search_results", [])
                if isinstance(pred, dict)
                else []
            )
            for result in tqdm(results, desc="Evaluating"):
                if not isinstance(result, dict):
                    continue
                golds = gt_map.get(str(result.get("question_id", "")), [])
                if not golds:
                    continue
                raw_preds = result.get("retrieved_sources", [])
                if not isinstance(raw_preds, list):
                    continue
                preds = raw_preds[:cutoff]
                hits = sum(
                    1
                    for gold in golds
                    if isinstance(gold, dict)
                    and any(
                        isinstance(src, dict)
                        and _has_overlap_iou(gold, src)
                        for src in preds
                    )
                )
                recalls.append(hits / len(golds))

            score = sum(recalls) / len(recalls) if recalls else 0.0
            print(f"Recall@{cutoff}: {score:.3f} ({score * 100:.1f}%)")
            return {f"recall@{cutoff}": score}

        except Exception as exc:
            print(f"Error during evaluate: {exc}")
            return {f"recall@{k}": 0.0}


def main() -> None:
    fire.Fire(RagCLI)


if __name__ == "__main__":
    main()
