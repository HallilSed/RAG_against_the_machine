
import json
from pathlib import Path
from typing import Any
import fire
from pydantic import ValidationError
from src.chuncker import Chuncker
from src.data_validation import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
)
from src.generator import AnswerGeneration, DEFAULT_MODEL_NAME
from src.indexer import CHUNKS_FILE, Index
from src.retriever import CorpusType, Retriever
from src.data_validation import MinimalSource


INDEXED_SOURCES = Path("data/raw/vllm-0.10.1")


class RagCLI:
    """Command-Line Interface for the RAG Pipeline."""

    def index(self, max_chunk_size: int = 1500, target_dir: str = str(INDEXED_SOURCES),
              output_file: str = str(CHUNKS_FILE)) -> None:
        """Ingest target_dir files into chunks and write index data under output_file."""
        if max_chunk_size <= 0:
            print(f"Invalid max_chunk_size ({max_chunk_size}); using default 2000.")
            max_chunk_size = 1500

        try:
            chuncker = Chuncker(max_chunk_size=1500)
            chuncker.process_document(target_dir)

            out_path = Path(output_file)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            serialized = [chunk.model_dump() for chunk in chuncker.all_chunks]

            out_path.write_text(
                json.dumps(serialized, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(
                f"Ingestion complete! Indexed {len(serialized)} chunks to {out_path}."
            )
        except Exception as exc:
            print(f"Error during index operation: {exc}")

    def search(self, query: str, k: int = 5, chunks_file: str = str(CHUNKS_FILE),
               corpus_type: CorpusType | None = None
               ) -> list[dict[str, Any]]:
        """Return the top-k source locations for a single query."""
        clean_query = query.strip() if isinstance(query, str) else ""
        if not clean_query or k <= 0:
            print(f"Invalid inputs (query='{query}', k={k}). Returning empty results.")
            return []

        c_file = Path(chunks_file)
        if not c_file.exists() or not c_file.is_file():
            print(f"Chunks file not found: {chunks_file}")
            return []

        try:
            idx = Index()
            idx.filter_docs(c_file)
            retriever = Retriever(index=idx, chunks_file=c_file)
            resolved_corpus = corpus_type or "code"
            results = retriever.retrieve(
                query=clean_query, corpus_type=resolved_corpus, k=k
            )

            for item in results:
                print(
                    f"{item.get('file_path')} "
                    f"[{item.get('first_character_index')}:{item.get('last_character_index')}]"
                )
            return results
        except Exception as exc:
            print(f"Error during search operation: {exc}")
            return []

    def search_dataset(self, dataset_path: str, k: int = 10,
                       save_directory: str = "data/output/search_results",
                       chunks_file: str = str(CHUNKS_FILE),
                       corpus_type: CorpusType | None = None) -> dict[str, Any]:
        """Run search over a dataset JSON file/directory and write StudentSearchResults."""
        if k <= 0:
            print(f"Warning: k must be positive (received {k}). Setting k=10.")
            k = 10

        c_file = Path(chunks_file)
        if not c_file.exists() or not c_file.is_file():
            print(f"Chunks file not found: {chunks_file}")
            return {"search_results": [], "k": k}

        try:
            idx = Index()
            idx.filter_docs(c_file)
            retriever = Retriever(index=idx, chunks_file=c_file)
            return retriever.search_dataset(
                dataset_path=dataset_path,
                k=k,
                save_directory=save_directory,
                corpus_type=corpus_type,
            )
        except (FileNotFoundError, ValueError, ValidationError, OSError) as exc:
            print(f"Error in search_dataset: {exc}")
            return {"search_results": [], "k": k}
        except Exception as exc:
            print(f"Unexpected error in search_dataset: {exc}")
            return {"search_results": [], "k": k}

    def answer(self, query: str, k: int = 5, chunks_file: str = str(CHUNKS_FILE),
               corpus_type: CorpusType | None = None,
               model_name: str = DEFAULT_MODEL_NAME,
               max_new_tokens: int = 256) -> dict[str, Any]:
        """Answer a single query using retrieved context and LLM generation."""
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

        sources: list[MinimalSource] = []
        c_file = Path(chunks_file)
        if k > 0 and c_file.exists() and c_file.is_file():
            try:
                idx = Index()
                idx.filter_docs(c_file)
                retriever = Retriever(index=idx, chunks_file=c_file)
                resolved_corpus: CorpusType = corpus_type or "code"
                raw_sources = retriever.retrieve(
                    query=clean_query,
                    corpus_type=resolved_corpus,
                    k=k,
                )
                sources = [MinimalSource.model_validate(src) for src in raw_sources]
            except Exception as exc:
                print(f"Warning: Failed retrieval step during answer: {exc}")

        try:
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
                retrieved_sources=sources,
                answer="Unable to generate an answer due to an internal error.",
            )
            return fallback.model_dump()

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str = "data/output/search_results_and_answer",
                       model_name: str = DEFAULT_MODEL_NAME,
                       max_new_tokens: int = 256) -> dict[str, Any]:
        """Generate answers for a student search results JSON file."""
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

    
    def evaluate(
        self, student_search_results_path: str, dataset_path: str, k: int = 5
    ) -> dict[str, float]:
        try:
            pred = json.loads(Path(student_search_results_path).read_text())
            gt = json.loads(Path(dataset_path).read_text())

            gt_items = gt.get("rag_questions", gt) if isinstance(gt, dict) else gt
            gt_map = {
                str(q.get("question_id", q.get("id"))): q.get("sources", [])
                for q in gt_items
            }

            recalls = []

            for result in pred.get("search_results", []):
                golds = gt_map.get(str(result.get("question_id", "")), [])
                preds = result.get("retrieved_sources", [])[:k]

                if not golds or k <= 0:
                    continue

                hits = 0
                for gold in golds:
                    for source in preds:
                        same_file = gold.get("file_path") == source.get("file_path")
                        start = max(gold.get("first_character_index", 0),
                                    source.get("first_character_index", 0))
                        end = min(gold.get("last_character_index", 0),
                                source.get("last_character_index", 0))

                        if same_file and end > start:
                            hits += 1
                            break

                recalls.append(hits / len(golds))

            score = sum(recalls) / len(recalls) if recalls else 0.0
            print(f"Recall@{k}: {score:.3f}")
            return {f"recall@{k}": score}

        except Exception as exc:
            print(f"Error during evaluate: {exc}")
            return {f"recall@{k}": 0.0}



def main() -> None:
    """Entrypoint for the Python Fire CLI."""
    fire.Fire(RagCLI)


if __name__ == "__main__":
    main()