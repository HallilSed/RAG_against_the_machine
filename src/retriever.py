import json
from pathlib import Path
from typing import Any, Literal

from src.data_validation import (
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    RagDataset,
)
from src.indexer import Index, CHUNKS_FILE
from tqdm import tqdm

CorpusType = Literal["code", "docs"]


class Retriever:
    def __init__(self, index: Index | None = None,
                 chunks_file: Path = CHUNKS_FILE) -> None:
        self.index = index if index is not None else Index()
        if not hasattr(self.index, "code_postings"):
            self.index.filter_docs(chunks_file)

    def _corpus(self, corpus_type: CorpusType) -> tuple[Any, Any, Any, Any]:
        if corpus_type == "docs":
            return (
                self.index.docs_tokenizer,
                self.index.docs_token_to_id,
                self.index.docs_postings,
                self.index.doc_chunks,
            )
        return (
            self.index.code_tokenizer,
            self.index.code_token_to_id,
            self.index.code_postings,
            self.index.code_chunks,
        )

    def retrieve(self, query: str, corpus_type: CorpusType = "code",
                 k: int = 10
                 ) -> list[dict]:
        if not query.strip() or k <= 0:
            return []

        tokenizer, token_to_id, postings, chunks = self._corpus(corpus_type)
        if not chunks or not postings or not token_to_id:
            return []

        scores = [0.0] * len(chunks)
        for token in tqdm(tokenizer(query), desc="Search in progress"):
            token_id = token_to_id.get(token)
            if token_id is None:
                continue
            for doc_id, term_score in postings.get(token_id, []):
                scores[doc_id] += term_score

        ranked = sorted(
            ((score, doc_id)
             for doc_id, score in enumerate(scores) if score > 0.0),
            reverse=True,
        )

        return [
            MinimalSource(
                file_path=chunks[doc_id]["file_path"],
                first_character_index=chunks[doc_id]["first_character_index"],
                last_character_index=chunks[doc_id]["last_character_index"],
            ).model_dump()
            for _, doc_id in ranked[:k]
        ]

    def search_dataset(self, dataset_path: str | Path, k: int = 10,
                       save_directory: str | Path = "data/processed"
                       ) -> None:
        ds_path = Path(dataset_path)
        if not ds_path.exists():
            raise FileNotFoundError(
                f"Dataset path {dataset_path} does not exist."
                )

        resolved_corpus: CorpusType = (
            ("docs" if "doc" in ds_path.name.lower() else "code")
        )

        data = json.loads(ds_path.read_text(encoding="utf-8"))

        if isinstance(data, dict) and "rag_questions" in data:
            items = RagDataset.model_validate(data).rag_questions
        elif isinstance(data, dict):
            items = data.get("questions", [])
        elif isinstance(data, list):
            items = data
        else:
            items = []

        results: list[MinimalSearchResults] = []
        for item in tqdm(items, desc="Search dataset"):
            if hasattr(item, "question"):
                qid = str(item.question_id)
                question = str(item.question).strip()
            elif isinstance(item, dict):
                qid = str(item.get("question_id", ""))
                question = str(item.get("question", "")).strip()
            else:
                continue

            if not question:
                continue

            sources = [
                MinimalSource.model_validate(src)
                for src in self.retrieve(
                    query=question, corpus_type=resolved_corpus, k=k
                    )
            ]
            results.append(
                MinimalSearchResults(
                    question_id=qid,
                    question=question,
                    retrieved_sources=sources,
                )
            )

        payload = StudentSearchResults(
            search_results=results, k=k).model_dump()

        out_dir = Path(save_directory)
        out_file = out_dir / f"search_result_{ds_path.name}"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(payload, indent=2))
        print(f"Student search result is saved inside {out_file}")
        # return payload
