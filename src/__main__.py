import json
from pathlib import Path
import fire
from tqdm import tqdm
from src.data_validation import MinimalSearchResults, MinimalSource, StudentSearchResults
from src.evaluator import evaluate_file
from src.generator import AnswerGeneration, DEFAULT_MODEL_NAME
from src.my_indexer import CHUNKS_FILE, Index
from src.retriever import CorpusType, Retriever


class RagCLI:
    def index(self, max_chunk_size: int = 2000, raw_dir: str = "data/raw/vllm-0.10.1", output_dir: str = "data/processed") -> dict:
        if max_chunk_size <= 0:
            return {"error": "invalid max_chunk_size"}
        from src.chunker import Chunker  # type: ignore

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        c = Chunker(max_chunk_size=min(max_chunk_size, 2000))
        c.process_document(raw_dir)
        chunks_path = out / "chunks.json"
        chunks_path.write_text(json.dumps([x.model_dump() for x in c.all_chunks], indent=2), encoding="utf-8")
        return {"indexed_chunks": len(c.all_chunks)}

    def search(self, query: str, k: int = 10, chunks_file: str = str(CHUNKS_FILE), corpus_type: CorpusType = "code") -> list[dict]:
        if not query or not query.strip() or k <= 0:
            return []
        idx = Index()
        idx.filter_docs(Path(chunks_file))
        res = Retriever(idx, Path(chunks_file)).retrieve(query.strip(), corpus_type=corpus_type, k=k)
        for r in res:
            print(f"{r['file_path']} [{r['first_character_index']}:{r['last_character_index']}]")
        return res

    def search_dataset(self, dataset_path: str, k: int = 10, save_directory: str = "data/output/search_results", chunks_file: str = str(CHUNKS_FILE), corpus_type: CorpusType | None = None) -> dict:
        ds = Path(dataset_path)
        if not ds.is_file() or k < 0:
            return {"search_results": [], "k": max(0, k)}
        raw = json.loads(ds.read_text(encoding="utf-8"))
        items = raw.get("rag_questions", raw) if isinstance(raw, dict) else raw
        ctype = corpus_type or ("docs" if "doc" in ds.name.lower() else "code")
        idx = Index()
        idx.filter_docs(Path(chunks_file))
        ret = Retriever(idx, Path(chunks_file))
        out_items: list[MinimalSearchResults] = []
        for i, item in enumerate(tqdm(items, desc="Searching"), 1):
            q = (item.get("question", "") if isinstance(item, dict) else str(item)).strip()
            if not q:
                continue
            qid = str(item.get("question_id", f"q_{i}")) if isinstance(item, dict) else f"q_{i}"
            srcs = [MinimalSource.model_validate(s) for s in (ret.retrieve(q, ctype, k) if k > 0 else [])]
            out_items.append(MinimalSearchResults(question_id=qid, question=q, retrieved_sources=srcs))
        payload = StudentSearchResults(search_results=out_items, k=k)
        out_dir = Path(save_directory)
        out_file = out_dir if out_dir.suffix.lower() == ".json" else out_dir / ds.name
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(payload.model_dump(mode="json"), indent=2), encoding="utf-8")
        return payload.model_dump(mode="json")

    def answer(self, query: str, k: int = 5, chunks_file: str = str(CHUNKS_FILE), corpus_type: CorpusType = "code", model_name: str = DEFAULT_MODEL_NAME) -> str:
        if not query or not query.strip():
            return "No question provided."
        srcs = [MinimalSource.model_validate(s) for s in self.search(query, k=k, chunks_file=chunks_file, corpus_type=corpus_type)] if k > 0 else []
        ans = AnswerGeneration(model_name).generate_answer(query.strip(), srcs)
        print(ans)
        return ans

    def answer_dataset(self, student_search_results_path: str, save_directory: str = "data/output/search_results_and_answer", model_name: str = DEFAULT_MODEL_NAME) -> dict:
        p = Path(student_search_results_path)
        if not p.is_file():
            return {"search_results": [], "k": 0}
        return AnswerGeneration(model_name).answer_dataset(str(p), save_directory).model_dump(mode="json")

    def evaluate(self, student_search_results_path: str, dataset_path: str) -> dict[str, float]:
        if not Path(student_search_results_path).is_file() or not Path(dataset_path).is_file():
            return {}
        scores = evaluate_file(student_search_results_path, dataset_path)
        for name, val in scores.items():
            print(f"{name}: {val:.3f}")
        return scores


def main() -> None:
    try:
        fire.Fire(RagCLI)
    except Exception as exc:
        print(f"CLI error: {exc}")


if __name__ == "__main__":
    main()