import json
from pathlib import Path
from src.data_validation import MinimalSource, RagDataset, StudentSearchResults


def _iou(a: MinimalSource, b: MinimalSource) -> float:
    if a.file_path != b.file_path:
        return 0.0
    inter = max(0, min(a.last_character_index, b.last_character_index) - max(a.first_character_index, b.first_character_index))
    if inter == 0:
        return 0.0
    union = max(a.last_character_index, b.last_character_index) - min(a.first_character_index, b.first_character_index)
    return inter / union if union > 0 else 0.0


def recall_at_k(retrieved: list[MinimalSource], gt: list[MinimalSource], k: int, thresh: float = 0.05) -> float:
    if not gt:
        return 1.0
    if k <= 0 or not retrieved:
        return 0.0
    hits = sum(1 for g in gt if any(_iou(r, g) > thresh for r in retrieved[:k]))
    return hits / len(gt)


def evaluate_file(student_path: str, gt_path: str, ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, float]:
    s_data = StudentSearchResults.model_validate(json.loads(Path(student_path).read_text(encoding="utf-8")))
    g_data = RagDataset.model_validate(json.loads(Path(gt_path).read_text(encoding="utf-8")))
    gt_map = {q.question_id: q.sources for q in g_data.rag_questions if hasattr(q, "sources")}
    items = [x for x in s_data.search_results if x.question_id in gt_map]
    if not items:
        return {f"recall@{k}": 0.0 for k in ks}
    return {
        f"recall@{k}": sum(recall_at_k(x.retrieved_sources, gt_map[x.question_id], k) for x in items) / len(items)
        for k in ks
    }