import json
from pathlib import Path

import fire
from tqdm import tqdm
from typing import Any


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
    
    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        k: int = 5,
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
                str(q.get("question_id", q.get("id", ""))): q.get("sources", [])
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
            for result in tqdm(results, desc="Evaluating", unit="q"):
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
            return {f"Recall@{cutoff}: {score:.3f} ({score * 100:.1f}%)"}

        except Exception as exc:
            print(f"Error during evaluate: {exc}")
            return {f"recall@{k}": 0.0}


def main() -> None:
    fire.Fire(RagCLI)

if __name__ == "__main__":
    main()