"""检索效果量化评测：在固定问题集上统计 Recall@1/3/5、MRR@5 与命中分数。

在容器内运行：
  python3 scripts/eval_retrieval.py /app/scripts/eval_questions.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from app.config import load_settings
from app.vectorstore import KnowledgeBase


def metrics_for(questions: list[dict], k: int = 5, exclude: set[str] | None = None) -> dict:
    exclude = exclude or set()
    kb = KnowledgeBase(load_settings())
    total = 0
    hit1 = hit3 = hit5 = 0
    reciprocal = 0.0
    correct_scores: list[float] = []
    by_set: dict[str, dict] = {}
    details: list[dict] = []

    started = time.time()
    for item in questions:
        question = item["q"]
        expected = set(item["expected"])
        hits = kb.hybrid_search(question, k=k + len(exclude))
        hits = [hit for hit in hits if hit[0].metadata.get("filename", "") not in exclude][:k]
        files = [hit[0].metadata.get("filename", "") for hit in hits]
        rank = next((index + 1 for index, name in enumerate(files) if name in expected), None)
        total += 1
        if rank is not None:
            if rank == 1:
                hit1 += 1
            if rank <= 3:
                hit3 += 1
            hit5 += 1
            reciprocal += 1.0 / rank
            correct_scores.append(float(hits[rank - 1][1]))
        bucket = by_set.setdefault(item.get("set", "all"), {"total": 0, "hit1": 0, "hit3": 0, "hit5": 0, "rr": 0.0})
        bucket["total"] += 1
        if rank is not None:
            bucket["hit1"] += int(rank == 1)
            bucket["hit3"] += int(rank <= 3)
            bucket["hit5"] += 1
            bucket["rr"] += 1.0 / rank
        details.append({"q": question, "rank": rank, "top": files[:3]})

    elapsed = time.time() - started

    def pack(count: int) -> dict:
        return {
            "total": count,
            "recall@1": round(hit1 / max(total, 1), 4),
            "recall@3": round(hit3 / max(total, 1), 4),
            "recall@5": round(hit5 / max(total, 1), 4),
            "mrr@5": round(reciprocal / max(total, 1), 4),
            "avg_correct_score": round(sum(correct_scores) / max(len(correct_scores), 1), 6),
            "chunks": kb.count(),
        }

    result = pack(total)
    result["by_set"] = {
        name: {
            "total": value["total"],
            "recall@1": round(value["hit1"] / max(value["total"], 1), 4),
            "recall@3": round(value["hit3"] / max(value["total"], 1), 4),
            "recall@5": round(value["hit5"] / max(value["total"], 1), 4),
            "mrr@5": round(value["rr"] / max(value["total"], 1), 4),
        }
        for name, value in by_set.items()
    }
    result["elapsed_seconds"] = round(elapsed, 1)
    result["misses"] = [item["q"][:80] for item in details if item["rank"] is None][:20]
    return result


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "/app/scripts/eval_questions.json")
    questions = json.loads(path.read_text(encoding="utf-8"))
    exclude = {item.strip() for item in os.getenv("EVAL_EXCLUDE", "").split(",") if item.strip()}
    result = metrics_for(questions, exclude=exclude)
    result["excluded"] = sorted(exclude)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
