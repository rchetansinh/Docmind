"""Offline evaluation: retrieval hit-rate@k and answer keyword accuracy.

Usage:  python eval/run_eval.py            # uses real embeddings + configured LLM
        python eval/run_eval.py --retrieval-only   # no LLM needed (fast, free)

Fails (exit 1) if metrics drop below thresholds -> usable as a CI quality gate.
"""

import argparse
import json
import sys
from pathlib import Path

from docmind.config import get_settings
from docmind.ingest import load_file
from docmind.providers import build_embeddings, build_llm
from docmind.rag import RAGService

HERE = Path(__file__).parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--min-hit-rate", type=float, default=0.75)
    ap.add_argument("--min-answer-acc", type=float, default=0.6)
    args = ap.parse_args()

    from langchain_core.vectorstores import InMemoryVectorStore

    s = get_settings()
    store = InMemoryVectorStore(build_embeddings(s))
    if args.retrieval_only:
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        llm = FakeListChatModel(responses=["(retrieval-only run)"])
    else:
        llm = build_llm(s)
    svc = RAGService(store, llm, s)
    svc.ingest(load_file(HERE / "sample_handbook.md"))

    rows = [json.loads(line) for line in (HERE / "dataset.jsonl").read_text().splitlines() if line]
    hits = correct = 0
    for r in rows:
        docs = svc.retrieve(r["question"])
        hit = any(
            d.metadata["source"] == r["expected_source"]
            and all(k.lower() in d.page_content.lower() for k in r["expected_keywords"])
            for d in docs
        )
        hits += hit
        ok = None
        if not args.retrieval_only:
            ans = svc.ask(r["question"]).answer.lower()
            ok = all(k.lower() in ans for k in r["expected_keywords"])
            correct += ok
        print(f"{'PASS' if hit else 'MISS'} retrieval | answer={ok} | {r['question']}")

    n = len(rows)
    hit_rate = hits / n
    print(f"\nhit_rate@{s.top_k} = {hit_rate:.2f}")
    failed = hit_rate < args.min_hit_rate
    if not args.retrieval_only:
        acc = correct / n
        print(f"answer_accuracy = {acc:.2f}")
        failed |= acc < args.min_answer_acc
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
