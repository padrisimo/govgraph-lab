"""Phase 3 evaluation runner: compares retrieval strategies A/B/C/D on evals/golden.yaml.

Run: uv run python evals/run_eval.py  (or `make eval`)
Writes evals/results/<timestamp>.json and .md with config, git SHA and per-type metrics.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import yaml

from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.llm import BedrockEmbedder, BedrockLLMClient, CachedEmbedder, CachedLLMClient
from govgraph.retrieval.base import Source
from govgraph.retrieval.graphrag import GraphRagRetriever
from govgraph.retrieval.hybrid import HybridRetriever
from govgraph.retrieval.metrics import recall_at_k, reciprocal_rank
from govgraph.retrieval.qa import answer_question, judge_answer
from govgraph.retrieval.text2cypher import Text2CypherRetriever
from govgraph.retrieval.vector import VectorRetriever

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "evals" / "golden.yaml"
CALIBRATION = ROOT / "evals" / "judge_calibration.yaml"
RESULTS = ROOT / "evals" / "results"
CACHE_DIR = ROOT / "data" / "cache" / "llm"
EMBED_CACHE_DIR = ROOT / "data" / "cache" / "embed"
VALID_TYPES = {"single_hop", "multi_hop", "aggregation", "global"}
STRATEGIES = ["vector", "hybrid", "graphrag", "text2cypher"]


def load_golden(path: Path = GOLDEN) -> list[dict]:
    questions = yaml.safe_load(path.read_text(encoding="utf-8"))
    seen: set[str] = set()
    for item in questions:
        assert item["id"] not in seen, f"duplicate id {item['id']}"
        seen.add(item["id"])
        assert item["type"] in VALID_TYPES, f"bad type in {item['id']}"
        assert item["expected_articles"], f"no expected articles in {item['id']}"
        assert all(isinstance(n, int) for n in item["expected_articles"]), item["id"]
    return questions


def git_sha() -> str:
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    return f"{sha}-dirty" if dirty else sha


def build_retrievers(names: list[str], driver, embedder, llm, database: str) -> dict:
    builders = {
        "vector": lambda: VectorRetriever(driver, embedder, database=database),
        "hybrid": lambda: HybridRetriever(driver, embedder, database=database),
        "graphrag": lambda: GraphRagRetriever(driver, embedder, database=database),
        "text2cypher": lambda: Text2CypherRetriever(driver, llm, database=database),
    }
    return {name: builders[name]() for name in names}


def run_calibration(llm, path: Path = CALIBRATION) -> dict | None:
    if not path.exists():
        return None
    items = yaml.safe_load(path.read_text(encoding="utf-8"))
    faithful_agree = relevant_agree = 0
    for item in items:
        context = [Source(kind="context", id=item["id"], article=None, text=item["context"])]
        verdict = judge_answer(
            llm, item["question"], item["reference_answer"], item["answer"], context
        )
        faithful_agree += int(verdict["faithful"] == item["human_faithful"])
        relevant_agree += int(verdict["relevant"] == item["human_relevant"])
    n = len(items)
    return {
        "n": n,
        "faithful_agreement": faithful_agree / n,
        "relevant_agreement": relevant_agree / n,
    }


def summarize(rows: list[dict], strategies: list[str]) -> dict:
    def agg(subset: list[dict]) -> dict:
        out = {}
        for name in strategies:
            items = [r for r in subset if r["strategy"] == name]
            n = len(items)
            out[name] = {
                "n": n,
                "recall": sum(r["recall"] for r in items) / n if n else 0.0,
                "mrr": sum(r["mrr"] for r in items) / n if n else 0.0,
                "faithful": sum(r["faithful"] for r in items) / n if n else 0.0,
                "relevant": sum(r["relevant"] for r in items) / n if n else 0.0,
                "failed_queries": sum(1 for r in items if r.get("error")),
            }
        return out

    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[row["type"]].append(row)
    return {"overall": agg(rows), "by_type": {t: agg(items) for t, items in by_type.items()}}


def render_markdown(meta: dict, summary: dict, strategies: list[str], k: int) -> str:
    lines = [
        f"# Eval run {meta['timestamp']}",
        "",
        f"- git SHA: `{meta['git_sha']}`",
        f"- embed model: `{meta['embed_model_id']}`",
        f"- answer model: `{meta['answer_model_id']}`",
        f"- k: {k}",
        f"- questions: {meta['n_questions']}",
        f"- strategies: {', '.join(strategies)}",
    ]
    if meta.get("calibration"):
        cal = meta["calibration"]
        lines.append(
            f"- judge calibration (n={cal['n']}): faithful agreement "
            f"{cal['faithful_agreement']:.2f}, relevant agreement {cal['relevant_agreement']:.2f}"
        )
    lines += ["", "## Overall", ""]
    lines.append("| strategy | recall@k | MRR | faithful | relevant | failed queries |")
    lines.append("|---|---|---|---|---|---|")
    for name in strategies:
        m = summary["overall"][name]
        lines.append(
            f"| {name} | {m['recall']:.3f} | {m['mrr']:.3f} | {m['faithful']:.3f} "
            f"| {m['relevant']:.3f} | {m['failed_queries']} |"
        )
    lines += ["", "## By question type", ""]
    lines.append("| type | strategy | n | recall@k | MRR | faithful | relevant |")
    lines.append("|---|---|---|---|---|---|---|")
    for qtype, per_strategy in summary["by_type"].items():
        for name in strategies:
            m = per_strategy[name]
            lines.append(
                f"| {qtype} | {name} | {m['n']} | {m['recall']:.3f} | {m['mrr']:.3f} "
                f"| {m['faithful']:.3f} | {m['relevant']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--strategies", default=",".join(STRATEGIES))
    parser.add_argument("--limit", type=int, default=0, help="only first N questions")
    parser.add_argument("--no-answers", action="store_true", help="retrieval metrics only")
    args = parser.parse_args()

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    questions = load_golden()
    if args.limit:
        questions = questions[: args.limit]

    settings = get_settings()
    embedder = CachedEmbedder(BedrockEmbedder(), EMBED_CACHE_DIR)
    raw_llm = BedrockLLMClient()
    llm = CachedLLMClient(raw_llm, CACHE_DIR)

    rows: list[dict] = []
    with get_driver() as driver:
        retrievers = build_retrievers(
            strategies, driver, embedder, llm, database=settings.neo4j_database
        )
        for item in questions:
            for name in strategies:
                retriever = retrievers[name]
                sources = retriever.retrieve(item["question"], k=args.k)
                retrieved = [s.article for s in sources if s.article is not None]
                row = {
                    "id": item["id"],
                    "type": item["type"],
                    "strategy": name,
                    "question": item["question"],
                    "expected": item["expected_articles"],
                    "retrieved": retrieved,
                    "recall": recall_at_k(set(item["expected_articles"]), retrieved, args.k),
                    "mrr": reciprocal_rank(set(item["expected_articles"]), retrieved),
                    "error": getattr(retriever, "last_error", None),
                    "cypher": getattr(retriever, "last_query", None),
                }
                if not args.no_answers:
                    answer = answer_question(llm, item["question"], sources)
                    verdict = judge_answer(
                        llm, item["question"], item["reference_answer"], answer, sources
                    )
                    row.update(
                        answer=answer,
                        faithful=int(verdict["faithful"]),
                        relevant=int(verdict["relevant"]),
                        judge_reason=verdict["reason"],
                    )
                else:
                    row.update(faithful=0, relevant=0)
                rows.append(row)

    calibration = None if args.no_answers else run_calibration(llm)
    meta = {
        "timestamp": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "git_sha": git_sha(),
        "embed_model_id": embedder.model_id,
        "answer_model_id": raw_llm.model_id,
        "k": args.k,
        "n_questions": len(questions),
        "strategies": strategies,
        "answers": not args.no_answers,
        "calibration": calibration,
    }
    summary = summarize(rows, strategies)
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = f"eval-{meta['timestamp']}"
    (RESULTS / f"{stem}.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "rows": rows}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    (RESULTS / f"{stem}.md").write_text(
        render_markdown(meta, summary, strategies, args.k), encoding="utf-8"
    )
    print(render_markdown(meta, summary, strategies, args.k))
    print(f"saved: evals/results/{stem}.json and .md")


if __name__ == "__main__":
    main()
