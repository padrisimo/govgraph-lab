"""Answer generation over retrieved context + an LLM judge for faithfulness/relevancy."""

from __future__ import annotations

import json
import re

from govgraph.llm.interfaces import LLMClient
from govgraph.retrieval.base import Source, format_context

ANSWER_SYSTEM = """You answer questions about the EU AI Act using ONLY the provided context.
Cite the article number for every claim in the form [Art. N].
If the context does not contain the answer, reply exactly: Not found in the provided sources.
Be concise: at most 120 words."""

JUDGE_SYSTEM = """You are a strict evaluator of answers about the EU AI Act.
Return ONLY a JSON object with keys:
- "faithful": true if every factual claim in the candidate answer is supported by the context;
- "relevant": true if the candidate answers the question and agrees with the reference answer
  on its key points;
- "reason": one short sentence explaining the verdict.
An abstention ("Not found in the provided sources.") makes no factual claims: count it as
faithful, and as not relevant.
No markdown, no extra text."""


def answer_question(llm: LLMClient, question: str, sources: list[Source]) -> str:
    prompt = f"Context:\n{format_context(sources)}\n\nQuestion: {question}"
    return llm.complete([{"role": "user", "content": prompt}], system=ANSWER_SYSTEM, max_tokens=300)


def parse_verdict(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"faithful": False, "relevant": False, "reason": "unparseable judge output"}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"faithful": False, "relevant": False, "reason": "unparseable judge output"}
    return {
        "faithful": bool(data.get("faithful")),
        "relevant": bool(data.get("relevant")),
        "reason": str(data.get("reason", "")),
    }


def judge_answer(
    llm: LLMClient, question: str, reference: str, answer: str, sources: list[Source]
) -> dict:
    prompt = (
        f"Context:\n{format_context(sources)}\n\n"
        f"Question: {question}\n\nReference answer: {reference}\n\nCandidate answer: {answer}"
    )
    return parse_verdict(
        llm.complete([{"role": "user", "content": prompt}], system=JUDGE_SYSTEM, max_tokens=200)
    )
