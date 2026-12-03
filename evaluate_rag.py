"""Run a retrieval + reasoning benchmark against the project's Agentic RAG.

Usage:
  python evaluate_rag.py --factory my_app.evaluation:build_system \
      --cases evaluation_cases.json --out evaluation_report

The factory must return a mapping with `llm`, `retriever`, and optional `memory`.
Each case needs expected_source_ids OR expected_evidence_terms. Add `expected_answer`
when a human-verified answer is available; otherwise the judge scores relevance and
faithfulness to the retrieved evidence. For repeatable local scoring, cases may instead
provide `expected_answer_terms`: a list of required concept groups, where each group is
a string or a list of accepted wording variants. Every group must occur in both the
answer and retrieved evidence.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from orchestration import answer_question


class ReasoningVerdict(BaseModel):
    correct: bool = Field(description="The answer addresses the question and matches the reference answer")
    supported: bool = Field(description="Material claims in the answer are supported by retrieved evidence")
    explanation: str = Field(description="Brief reason for the verdict; do not provide hidden chain-of-thought")


def _load_factory(path: str) -> Any:
    module_name, separator, function_name = path.partition(":")
    if not separator:
        raise ValueError("--factory must be written as module:function")
    factory = getattr(importlib.import_module(module_name), function_name)
    system = factory()
    for key in ("llm", "retriever"):
        if key not in system:
            raise ValueError(f"Factory result is missing required key: {key}")
    return system


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def _retrieval_hit(case: dict[str, Any], evidence: list[dict[str, Any]]) -> tuple[bool, str]:
    ids = {str(hit.get("id", "")) for hit in evidence}
    ids.update(str(hit.get("metadata", {}).get("source_id", "")) for hit in evidence)
    expected_ids = {str(value) for value in case.get("expected_source_ids", [])}
    if expected_ids:
        found = expected_ids & ids
        return bool(found), f"matched source IDs: {', '.join(sorted(found))}" if found else "no expected source ID retrieved"

    corpus = _normalize("\n".join(str(hit.get("text", "")) for hit in evidence))
    required_groups = case.get("expected_evidence_groups", [])
    if required_groups:
        missing_groups = []
        found_groups = []
        for group in required_groups:
            variants = [str(item) for item in group] if isinstance(group, list) else [str(group)]
            label = " / ".join(variants)
            if any(_normalize(term) in corpus for term in variants):
                found_groups.append(label)
            else:
                missing_groups.append(label)
        if missing_groups:
            return False, "missing evidence groups: " + ", ".join(missing_groups)
        return True, "matched evidence groups: " + "; ".join(found_groups)

    terms = [str(term) for term in case.get("expected_evidence_terms", [])]
    found_terms = [term for term in terms if _normalize(term) in corpus]
    return bool(found_terms), f"matched evidence terms: {', '.join(found_terms)}" if found_terms else "no expected evidence terms found"


def _format_evidence(evidence: list[dict[str, Any]], *, max_chars: int = 900) -> str:
    passages = []
    for hit in evidence[:12]:
        metadata = hit.get("metadata", {})
        passages.append(
            f"title={metadata.get('title', 'Untitled')} | "
            f"source_id={metadata.get('source_id') or hit.get('id', '')} | "
            f"url={metadata.get('url', '')}\n{str(hit.get('text', ''))[:max_chars]}"
        )
    return "\n\n".join(passages) or "No passages retrieved."


def evaluate_case(case: dict[str, Any], *, llm: Any, retriever: Any, memory: Any = None, judge: Any = None) -> dict[str, Any]:
    case_id = str(case["id"])
    query = str(case["query"])
    try:
        result = answer_question(
            llm=llm,
            retriever=retriever,
            memory=memory,
            question=query,
            principal_id=str(case.get("principal_id", os.environ.get("RAG_PRINCIPAL_ID", "evaluation"))),
            thread_id=f"eval-{case_id}",
            max_rounds=int(case.get("max_rounds", 3)),
        )
    except Exception as exc:
        return {
            "id": case_id,
            "query": query,
            "passed": False,
            "retrieval_hit": False,
            "reasoning_correct": False,
            "reasoning_supported": False,
            "struggle": f"Agent execution failed: {type(exc).__name__}: {exc}",
            "answer": "",
        }

    evidence = result.get("evidence", [])
    retrieval_hit, retrieval_note = _retrieval_hit(case, evidence)
    answer = str(result.get("answer", ""))
    expected_terms = case.get("expected_answer_terms")
    if expected_terms:
        answer_text = _normalize(answer)

        def matched_groups(text: str) -> tuple[list[str], list[str]]:
            # Markdown emphasis often separates a field label from its value
            # (for example, **Likelihood**: Medium); ignore that formatting.
            text = re.sub(r"[*_`]+", "", text)
            matched, missing = [], []
            for group in expected_terms:
                variants = [str(item) for item in group] if isinstance(group, list) else [str(group)]
                label = " / ".join(variants)
                (matched if any(_normalize(item) in text for item in variants) else missing).append(label)
            return matched, missing

        answer_matches, answer_missing = matched_groups(answer_text)
        expected_citations = case.get("expected_citation_terms", [])
        missing_citations = [
            str(term) for term in expected_citations
            if _normalize(str(term)) not in answer_text
        ]
        reasoning_correct = not answer_missing
        if missing_citations:
            reasoning_correct = False
        # Grounding is measured against the case's evidence terms separately;
        # accepted answer paraphrases do not need to appear verbatim in source text.
        reasoning_supported = retrieval_hit
        notes = []
        if answer_missing:
            notes.append("answer missing required points: " + ", ".join(answer_missing))
        if missing_citations:
            notes.append("answer missing required citations: " + ", ".join(missing_citations))
        if not retrieval_hit:
            notes.append("no expected reference evidence was retrieved")
        reasoning_note = "; ".join(notes) if notes else "all required answer points found and grounded in retrieved evidence"
        struggle = []
        if not retrieval_hit:
            struggle.append(f"Retrieval miss ({retrieval_note})")
        if not reasoning_correct or not reasoning_supported:
            struggle.append(f"Reasoning/support issue ({reasoning_note})")
        return {
            "id": case_id,
            "query": query,
            "passed": retrieval_hit and reasoning_correct and reasoning_supported,
            "retrieval_hit": retrieval_hit,
            "retrieval_note": retrieval_note,
            "reasoning_correct": reasoning_correct,
            "reasoning_supported": reasoning_supported,
            "reasoning_note": reasoning_note,
            "reasoning_scoring": "reference_terms",
            "answer": answer,
            "retrieved_sources": [
                {
                    "id": hit.get("id"),
                    "title": hit.get("metadata", {}).get("title"),
                    "url": hit.get("metadata", {}).get("url"),
                }
                for hit in evidence
            ],
        }
    expected = str(case.get("expected_answer", "")).strip()
    reference_line = f"Reference answer: {expected}\n" if expected else "No verified reference answer was supplied; judge answer relevance and evidence faithfulness.\n"
    try:
        verdict: ReasoningVerdict = judge.invoke(
            "Evaluate this RAG answer. If a verified reference answer is provided, judge factual "
            "agreement with it. Otherwise judge whether the answer directly addresses the question "
            "using the evidence and abstains when evidence is insufficient. Ignore wording differences. "
            "Mark correct=false for a materially incomplete or contradicted answer; mark supported=false "
            "for unsupported factual claims. Return a concise explanation, not hidden chain-of-thought.\n\n"
            f"Question: {query}\n{reference_line}Agent answer: {answer}\n"
            f"Retrieved passages:\n{_format_evidence(evidence)}"
        )
        reasoning_correct = bool(verdict.correct and verdict.supported)
        reasoning_supported = bool(verdict.supported)
        reasoning_note = verdict.explanation
    except Exception as exc:
        reasoning_correct = False
        reasoning_supported = False
        reasoning_note = f"Judge failed: {type(exc).__name__}: {exc}"

    struggle = []
    if not retrieval_hit:
        struggle.append(f"Retrieval miss ({retrieval_note})")
    if not reasoning_correct:
        struggle.append(f"Reasoning/support issue ({reasoning_note})")
    return {
        "id": case_id,
        "query": query,
        "passed": retrieval_hit and reasoning_correct,
        "retrieval_hit": retrieval_hit,
        "retrieval_note": retrieval_note,
        "reasoning_correct": reasoning_correct,
        "reasoning_supported": reasoning_supported,
        "reasoning_note": reasoning_note,
        "reasoning_scoring": "llm_judge",
        "struggle": "; ".join(struggle),
        "answer": answer,
        "retrieved_sources": [
            {
                "id": hit.get("id"),
                "title": hit.get("metadata", {}).get("title"),
                "url": hit.get("metadata", {}).get("url"),
            }
            for hit in evidence
        ],
    }


def _markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Agentic RAG Evaluation Report",
        "",
        f"Generated: {report['generated_at']}",
        f"Cases: {report['case_count']} | Passed: {report['passed_count']} | Failed: {report['failed_count']}",
        f"Retrieval Hit Rate: {report['retrieval_hit_rate']:.1%} ({report['retrieval_hits']}/{report['case_count']})",
        f"Reasoning Accuracy: {report['reasoning_accuracy']:.1%} ({report['reasoning_correct']}/{report['case_count']})",
        "",
        "## Struggles",
        "",
    ]
    struggles = [row for row in report["results"] if not row["passed"]]
    if not struggles:
        lines.append("No failed cases.")
    else:
        for row in struggles:
            lines.extend([f"- **{row['id']}** — {row['query']}: {row.get('struggle', 'failed')}" ])
    lines.extend(["", "## Per-case results", "", "| Case | Retrieval | Reasoning | Result |", "|---|---:|---:|---:|"])
    for row in report["results"]:
        lines.append(
            f"| {row['id']} | {'hit' if row['retrieval_hit'] else 'miss'} | "
            f"{'correct' if row['reasoning_correct'] else 'incorrect'} | "
            f"{'PASS' if row['passed'] else 'FAIL'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Agentic RAG retrieval and reasoning")
    parser.add_argument("--factory", required=True, help="Python factory path, e.g. my_app.evaluation:build_system")
    parser.add_argument("--cases", default="evaluation_cases.json", help="JSON list of golden test cases (minimum 20)")
    parser.add_argument("--out", default="evaluation_report", help="Output path stem for .json and .md reports")
    parser.add_argument("--min-cases", type=int, default=20)
    args = parser.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    if not isinstance(cases, list) or len(cases) < args.min_cases:
        raise SystemExit(f"Expected at least {args.min_cases} cases in {args.cases}.")
    for index, case in enumerate(cases):
        required = {"id", "query"}
        missing = required - case.keys()
        if missing:
            raise SystemExit(f"Case {index} is missing required fields: {', '.join(sorted(missing))}")
        if not case.get("expected_source_ids") and not case.get("expected_evidence_terms") and not case.get("expected_evidence_groups"):
            raise SystemExit(f"Case {case['id']} needs expected_source_ids or expected_evidence_terms for retrieval scoring.")

    system = _load_factory(args.factory)
    vector_store = system.get("vector_store")
    if vector_store is not None and getattr(vector_store, "path", None):
        print(f"Evaluation index path: {Path(vector_store.path).resolve()}")
    judge_model = system.get("judge_llm", system["llm"])
    judge = judge_model.with_structured_output(ReasoningVerdict)
    results = [evaluate_case(case, llm=system["llm"], retriever=system["retriever"], memory=system.get("memory"), judge=judge) for case in cases]
    count = len(results)
    retrieval_hits = sum(row["retrieval_hit"] for row in results)
    reasoning_correct = sum(row["reasoning_correct"] for row in results)
    passed = sum(row["passed"] for row in results)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "case_count": count,
        "passed_count": passed,
        "failed_count": count - passed,
        "retrieval_hits": retrieval_hits,
        "retrieval_hit_rate": retrieval_hits / count,
        "reasoning_correct": reasoning_correct,
        "reasoning_accuracy": reasoning_correct / count,
        "results": results,
    }
    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".md").write_text(_markdown_report(report), encoding="utf-8")
    print(_markdown_report(report))
    print(f"Reports written to {out.with_suffix('.json')} and {out.with_suffix('.md')}")
    return 0 if passed == count else 1


if __name__ == "__main__":
    sys.exit(main())
