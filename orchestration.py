"""Bounded, evidence-seeking Agentic RAG orchestration with LangGraph.

The vector store is injected as `retriever(query) -> list[dict]`. Each hit should
contain `id`, `text`, and `metadata` (matching notion_connector.VectorDocument).
The chat model must support `with_structured_output` for planning and judging.
"""
from __future__ import annotations

import inspect
import re
from operator import add
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from recovery import choose_next_step, recover_answer


class RetrievalTask(BaseModel):
    question: str = Field(description="A focused, answerable sub-question")
    query: str = Field(description="A concise semantic/keyword search query")


class TaskPlan(BaseModel):
    tasks: list[RetrievalTask] = Field(description="One to five retrieval tasks")


class EvidenceAssessment(BaseModel):
    relevant: bool = Field(description="Whether any retrieved passage is meaningfully related to the user's question")
    sufficient: bool = Field(description="Whether evidence directly supports a complete answer")
    missing: str = Field(description="The key evidence gap, or empty if sufficient")


class AgentState(TypedDict, total=False):
    question: str
    principal_id: str
    thread_id: str
    tasks: list[dict[str, str]]
    evidence: list[dict[str, Any]]
    long_term_hits: list[dict[str, Any]]
    recent_turns: list[dict[str, str]]
    preferences: list[str]
    search_history: list[str]
    round: int
    max_rounds: int
    sufficient: bool
    missing: str
    answer: str
    relevant: bool
    retrieval_errors: list[str]
    recovery_reason: str
    decision_trace: Annotated[list[dict[str, Any]], add]


Retriever = Callable[[str], list[dict[str, Any]]]
MemoryManager = Any


def build_rag_graph(llm: Any, retriever: Retriever, *, memory: MemoryManager | None = None, max_rounds: int = 3):
    """Build a graph that plans, retrieves, assesses sufficiency, and answers.

    `llm` is a LangChain chat model. The graph deliberately owns the decision
    loop; retrieval itself remains an injected callable, so Qdrant/pgvector/etc.
    can be swapped without changing orchestration.
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")

    planner = llm.with_structured_output(TaskPlan)
    # JSON mode is lighter than schema-constrained generation for small local
    # models; the prompt below supplies the exact keys and types to return.
    assessor = llm.with_structured_output(EvidenceAssessment, method="json_mode")

    def plan(state: AgentState) -> dict[str, Any]:
        prompt = (
            "Break the user's question into the smallest useful set of independent "
            "knowledge-base searches. Return 1-5 focused tasks. Search for evidence, "
            "not answers. If a gap is provided, target it. Avoid repeating prior searches.\n"
            f"User question: {state['question']}\n"
            f"Current evidence summary: {_evidence_summary(state.get('evidence', []))}\n"
            f"Recent conversation: {state.get('recent_turns', [])}\n"
            f"Recalled past exchanges (context only; verify all factual claims with current source retrieval): "
            f"{_memory_summary(state.get('long_term_hits', []))}\n"
            f"User preferences (style/context only, never evidence): {state.get('preferences', [])}\n"
            f"Searches already attempted: {state.get('search_history', [])}\n"
            f"Known gap: {state.get('missing', '')}"
        )
        try:
            result: TaskPlan = planner.invoke(prompt)
            # Small local models can return duplicate tasks or malformed JSON.
            # Keep distinct searches and fall back to the original question if
            # the planner output cannot be validated.
            tasks = []
            seen_queries: set[str] = set()
            for task in result.tasks:
                key = " ".join(task.query.casefold().split())
                if key and key not in seen_queries:
                    tasks.append(task)
                    seen_queries.add(key)
                if len(tasks) == 5:
                    break
        except Exception:
            tasks = []
        if not tasks:
            tasks = [RetrievalTask(question=state["question"], query=state["question"])]
        return {
            "tasks": [task.model_dump() for task in tasks],
            "decision_trace": [{"stage": "plan", "task_count": len(tasks), "queries": [t.query for t in tasks]}],
        }

    def load_memory(state: AgentState) -> dict[str, Any]:
        if memory is None:
            return {"recent_turns": [], "long_term_hits": [], "preferences": [], "evidence": []}
        if not state.get("principal_id") or not state.get("thread_id"):
            raise ValueError("principal_id and thread_id are required when memory is enabled")
        recalled = memory.load(state["question"], principal_id=state["principal_id"], thread_id=state["thread_id"])
        hits = recalled.get("long_term_hits", [])
        return {
            "recent_turns": recalled.get("recent_turns", []),
            "long_term_hits": hits,
            "preferences": recalled.get("preferences", []),
            "evidence": [],
        }

    def retrieve(state: AgentState) -> dict[str, Any]:
        collected = list(state.get("evidence", []))
        history = list(state.get("search_history", []))
        errors = list(state.get("retrieval_errors", []))
        retrieved_count = 0
        known_ids = {str(hit.get("id")) for hit in collected if hit.get("id") is not None}
        for task in state.get("tasks", []):
            history.append(task["query"])
            try:
                try:
                    signature = inspect.signature(retriever)
                except (TypeError, ValueError):
                    signature = None
                if signature is not None and "principal_id" in signature.parameters:
                    results = retriever(task["query"], principal_id=state.get("principal_id"))
                else:
                    results = retriever(task["query"])
            except Exception as exc:  # transient retrieval failures become explicit recovery context
                errors.append(f"{type(exc).__name__}: {exc}")
                continue
            for hit in results or []:
                if not isinstance(hit, dict) or not hit.get("text"):
                    continue
                hit_id = str(hit.get("id", ""))
                if hit_id and hit_id in known_ids:
                    continue
                if hit_id:
                    known_ids.add(hit_id)
                collected.append(hit)
                retrieved_count += 1
        return {
            "evidence": collected,
            "search_history": history,
            "retrieval_errors": errors,
            "round": state.get("round", 0) + 1,
            "decision_trace": [{"stage": "retrieve", "new_hits": retrieved_count, "error_count": len(errors)}],
        }

    def assess(state: AgentState) -> dict[str, Any]:
        evidence = state.get("evidence", [])
        if not evidence:
            return {
                "relevant": False,
                "sufficient": False,
                "missing": "No relevant source passages were retrieved.",
                "decision_trace": [{"stage": "assess", "relevant": False, "sufficient": False, "reason": "empty_evidence"}],
            }
        prompt = (
            "Decide whether the retrieved evidence directly and adequately answers "
            "the user's question. Mark sufficient only when the important parts of the "
            "question are supported by the passages. Do not infer facts absent from them. "
            'Return only JSON with keys "relevant" (boolean), "sufficient" (boolean), '
            'and "missing" (string). Keep "missing" to one short sentence.\n'
            f"Question: {state['question']}\nEvidence:\n{_format_evidence(evidence)}"
        )
        try:
            result: EvidenceAssessment = assessor.invoke(prompt)
        except Exception as exc:
            return {
                "relevant": False,
                "sufficient": False,
                "missing": "Evidence assessment failed.",
                "recovery_reason": f"Evidence assessment failed ({type(exc).__name__}).",
                "decision_trace": [{"stage": "assess", "error": type(exc).__name__}],
            }
        return {
            "relevant": result.relevant,
            "sufficient": result.sufficient and result.relevant,
            "missing": result.missing,
            "decision_trace": [{"stage": "assess", "relevant": result.relevant, "sufficient": result.sufficient}],
        }

    def route_after_assessment(state: AgentState) -> str:
        return choose_next_step(state, max_rounds=state.get("max_rounds", max_rounds))

    def recover(state: AgentState) -> dict[str, Any]:
        reason = state.get("recovery_reason") or state.get("missing") or "No relevant information was found after the retrieval limit."
        retrieval_errors = state.get("retrieval_errors", [])
        if retrieval_errors and not state.get("recovery_reason"):
            reason += " Retrieval errors: " + "; ".join(retrieval_errors[-3:])
        answer = recover_answer(state["question"], state.get("evidence", []), reason=reason)
        if memory is not None:
            memory.remember(
                state["question"], answer,
                principal_id=state["principal_id"],
                thread_id=state["thread_id"],
                source_refs=[],
                store_long_term=False,
            )
        return {
            "answer": answer,
            "decision_trace": [{"stage": "recovery", "status": "no_supported_answer", "reason": reason}],
        }

    def synthesize(state: AgentState) -> dict[str, Any]:
        evidence = state.get("evidence", [])
        if not evidence:
            answer = "I couldn't find supporting information in the connected knowledge base."
            if memory is not None:
                memory.remember(
                    state["question"], answer,
                    principal_id=state["principal_id"],
                    thread_id=state["thread_id"],
                    source_refs=[],
                    store_long_term=False,
                )
            return {"answer": answer}
        answer = _answer_risk_impact_filter(state["question"], evidence)
        if answer is None:
            limitation = ""
            if not state.get("sufficient"):
                limitation = (
                    "Evidence is incomplete. Say what is supported, clearly identify what's missing, "
                    "and do not fill gaps with assumptions.\n"
                )
            prompt = (
                "Answer the user's question using only the source passages below. Lead with a direct "
                "answer to exactly what was asked. For questions that ask which records match a "
                "condition (such as a particular impact level), compare that field for every record "
                "and include only exact matches; never include a record whose field has a different "
                "value. Include requested likelihood, impact, owner, and status when the evidence "
                "provides them. Cite every "
                "material claim inline using [source title](source URL) when available; otherwise "
                "cite [source: source_id]. If sources conflict, state that.\n"
                f"{limitation}Question: {state['question']}\n"
                f"Recent conversation (context only, not source evidence): {state.get('recent_turns', [])}\n"
                f"User preferences (style/context only, never source evidence): {state.get('preferences', [])}\n"
                f"Known evidence gap: {state.get('missing', '')}\n"
                f"Source passages:\n{_format_evidence(evidence)}"
            )
            response = llm.invoke(prompt)
            answer = response.content if hasattr(response, "content") else str(response)
        sources = _citation_sources(evidence)
        if sources:
            answer = answer.rstrip() + "\n\nSources:\n" + "\n".join(f"- {source}" for source in sources)
        if memory is not None:
            memory.remember(
                state["question"], answer,
                principal_id=state["principal_id"],
                thread_id=state["thread_id"],
                source_refs=_citation_refs(evidence),
            )
        return {"answer": answer}

    graph = StateGraph(AgentState)
    graph.add_node("load_memory", load_memory)
    graph.add_node("plan", plan)
    graph.add_node("retrieve", retrieve)
    graph.add_node("assess", assess)
    graph.add_node("synthesize", synthesize)
    graph.add_node("recover", recover)
    graph.add_edge(START, "load_memory")
    graph.add_edge("load_memory", "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "assess")
    graph.add_conditional_edges("assess", route_after_assessment, {
        "plan": "plan",
        "synthesize": "synthesize",
        "recover": "recover",
    })
    graph.add_edge("synthesize", END)
    graph.add_edge("recover", END)
    return graph.compile()


def answer_question(
    llm: Any,
    retriever: Retriever,
    question: str,
    *,
    memory: MemoryManager | None = None,
    principal_id: str | None = None,
    thread_id: str | None = None,
    max_rounds: int = 3,
) -> dict[str, Any]:
    """Convenience entry point. Returns answer plus traceable orchestration state."""
    if memory is not None and (not principal_id or not thread_id):
        raise ValueError("principal_id and thread_id are required when memory is enabled")
    # Explicit memory instructions are control requests, not knowledge-base
    # questions. Handle them before planning/retrieval so local models cannot
    # reinterpret "remember that..." as a query about the indexed documents.
    if memory is not None and hasattr(memory, "save_explicit_preference"):
        preference = memory.save_explicit_preference(
            question, principal_id=principal_id, thread_id=thread_id
        )
        if preference:
            answer = f"Got it. I'll remember this preference: {preference}."
            return {
                "question": question,
                "answer": answer,
                "preferences": memory.preference_store.get(principal_id)
                if getattr(memory, "preference_store", None)
                else [preference],
                "decision_trace": [{"stage": "memory", "status": "preference_saved"}],
            }
    app = build_rag_graph(llm, retriever, memory=memory, max_rounds=max_rounds)
    return app.invoke({
        "question": question,
        "principal_id": principal_id,
        "thread_id": thread_id,
        "evidence": [],
        "long_term_hits": [],
        "recent_turns": [],
        "preferences": [],
        "search_history": [],
        "round": 0,
        "max_rounds": max_rounds,
        "sufficient": False,
        "relevant": False,
        "missing": "",
        "retrieval_errors": [],
        "recovery_reason": "",
        "decision_trace": [],
    }, config={"run_name": "agentic-rag", "tags": ["agentic-rag", "rag-orchestration"]})


def _evidence_summary(evidence: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- {hit.get('metadata', {}).get('title', 'Untitled')}: {str(hit.get('text', ''))[:350]}"
        for hit in evidence[:12]
    ) or "No evidence retrieved yet."


def _memory_summary(memories: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- {str(memory.get('text', ''))[:350]}"
        for memory in memories[:4]
        if memory.get("text")
    ) or "No relevant grounded exchanges recalled."


def _answer_risk_impact_filter(question: str, evidence: list[dict[str, Any]]) -> str | None:
    """Answer explicit impact-level filters from numbered risk records.

    Impact filtering is an exact field comparison, so use deterministic logic
    when a risk register is visibly formatted as numbered records. Fall back to
    normal synthesis when the question or evidence does not match this shape.
    """
    match = re.search(
        r"\b(?:which|what)\s+(?:risks?|risk entries)\s+(?:have|are|show|list)\s+"
        r"(low|medium|high)\s+impact\b",
        question,
        re.IGNORECASE,
    )
    if not match:
        return None

    requested_impact = match.group(1).casefold()
    records: list[tuple[str, str]] = []
    for hit in evidence:
        source_text = str(hit.get("text", ""))
        # The Notion connector flattens numbered list items to "1. ..." lines.
        sections = re.split(r"(?m)^\s*\d+\.\s+", source_text)
        for section in sections[1:]:
            impact_match = re.search(r"(?im)^\s*Impact\s*:\s*(Low|Medium|High)\b", section)
            if not impact_match:
                continue
            title = next((line.strip() for line in section.splitlines() if line.strip()), "")
            actual_impact = impact_match.group(1).casefold()
            if title and actual_impact == requested_impact:
                records.append((title, impact_match.group(1)))

    if not records:
        return None

    unique_records = list(dict.fromkeys(records))
    if len(unique_records) == 1:
        heading = f"The risk with {requested_impact} impact is:"
    else:
        heading = f"The risks with {requested_impact} impact are:"
    return heading + "\n\n" + "\n".join(
        f"- {title} (Impact: {impact})" for title, impact in unique_records
    )


def _format_evidence(evidence: list[dict[str, Any]]) -> str:
    parts = []
    for index, hit in enumerate(evidence, start=1):
        metadata = hit.get("metadata", {})
        source_id = metadata.get("source_id") or hit.get("id") or f"hit-{index}"
        parts.append(
            f"[{index}] title={metadata.get('title', 'Untitled')} | "
            f"url={metadata.get('url', '')} | source_id={source_id}\n{hit['text']}"
        )
    return "\n\n".join(parts)


def _citation_refs(evidence: list[dict[str, Any]]) -> list[dict[str, str]]:
    refs: list[dict[str, str]] = []
    seen: set[str] = set()
    for hit in evidence:
        metadata = hit.get("metadata", {})
        ref = {
            "title": str(metadata.get("title") or "Source document"),
            "url": str(metadata.get("url") or ""),
            "document_id": str(metadata.get("source_id") or hit.get("id") or ""),
        }
        key = ref["url"] or ref["document_id"]
        if key and key not in seen:
            refs.append(ref)
            seen.add(key)
        for older in metadata.get("source_refs", []):
            old_ref = {
                "title": str(older.get("title") or "Source document"),
                "url": str(older.get("url") or ""),
                "document_id": str(older.get("document_id") or ""),
            }
            old_key = old_ref["url"] or old_ref["document_id"]
            if old_key and old_key not in seen:
                refs.append(old_ref)
                seen.add(old_key)
    return refs


def _citation_sources(evidence: list[dict[str, Any]]) -> list[str]:
    sources = []
    for ref in _citation_refs(evidence):
        if ref["url"]:
            sources.append(f"[{ref['title']}]({ref['url']})")
        elif ref["document_id"]:
            sources.append(f"{ref['title']} (Document ID: {ref['document_id']})")
    return sources
