"""Ask the local Agentic RAG system a question."""
from __future__ import annotations

import argparse
import os
import uuid

from app_factory import build_system
from orchestration import answer_question


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", help="Question to ask the connected knowledge base")
    parser.add_argument("--principal-id", default=os.environ.get("RAG_PRINCIPAL_ID"), help="Authenticated user/workspace ID (defaults to RAG_PRINCIPAL_ID)")
    parser.add_argument("--thread-id", default=None, help="Conversation ID (generated if omitted)")
    parser.add_argument("--max-rounds", type=int, default=3)
    args = parser.parse_args()
    if not args.principal_id:
        parser.error("set RAG_PRINCIPAL_ID in .env or pass --principal-id")

    system = build_system()
    result = answer_question(
        llm=system["llm"],
        retriever=system["retriever"],
        memory=system["memory"],
        question=args.question,
        principal_id=args.principal_id,
        thread_id=args.thread_id or str(uuid.uuid4()),
        max_rounds=args.max_rounds,
    )
    print(result["answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
