# SignalLedger
<div align="center">

# SignalLedger

### Evidence-first project intelligence for Jira and Notion

Ask questions across your project workspace. Get answers grounded in retrieved records, with source links you can check.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agent%20workflow-LangGraph-1C3C3C)
![Local models](https://img.shields.io/badge/Models-Ollama-black?logo=ollama)
![Vector store](https://img.shields.io/badge/Vector%20store-Qdrant-DC244C)

</div>

> **SignalLedger** is a local-first Agentic RAG portfolio project. It connects project records from Notion and Jira, retrieves relevant evidence, and uses a bounded LangGraph workflow to answer with citations—or say when the available evidence is insufficient.

## Why this project

Project knowledge often lives in several tools. A useful assistant needs to do more than generate a fluent response: it should find the right records, track what it used, cite its sources, and avoid making up missing facts.

SignalLedger demonstrates that workflow with a free-to-run local model stack. It is designed as a portfolio build, not a hosted, multi-tenant production service.

## How it works

```mermaid
flowchart LR
    N[Notion API] --> C[Connectors]
    J[Jira Cloud API] --> C
    C --> S[Incremental sync]
    S --> E[Chunk and embed<br/>Ollama]
    E --> Q[(Local Qdrant)]

    U[Question] --> G[LangGraph agent loop]
    G --> P[Plan focused searches]
    P --> Q
    Q --> A[Assess evidence]
    A -->|More evidence needed| P
    A -->|Sufficient or max rounds| L[Local LLM<br/>Ollama]
    L --> O[Answer with source citations<br/>or clear abstention]

    G <--> M[(SQLite conversation<br/>and preference memory)]
    G -. optional traces .-> T[LangSmith]
    X[MCP host] <--> MCP[Local MCP server]
    MCP --> G
