<div align="center">

# SignalLedger

### Evidence-first project intelligence for Jira and Notion

Ask questions across your project workspace. Get answers grounded in retrieved records, with source links you can check.

<br />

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
```

## What is implemented

| Capability | Implementation |
|---|---|
| Live workspace sources | Notion page connector and optional Jira Cloud issue connector scoped by JQL |
| Incremental indexing | Polling sync hashes document content, re-indexes changed records, removes stale records, and verifies local persistence |
| Agentic retrieval | LangGraph plans focused searches, checks evidence sufficiency, and performs bounded follow-up retrieval |
| Grounded answers | Responses include source links or document IDs; recovery logic reports when evidence is missing or retrieval fails |
| Two-layer memory | Recent conversation turns and explicit preferences persist in SQLite; source-linked long-term Q&A memories use Qdrant |
| MCP tools | Local MCP server exposes Notion/Jira search, sync, and project-question tools |
| Observability | Optional LangSmith tracing for workflow runs; tracing is disabled by default |
| Evaluation | 22 curated questions with retrieval and answer checks, plus offline recovery and integration tests |
| Local-first model stack | Ollama chat and embedding models, local Qdrant, and SQLite; no per-token model API bill |

### Honest scope

This is a working prototype with sample project data. The watcher polls on an interval; it does not receive instant webhooks. The evaluation set is a small smoke benchmark, not proof of production accuracy. The proposed **Project Commitment & Risk Auditor**—detecting untracked decisions and stale risks—is a potential next feature, not part of the current implementation.

## Tech stack

- **Python** for connectors, indexing, and the CLI
- **LangGraph** for bounded planning, retrieval, evidence checks, and synthesis
- **Ollama** for local chat and embedding inference
- **Qdrant local mode** for document vectors and source-linked long-term memory
- **SQLite** for sync manifests, conversation history, and user preferences
- **MCP** for exposing search, sync, and ask tools to compatible hosts
- **LangSmith** for optional tracing

## Quick start

### 1. Install the project

```bash
git clone https://github.com/<your-username>/signal-ledger.git
cd signal-ledger
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the free local model runtime

Install [Ollama](https://ollama.com), then download the chat and embedding models once:

```bash
ollama pull qwen2.5:1.5b-instruct
ollama pull nomic-embed-text
```

The app uses these model names by default. You can change `OLLAMA_CHAT_MODEL` and `OLLAMA_EMBEDDING_MODEL` in `.env` to other Ollama models.

### 3. Configure Notion

```bash
cp .env.example .env
```

Set `NOTION_API_KEY` and `RAG_PRINCIPAL_ID` in `.env`. Share the Notion pages you want indexed with your integration. Keep `.env` private; it contains credentials.

### 4. Sync and ask

```bash
python sync_notion.py
python run_rag.py "What are the main risks in my project plan?" --thread-id demo
```

The sync command also includes Jira when all four Jira settings are configured. For Jira, set `JIRA_BASE_URL`, `JIRA_EMAIL`, `JIRA_API_TOKEN`, and a suitably narrow `JIRA_JQL` in `.env`.

### 5. Keep Notion data fresh (optional)

```bash
python watch_notion.py --interval-seconds 300
```

This polls and reconciles connected records every five minutes. Stop it with `Ctrl+C`.

## Try the MCP server

`notion_mcp_server.py` provides these tools over stdio:

- `search_notion_pages`
- `search_jira_issues`
- `sync_connected_sources`
- `ask_project_knowledge`

Use [mcp_server_config.example.json](mcp_server_config.example.json) as a template for your MCP host. Replace the example paths with the absolute paths on your computer. Keep API keys in the project's `.env`; do not put secrets in the MCP config.

## Memory and privacy

- Short-term turns are bounded per principal and conversation thread in SQLite.
- Explicit preferences are stored separately and used as response-style context, not as factual evidence.
- Long-term Q&A memory is retained only when grounded answers include source references.
- Qdrant retrieval filters records by `RAG_PRINCIPAL_ID`.
- Local data is written under `data/`, which is excluded from Git.
- LangSmith is optional. Traces may include prompts and retrieved source text; enable it only if that data handling is acceptable to you.

## Evaluation

Run the 22-case benchmark:

```bash
python evaluate_rag.py \
  --factory app_factory:build_system \
  --cases evaluation_cases.json \
  --out evaluation_report
```

This writes `evaluation_report.md` and `evaluation_report.json`. Retrieval Hit Rate checks whether expected evidence appears in retrieved results. Reasoning Accuracy checks the answer against human-authored reference terms. These checks are useful for regression testing, but a small synthetic benchmark does not establish general accuracy.

Run the offline recovery cases:

```bash
python -m unittest -v test_recovery.py
```

Other connector, sync, memory, and runtime checks are in the `test_*.py` files.

## Repository map

```text
app_factory.py          Local Ollama, Qdrant, retriever, and memory wiring
orchestration.py        LangGraph plan → retrieve → assess → answer loop
notion_connector.py     Notion REST API connector
jira_connector.py       Jira Cloud REST API connector
sync_notion.py          Incremental sync and persistence verification
watch_notion.py         Polling sync runner
vector_store.py         Chunking, embeddings, Qdrant storage and retrieval
memory.py               SQLite conversation/preferences and Qdrant memory
recovery.py             No-evidence and failure handling
notion_mcp_server.py    MCP search, sync, and ask tools
evaluate_rag.py         Evaluation CLI and report generation
evaluation_cases.json   Curated benchmark questions
```

## Roadmap

- Detect decisions in Notion that do not have a matching Jira issue.
- Flag risk records that may be stale after relevant Jira changes.
- Show supporting and conflicting evidence side by side.
- Add a reviewer approval step before proposing any workspace edits.
- Expand evaluation with realistic multi-source cases and measured citation accuracy.

## Security note

Use a Jira API token with only the access needed for the selected project, and scope `JIRA_JQL` narrowly. Notion and Jira results are limited to records visible to the configured credentials. Review permissions and local data handling before connecting a real workspace.

