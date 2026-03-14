# AI Policy Assistant

A production-grade AI system for querying financial policy documents with full compliance logging, conversation memory, and access control.

Built specifically for FINRA/SEC regulated environments.

## Features

- Multi-document RAG — search across multiple PDFs simultaneously
- Conversation memory — remembers context within a session
- Document ownership — access control per user
- Audit logging — every action logged for compliance
- LangSmith observability — full trace of every AI decision
- LangGraph pipeline — auditable multi-step workflow

## Tech Stack

- LLM: Claude (Anthropic)
- Framework: LangChain + LangGraph
- Embeddings: HuggingFace all-MiniLM-L6-v2
- API: FastAPI + Uvicorn
- Observability: LangSmith
- Language: Python 3.11+

## Project Structure
```
ai-policy-assistant/
├── main.py       ← FastAPI app + LangGraph pipeline
├── rag.py        ← Multi-document RAG
├── memory.py     ← Per-session conversation memory
├── models.py     ← Pydantic request/response schemas
├── logger.py     ← Compliance audit logging
└── requirements.txt
```

## Setup
```bash
git clone https://github.com/sarahrobert/ai-policy-assistant.git
cd ai-policy-assistant
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create .env file:
```
ANTHROPIC_API_KEY=your_key
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=ai-policy-assistant
```

## Running
```bash
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /upload | Upload PDF, get doc_id |
| POST | /ask | Ask question with memory |
| GET | /my-documents/{owner} | List your documents |
| GET | /audit-logs/{owner} | Compliance audit trail |
| GET | /sessions | Active conversation sessions |
| DELETE | /session/{id} | Clear session memory |

## Architecture
```
PDF Upload → PyPDFLoader → Chunking → HuggingFace Embeddings → Vectorstore

Question → LangGraph:
  classify_node → math or document?
  ↓                    ↓
  calculate_node    search_node (multi-doc RAG)
  ↓                    ↓
  answer_node (with conversation memory)
  ↓
FastAPI Response + Audit Log + LangSmith Trace
```

## About

Built by Sarah Robert — AI Solutions Architect specializing in LangChain,
LangGraph, and AI governance in regulated financial environments.
```

---

### Step 3 — Create GitHub repo

Go to [github.com/new](https://github.com/new):
```
Name:        ai-policy-assistant
Description: Production-grade AI for financial policy Q&A — FINRA/SEC compliant
Public:      ✅