from dotenv import load_dotenv
import os

# Load .env FIRST before anything else
load_dotenv()

# Force set LangSmith env vars explicitly
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"]     = "ai-policy-assistant"
os.environ["LANGCHAIN_API_KEY"]     = os.getenv("LANGCHAIN_API_KEY", "")

# Then import everything else
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from typing import TypedDict, List
import uuid
import shutil
from datetime import datetime

from models import (
    QuestionRequest, QuestionResponse,
    UploadResponse, MyDocumentsResponse, DocumentInfo
)
from rag import load_and_embed_pdf, search_multiple_stores
from memory import build_memory_chain, get_session, clear_session, session_store, get_all_sessions
from logger import write_audit_log, get_audit_logs

# ═══════════════════════════════
# APP
# ═══════════════════════════════

app = FastAPI(
    title="AI Policy Assistant",
    description="Upload financial policy documents and ask compliance questions",
    version="1.0.0"
)

# ═══════════════════════════════
# SETUP
# ═══════════════════════════════

llm    = ChatAnthropic(model="claude-opus-4-5")
parser = StrOutputParser()

# Build memory chain once — reused across all requests
memory_chain = build_memory_chain(llm)

# Document store — vectors + ownership
document_store = {}

# Upload folder
UPLOAD_DIR = "uploaded_pdfs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ═══════════════════════════════
# LANGGRAPH STATE
# ═══════════════════════════════

class PipelineState(TypedDict):
    question:       str
    question_type:  str
    search_result:  str
    calculation:    str
    answer:         str
    vectorstores:   list
    session_id:     str

# ═══════════════════════════════
# NODES
# ═══════════════════════════════

def classify_node(state: PipelineState) -> PipelineState:
    print("→ Classifying question...")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Classify as 'math' or 'document'. Return only one word."),
        ("human", "{question}")
    ])
    chain = prompt | llm | parser
    question_type = chain.invoke({"question": state["question"]}).strip().lower()
    if "math" not in question_type and "document" not in question_type:
        question_type = "document"
    print(f"→ Type: {question_type}")
    return {"question_type": question_type}

def search_node(state: PipelineState) -> PipelineState:
    print("→ Searching documents...")
    result = search_multiple_stores(state["vectorstores"], state["question"])
    return {"search_result": result}

def calculate_node(state: PipelineState) -> PipelineState:
    print("→ Calculating...")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Calculate the math expression. Return only the numerical answer."),
        ("human", "{question}")
    ])
    chain = prompt | llm | parser
    result = chain.invoke({"question": state["question"]})
    return {"calculation": result}

def answer_node(state: PipelineState) -> PipelineState:
    print("→ Generating answer with memory...")
    if state["question_type"] == "document":
        config = {"configurable": {"session_id": state["session_id"]}}
        answer = memory_chain.invoke(
            {
                "question": state["question"],
                "context":  state["search_result"]
            },
            config=config
        )
    else:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Format this calculation into a clear answer."),
            ("human", "Question: {question}\n\nResult: {result}")
        ])
        chain = prompt | llm | parser
        answer = chain.invoke({
            "question": state["question"],
            "result":   state["calculation"]
        })
    return {"answer": answer}

def decide_path(state: PipelineState) -> str:
    return "calculate" if state["question_type"] == "math" else "search"

# ═══════════════════════════════
# BUILD GRAPH
# ═══════════════════════════════

graph = StateGraph(PipelineState)
graph.add_node("classify",  classify_node)
graph.add_node("search",    search_node)
graph.add_node("calculate", calculate_node)
graph.add_node("answer",    answer_node)
graph.set_entry_point("classify")
graph.add_conditional_edges("classify", decide_path,
    {"search": "search", "calculate": "calculate"})
graph.add_edge("search",    "answer")
graph.add_edge("calculate", "answer")
graph.add_edge("answer",    END)
pipeline = graph.compile()

# ═══════════════════════════════
# ENDPOINTS
# ═══════════════════════════════

@app.get("/")
def root():
    return {
        "message": "AI Policy Assistant is running!",
        "version": "1.0.0",
        "docs":    "http://127.0.0.1:8000/docs"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}


# 👇 Upload PDF
@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    file:  UploadFile = File(...),
    owner: str        = Form(...)
):
    try:
        # Validate PDF
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files allowed")

        # Generate unique doc_id
        doc_id    = str(uuid.uuid4())[:8]
        file_path = f"{UPLOAD_DIR}/{doc_id}_{file.filename}"

        # Save to disk
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Process into vectors
        texts, vectorstore, chunk_count = load_and_embed_pdf(file_path)

        # Store with ownership
        document_store[doc_id] = {
            "vectorstore": vectorstore,
            "owner":       owner,
            "filename":    file.filename,
            "file_path":   file_path,
            "chunks":      chunk_count
        }

        # Audit log
        write_audit_log(
            owner    = owner,
            action   = "UPLOAD",
            doc_id   = doc_id,
            filename = file.filename
        )

        return UploadResponse(
            doc_id   = doc_id,
            filename = file.filename,
            owner    = owner,
            chunks   = chunk_count,
            message  = f"Uploaded! Use doc_id '{doc_id}' to ask questions."
        )

    except HTTPException:
        raise
    except Exception as e:
        write_audit_log(
            owner  = owner if 'owner' in dir() else "unknown",
            action = "UPLOAD",
            status = "error"
        )
        raise HTTPException(status_code=500, detail=str(e))


# 👇 Ask question
@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):
    try:
        # Generate or use session_id
        session_id = request.session_id if request.session_id else str(uuid.uuid4())[:8]

        # Validate all doc_ids exist and belong to owner
        vectorstores = []
        for doc_id in request.doc_ids:

            # Check exists
            if doc_id not in document_store:
                raise HTTPException(
                    status_code=404,
                    detail=f"Document '{doc_id}' not found."
                )

            # Check ownership
            doc = document_store[doc_id]
            if doc["owner"] != request.owner:
                write_audit_log(
                    owner    = request.owner,
                    action   = "ASK",
                    status   = "ACCESS_DENIED",
                    doc_id   = doc_id,
                    question = request.question
                )
                raise HTTPException(
                    status_code=403,
                    detail=f"Access denied for document '{doc_id}'."
                )

            vectorstores.append(doc["vectorstore"])

        # Run pipeline
        result = pipeline.invoke({
            "question":      request.question,
            "question_type": "",
            "search_result": "",
            "calculation":   "",
            "answer":        "",
            "vectorstores":  vectorstores,
            "session_id":    session_id
        })

        # Audit log
        write_audit_log(
            owner         = request.owner,
            action        = "ASK",
            question      = request.question,
            answer        = result["answer"],
            doc_ids       = request.doc_ids,
            question_type = result["question_type"],
            session_id    = session_id
        )

        return QuestionResponse(
            question      = request.question,
            answer        = result["answer"],
            question_type = result["question_type"],
            doc_ids       = request.doc_ids,
            session_id    = session_id,
            timestamp     = datetime.now().isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 👇 List my documents
@app.get("/my-documents/{owner}", response_model=MyDocumentsResponse)
def my_documents(owner: str):
    docs = [
        DocumentInfo(
            doc_id   = doc_id,
            filename = info["filename"],
            owner    = info["owner"],
            chunks   = info["chunks"]
        )
        for doc_id, info in document_store.items()
        if info["owner"] == owner
    ]
    return MyDocumentsResponse(owner=owner, documents=docs)


# 👇 Get audit logs
@app.get("/audit-logs/{owner}")
def audit_logs(owner: str):
    logs = get_audit_logs(owner=owner)
    return {"owner": owner, "total": len(logs), "logs": logs}


# 👇 Clear session memory
@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    clear_session(session_id)
    return {"message": f"Session {session_id} cleared"}


# 👇 List all active sessions
@app.get("/sessions")
def list_sessions():
    sessions = get_all_sessions()
    session_details = {
        session_id: len(session_store[session_id].messages)
        for session_id in sessions
    }
    return {
        "total_active_sessions": len(sessions),
        "sessions": session_details
    }