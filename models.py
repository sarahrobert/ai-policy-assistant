from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime
import uuid

# ═══════════════════════════════
# REQUEST MODELS — what comes IN
# ═══════════════════════════════

class UploadRequest(BaseModel):
    owner: str = Field(description="Who is uploading the document")

class QuestionRequest(BaseModel):
    question: str   = Field(description="The question to ask")
    doc_ids:  List[str] = Field(description="List of doc_ids to search")
    owner:    str   = Field(description="Who is asking")
    session_id: str = Field(
        default="",
        description="Session ID — leave empty for new conversation, send back for continuing"
    )

# ═══════════════════════════════
# RESPONSE MODELS — what goes OUT
# ═══════════════════════════════

class UploadResponse(BaseModel):
    doc_id:   str
    filename: str
    owner:    str
    chunks:   int
    message:  str

class QuestionResponse(BaseModel):
    question:      str
    answer:        str
    question_type: str
    doc_ids:       List[str]
    session_id:    str
    timestamp:     str

class DocumentInfo(BaseModel):
    doc_id:    str
    filename:  str
    owner:     str
    chunks:    int

class MyDocumentsResponse(BaseModel):
    owner:     str
    documents: List[DocumentInfo]