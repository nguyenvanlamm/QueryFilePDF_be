from pydantic import BaseModel
from datetime import datetime
from typing import List, Optional

class PDFDocument(BaseModel):
    id: str
    filename: str
    upload_date: datetime
    file_path: str
    page_count: int
    status: str

class PDFDocumentCreate(BaseModel):
    filename: str

class PDFDocumentResponse(BaseModel):
    id: str
    filename: str
    upload_date: datetime
    page_count: int
    status: str

class TextChunk(BaseModel):
    id: str
    document_id: str
    content: str
    page_number: int
    chunk_index: int

class QueryRequest(BaseModel):
    query: str
    document_id: Optional[str] = None
    search_type: str = "semantic"
    top_k: int = 5

class QueryResult(BaseModel):
    content: str
    page_number: int
    relevance_score: float
    document_id: str
    filename: str

class QueryResponse(BaseModel):
    query: str
    results: List[QueryResult]
    answer: Optional[str] = None