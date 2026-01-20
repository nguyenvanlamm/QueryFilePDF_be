import os
import json
import uuid
from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from .models import (
    PDFDocument, PDFDocumentCreate, PDFDocumentResponse,
    TextChunk, QueryRequest, QueryResponse, QueryResult
)
from .services import PDFProcessor, VectorStore, KeywordSearch

app = FastAPI(
    title="PDF Query API",
    description="API for uploading PDFs and querying their content",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "./uploads"
STORAGE_DIR = "./storage"

pdf_processor = PDFProcessor(UPLOAD_DIR)
vector_store = VectorStore(STORAGE_DIR)
keyword_searcher = KeywordSearch()

documents_db = {}

def detect_language(text: str) -> str:
    vietnamese_chars = 'àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữự'
    vietnamese_chars += vietnamese_chars.upper()
    for char in text:
        if char in vietnamese_chars:
            return 'vi'
    return 'en'

LANGUAGE_RESPONSES = {
    'vi': {
        'no_results': 'Không tìm thấy thông tin liên quan đến câu hỏi của bạn trong tài liệu.',
        'answer_prefix': 'Dựa trên nội dung tài liệu, đây là câu trả lời:',
        'source_prefix': ' (Nguồn: trang {page}, {filename})',
    },
    'en': {
        'no_results': 'No relevant information found for your question in the document.',
        'answer_prefix': 'Based on the document content, here is the answer:',
        'source_prefix': ' (Source: page {page}, {filename})',
    }
}

def generate_answer(query: str, results: List[QueryResult], detected_lang: str) -> str:
    if not results:
        return LANGUAGE_RESPONSES[detected_lang]['no_results']
    
    lang_data = LANGUAGE_RESPONSES[detected_lang]
    combined_content = ' '.join([r.content for r in results])
    
    if detected_lang == 'vi':
        answer = f"{lang_data['answer_prefix']}\n\n"
        answer += combined_content.strip()
        answer += "\n\n" + "Nguồn tham khảo:"
        for i, result in enumerate(results[:3], 1):
            source = lang_data['source_prefix'].format(page=result.page_number, filename=result.filename)
            answer += f"\n{i}. Trang {result.page_number} - {result.filename}"
    else:
        answer = f"{lang_data['answer_prefix']}\n\n"
        answer += combined_content.strip()
        answer += "\n\n" + "Reference sources:"
        for i, result in enumerate(results[:3], 1):
            source = lang_data['source_prefix'].format(page=result.page_number, filename=result.filename)
            answer += f"\n{i}. Page {result.page_number} - {result.filename}"
    
    return answer

@app.get("/")
async def root():
    return {"message": "PDF Query API is running", "docs": "/docs"}

@app.post("/api/documents/upload", response_model=PDFDocumentResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    document_id = str(uuid.uuid4())
    
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(STORAGE_DIR, exist_ok=True)
    
    try:
        file_path = await pdf_processor.save_pdf(file, f"{document_id}_{file.filename}")
        
        text_chunks, page_count = pdf_processor.extract_text_from_pdf(file_path)
        
        for chunk in text_chunks:
            chunk['document_id'] = document_id
        
        vector_store.add_chunks(document_id, text_chunks)
        
        document = PDFDocument(
            id=document_id,
            filename=file.filename,
            upload_date=datetime.utcnow(),
            file_path=file_path,
            page_count=page_count,
            status="processed"
        )
        documents_db[document_id] = document
        
        return PDFDocumentResponse(
            id=document.id,
            filename=document.filename,
            upload_date=document.upload_date,
            page_count=document.page_count,
            status=document.status
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")

@app.get("/api/documents", response_model=List[PDFDocumentResponse])
async def list_documents():
    documents = []
    for doc in documents_db.values():
        documents.append(PDFDocumentResponse(
            id=doc.id,
            filename=doc.filename,
            upload_date=doc.upload_date,
            page_count=doc.page_count,
            status=doc.status
        ))
    return documents

@app.get("/api/documents/{document_id}")
async def get_document(document_id: str):
    if document_id not in documents_db:
        raise HTTPException(status_code=404, detail="Document not found")
    
    doc = documents_db[document_id]
    return PDFDocumentResponse(
        id=doc.id,
        filename=doc.filename,
        upload_date=doc.upload_date,
        page_count=doc.page_count,
        status=doc.status
    )

@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str):
    if document_id not in documents_db:
        raise HTTPException(status_code=404, detail="Document not found")
    
    doc = documents_db[document_id]
    if os.path.exists(doc.file_path):
        os.remove(doc.file_path)
    
    del documents_db[document_id]
    return {"message": "Document deleted successfully"}

@app.post("/api/query", response_model=QueryResponse)
async def query_pdf(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    detected_lang = detect_language(request.query)
    
    if request.search_type == "semantic":
        results = vector_store.search(
            query=request.query,
            document_id=request.document_id,
            top_k=request.top_k
        )
    else:
        all_chunks = []
        if request.document_id:
            doc = documents_db.get(request.document_id)
            if not doc:
                raise HTTPException(status_code=404, detail="Document not found")
        else:
            results = []
        
        query_results = keyword_searcher.search(
            query=request.query,
            chunks=all_chunks,
            top_k=request.top_k
        )
        results = query_results
    
    response_results = []
    for result in results:
        doc = documents_db.get(result['document_id'])
        filename = doc.filename if doc else "Unknown"
        
        response_results.append(QueryResult(
            content=result['content'],
            page_number=result['page_number'],
            relevance_score=result['relevance_score'],
            document_id=result['document_id'],
            filename=filename
        ))
    
    answer = generate_answer(request.query, response_results, detected_lang)
    
    return QueryResponse(
        query=request.query,
        results=response_results,
        answer=answer
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
