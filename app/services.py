import os
import uuid
from datetime import datetime
from PyPDF2 import PdfReader
from typing import List, Tuple, Optional
import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np
import asyncio

class PDFProcessor:
    def __init__(self, upload_dir: str):
        self.upload_dir = upload_dir
        os.makedirs(upload_dir, exist_ok=True)

    def extract_text_from_pdf(self, file_path: str) -> Tuple[List[str], int]:
        reader = PdfReader(file_path)
        text_chunks = []
        page_count = len(reader.pages)
        
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                chunks = self.split_text_into_chunks(text, page_num)
                text_chunks.extend(chunks)
        
        return text_chunks, page_count

    def split_text_into_chunks(self, text: str, page_number: int, chunk_size: int = 500, overlap: int = 50) -> List[dict]:
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            chunk_id = str(uuid.uuid4())
            chunks.append({
                'id': chunk_id,
                'content': chunk_text,
                'page_number': page_number + 1
            })
            
            if i + chunk_size >= len(words):
                break
        
        return chunks

    async def save_pdf(self, file, filename: str) -> str:
        file_path = os.path.join(self.upload_dir, filename)
        content = await file.read()
        with open(file_path, 'wb') as f:
            f.write(content)
        return file_path

class VectorStore:
    def __init__(self, persist_directory: str = "./storage"):
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        self.collection = self.client.get_or_create_collection(
            name="pdf_chunks",
            metadata={"description": "PDF text chunks for semantic search"}
        )

    def add_chunks(self, document_id: str, chunks: List[dict]):
        embeddings = []
        documents = []
        metadatas = []
        ids = []

        for chunk in chunks:
            embeddings.append(self.embedding_model.encode(chunk['content']).tolist())
            documents.append(chunk['content'])
            metadatas.append({
                'document_id': document_id,
                'page_number': chunk['page_number']
            })
            ids.append(chunk['id'])

        self.collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )

    def search(self, query: str, document_id: Optional[str] = None, top_k: int = 5) -> List[dict]:
        query_embedding = self.embedding_model.encode(query).tolist()
        
        where_filter = None
        if document_id:
            where_filter = {'document_id': document_id}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter
        )

        search_results = []
        for i in range(len(results['ids'][0])):
            search_results.append({
                'id': results['ids'][0][i],
                'content': results['documents'][0][i],
                'page_number': results['metadatas'][0][i]['page_number'],
                'document_id': results['metadatas'][0][i]['document_id'],
                'relevance_score': 1 - results['distances'][0][i]
            })

        return search_results

class KeywordSearch:
    def search(self, query: str, chunks: List[dict], top_k: int = 5) -> List[dict]:
        query_words = query.lower().split()
        scored_chunks = []

        for chunk in chunks:
            content_lower = chunk['content'].lower()
            matches = sum(1 for word in query_words if word in content_lower)
            if matches > 0:
                score = matches / len(query_words)
                scored_chunks.append({
                    **chunk,
                    'relevance_score': score
                })

        scored_chunks.sort(key=lambda x: x['relevance_score'], reverse=True)
        return scored_chunks[:top_k]