from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from typing import List, Optional
import hashlib
import os

from app.schemas import (
    ParsedDocumentResponse,
    QueryRequest,
    ChunkResponse,
    IndexDocumentResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    PaperSummaryRequest,
    PaperSummaryResponse,
    DocumentInfo,
    DeleteDocumentResponse,
    PaperComparisonRequest,
    PaperComparisonResponse
)
from app.parser import PDFParser
from app.services.chunker import DocumentChunker
from app.services.embedder import EmbeddingService
from app.services.vector_store import FAISSVectorStore
from app.services.rag_service import RAGService

app = FastAPI(
    title="AI Research Assistant - Backend",
    description="Backend service for scientific PDF parsing, chunking, FAISS vector search, and grounded RAG synthesis with citations.",
    version="4.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Services
chunker = DocumentChunker(chunk_size=500, chunk_overlap=50)
embedder = EmbeddingService()
vector_store = FAISSVectorStore(embedder=embedder)
rag_service = RAGService(vector_store=vector_store)

VECTOR_STORE_DIR = os.path.join("data", "vector_store")

# Load existing index on startup
if os.path.exists(VECTOR_STORE_DIR):
    loaded = vector_store.load(VECTOR_STORE_DIR)
    if loaded:
        print(f"Loaded existing FAISS index with {vector_store.index.ntotal} vectors.")
    else:
        print("Failed to load existing FAISS index or directory is empty.")

@app.get("/")
def serve_frontend():
    index_path = os.path.join("static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "AI Research Assistant API is running. Place static/index.html to enable the web UI."}

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "index_vectors_count": vector_store.index.ntotal
    }

@app.get("/api/documents", response_model=List[DocumentInfo])
def list_documents():
    """List all indexed research papers."""
    return vector_store.list_papers()

@app.delete("/api/documents/{paper_id}", response_model=DeleteDocumentResponse)
def delete_document(paper_id: str):
    """Delete an indexed paper and all its chunks from the vector store."""
    deleted = vector_store.delete_paper(paper_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
    vector_store.save(VECTOR_STORE_DIR)
    return DeleteDocumentResponse(
        status="deleted",
        paper_id=paper_id,
        deleted_chunks=deleted
    )

@app.post("/api/documents/parse", response_model=ParsedDocumentResponse)
async def parse_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Only PDF files are supported."
        )
    
    try:
        file_bytes = await file.read()
        parser = PDFParser(file_bytes)
        parsed_data = parser.parse()
        return parsed_data
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while parsing the PDF: {str(e)}"
        )

@app.post("/api/documents/index", response_model=IndexDocumentResponse)
async def index_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Only PDF files are supported."
        )
        
    try:
        file_bytes = await file.read()
        
        # 1. Generate unique paper_id based on file MD5 hash
        hasher = hashlib.md5()
        hasher.update(file_bytes)
        paper_id = hasher.hexdigest()
        
        # 2. Parse PDF text
        parser = PDFParser(file_bytes)
        parsed_data = parser.parse()
        title = parsed_data.get("title", file.filename)
        
        # 3. Check if paper already indexed
        is_indexed = any(c.get("paper_id") == paper_id for c in vector_store.metadata.values())
        if is_indexed:
            existing_count = sum(1 for c in vector_store.metadata.values() if c.get("paper_id") == paper_id)
            return IndexDocumentResponse(
                status="already_indexed",
                paper_id=paper_id,
                title=title,
                chunk_count=existing_count
            )
            
        # 4. Chunk each section separately
        all_chunks = []
        for sec_name, sec_text in parsed_data.get("sections", {}).items():
            chunks = chunker.split_section(sec_name, sec_text, paper_id)
            for c in chunks:
                c["title"] = title
            all_chunks.extend(chunks)
            
        # 5. Embed and add to Vector Store
        if all_chunks:
            vector_store.add_chunks(all_chunks)
            vector_store.save(VECTOR_STORE_DIR)
            
        return IndexDocumentResponse(
            status="success",
            paper_id=paper_id,
            title=title,
            chunk_count=len(all_chunks)
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while indexing the PDF: {str(e)}"
        )

@app.post("/api/documents/search", response_model=List[ChunkResponse])
async def search_documents(request: QueryRequest):
    try:
        search_results = vector_store.search(request.query, request.top_k)
        
        response_chunks = []
        for metadata, score in search_results:
            response_chunks.append(ChunkResponse(
                chunk_id=metadata["chunk_id"],
                text=metadata["text"],
                paper_id=metadata["paper_id"],
                page_number=metadata["page_number"],
                section=metadata["section"],
                title=metadata.get("title"),
                score=score
            ))
            
        return response_chunks
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred during search: {str(e)}"
        )

@app.post("/api/research/query", response_model=RAGQueryResponse)
async def query_research(request: RAGQueryRequest):
    """
    RAG endpoint that searches indexed research papers and synthesizes a grounded answer with citations.
    """
    try:
        response = rag_service.answer_query(
            query=request.query,
            top_k=request.top_k,
            paper_ids=request.paper_ids,
            custom_system_prompt=request.system_prompt
        )
        return response
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred during RAG synthesis: {str(e)}"
        )

@app.post("/api/research/summarize", response_model=PaperSummaryResponse)
async def summarize_paper(request: PaperSummaryRequest):
    """
    Summarization endpoint that produces an executive summary and key findings for an indexed paper.
    """
    try:
        response = rag_service.summarize_paper(paper_id=request.paper_id)
        return response
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred during summarization: {str(e)}"
        )

@app.post("/api/research/compare", response_model=PaperComparisonResponse)
async def compare_papers(request: PaperComparisonRequest):
    """
    Compare two or more indexed papers along a specified research aspect.
    """
    try:
        return rag_service.compare_papers(
            paper_ids=request.paper_ids,
            aspect=request.aspect
        )
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred during comparison: {str(e)}"
        )

