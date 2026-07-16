"""
=============================================================================
Axiom Matrix // Semantic Spatial Lab
Module: main.py (Async REST API Engine)
=============================================================================
This backend component provides asynchronous endpoints for document/image processing,
semantic search vector operations, and factual grounding using FastAPI.
"""

import os
import sys
import logging
import datetime
import uuid  # <--- MUST BE IN main.py
from typing import List, Dict, Any

# Force path configuration for clean module resolution inside backend/
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import requests
from dotenv import load_dotenv

# Import our decoupled RAG processing engine operations
from rag_engine import (
    extract_ocr_from_image,
    sliding_window_chunking,
    generate_voyage_embeddings,
    QdrantLocalEngine
)

# ---------------------------------------------------------------------------
# Environmental & Configuration Loading
# ---------------------------------------------------------------------------
# Manually load dot-env configurations targeting parent root folder path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env_file_path = os.path.join(BASE_DIR, ".env")

if os.path.exists(env_file_path):
    load_dotenv(dotenv_path=env_file_path)
    print(f"[INIT] Loaded environment configuration from: {env_file_path}")
else:
    print(f"[WARNING] .env file not found at expected path: {env_file_path}. Operating on raw system environment variables.")

# Configure REST logging levels
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("AxiomMatrix.API")

# Verify essential credentials
for key in ["GROQ_API_KEY", "VOYAGE_API_KEY"]:
    if not os.environ.get(key):
        logger.warning(f"Critical configuration variable '{key}' is missing. External requests may fail.")

# ---------------------------------------------------------------------------
# FastAPI Initialization & CORS Security Settings
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Axiom Matrix // Semantic Spatial API",
    version="1.0.0",
    description="Secure REST core powering Decoupled Spatial Multi-Modal Vector Operations."
)

# Completely open CORS profiles to enable smooth cross-origin browser interactions
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Qdrant Memory Client singleton (1024-dimension space)
qdrant_engine = QdrantLocalEngine(collection_name="axiom_matrix_vectors", vector_size=1024)

# ---------------------------------------------------------------------------
# Active Local State Registry Cache
# ---------------------------------------------------------------------------
# Tracks document indexes, filenames, chunk configurations, and aggregate vectors
global_matrix_registry: List[Dict[str, Any]] = []

# ---------------------------------------------------------------------------
# Pydantic Query Contracts
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Raw query search target string.")


# ---------------------------------------------------------------------------
# Independent Utility Functions
# ---------------------------------------------------------------------------
def generate_voyage_query_embedding(query_text: str) -> List[float]:
    """
    Submits queries cleanly using Voyage AI's specialized query parameters (input_type="query").
    """
    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise ValueError("VOYAGE_API_KEY is missing from environment variables.")
        
    url = "https://api.voyageai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "input": [query_text],
        "model": "voyage-3.5",
        "input_type": "query"
    }
    
    response = requests.post(url, json=payload, headers=headers, timeout=25)
    if response.status_code != 200:
        logger.error(f"Voyage query embedding endpoint failed: {response.text}")
        raise RuntimeError(f"Voyage AI returned error code status: {response.status_code}")
        
    response_data = response.json()
    return response_data["data"][0]["embedding"]


def generate_grounded_answer(query: str, context_blocks: List[Dict[str, Any]]) -> str:
    """
    Generates a context-constrained answer using Groq's llama-3.3-70b-versatile model.
    Enforces a strict truth model and formatted inline brackets referencing.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from environment variables.")
        
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # Construct structured context payload with explicit bracket reference sources
    formatted_context_list = []
    for hit in context_blocks:
        formatted_context_list.append(
            f"--- REFERENCE SOURCE: [{hit['source']}] (Similarity: {hit['score']:.4f}) ---\n"
            f"{hit['text']}\n"
        )
    joined_context = "\n".join(formatted_context_list)
    
    system_instruction = (
        "You are an elite, highly accurate Semantic Spatial Q&A assistant.\n"
        "Evaluate the context passages and answer the user query strictly.\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "1. Rely ONLY on the provided context passages. Do not assume or extrapolate.\n"
        "2. If the answer cannot be verified fully from the provided passages, output exactly "
        "'I don't know based on the provided documents.' and nothing else.\n"
        "3. You MUST provide inline citations for your claims using bracket file references, e.g., [receipt.png], "
        "exactly as specified under reference source headers. If information is pulled from multiple sources, "
        "list each source sequentially (e.g. [doc1.txt][receipt.png]).\n"
        "4. Be objective, concise, and direct. Do not add summaries, commentary, introductions, or conversational filler."
    )
    
    user_prompt = f"Context passages:\n{joined_context}\n\nQuery: {query}"
    
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.0,  # Enforce a zero-variance temperature model
        "max_tokens": 1024
    }
    
    response = requests.post(url, json=payload, headers=headers, timeout=45)
    if response.status_code != 200:
        logger.error(f"Groq completions query failed (HTTP status {response.status_code}): {response.text}")
        raise RuntimeError(f"Groq API returned HTTP error status: {response.status_code}")
        
    response_data = response.json()
    return response_data["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Endpoint Routing Architecture
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health_check():
    """
    Exposes operational node integrity metrics.
    """
    total_vectors = sum(item["vector_count"] for item in global_matrix_registry)
    return {
        "status": "healthy",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "registered_documents": len(global_matrix_registry),
        "total_active_vectors": total_vectors
    }


@app.get("/api/registry")
async def get_matrix_registry():
    """
    Returns the active local-state cache tracking list.
    """
    return {
        "count": len(global_matrix_registry),
        "registry": global_matrix_registry
    }


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Asynchronous upload route checking file formats.
    Routes images directly to Vision OCR and text to standard parsing pipelines.
    """
    logger.info(f"Incoming file processing stream initiated: '{file.filename}' (Type: {file.content_type})")
    
    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty file parameters received."
            )
            
        content_type = file.content_type or ""
        filename_lower = file.filename.lower() if file.filename else ""
        
        # 1. Routing logic checking multi-modal configurations
        if content_type.startswith("image/") or filename_lower.endswith((".png", ".jpg", ".jpeg", ".webp")):
            logger.info("Multipart request routed to Groq Vision OCR subsystem.")
            raw_text = extract_ocr_from_image(raw_bytes, file.filename)
        else:
            logger.info("Multipart request routed to native UTF-8 text decoder.")
            try:
                raw_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Standard decode failed. File contains binary layouts or non-UTF8 values."
                )
                
        if not raw_text.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Parsing produced empty textual structures."
            )
            
        # 2. Text slide-window segmentation
        chunking_output = sliding_window_chunking(raw_text, chunk_size=45, overlap=10)
        chunk_texts = [segment.text for segment in chunking_output.chunks]
        
        if not chunk_texts:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No chunks generated from extracted text layout."
            )
            
        # 3. Dense embeddings mapping using Voyage AI
        embeddings = generate_voyage_embeddings(chunk_texts)
        
        # 4. Local Qdrant upsert index mapping
        upserted_count = qdrant_engine.upsert_indexed_points(
            chunks=chunk_texts,
            embeddings=embeddings,
            filename=file.filename
        )
        
        # 5. Mirror indexing metrics back to local-state global matrix registry
        registry_record = {
            "id": str(uuid_generator := uuid.uuid4()),
            "filename": file.filename,
            "chunk_count": len(chunk_texts),
            "vector_count": upserted_count,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
        }
        global_matrix_registry.append(registry_record)
        
        logger.info(f"File '{file.filename}' processed and mapped cleanly to state indexes.")
        return {
            "status": "success",
            "index": f"REGISTRY-{len(global_matrix_registry)}",
            "record": registry_record
        }
        
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.exception("Internal process failure during multipart upload operations.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline Processing Error: {str(e)}"
        )


@app.post("/api/query")
async def query_spatial_matrix(payload: QueryRequest):
    """
    Processes search queries against the local Qdrant memory instance,
    retrieving the top 3 similarity candidates, and passes context to Llama-3.3.
    """
    logger.info(f"Received query request processing stream: '{payload.query}'")
    
    try:
        # 1. Embed query targets using specialized input_type="query" parameter configs
        query_vector = generate_voyage_query_embedding(payload.query)
        
        # 2. Search local memory index for Top 3 candidates
        search_hits = qdrant_engine.search_similarity(query_vector, limit=3)
        
        if not search_hits:
            logger.warning("No context records found in current Qdrant index bounds.")
            return {
                "result": "I don't know based on the provided documents.",
                "citations": []
            }
            
        # 3. Build grounding context and pass targets to Llama-3.3
        grounded_answer = generate_grounded_answer(payload.query, search_hits)
        
        # 4. Map return values safely back to frontend layout expectations
        citations_output = []
        for index, hit in enumerate(search_hits):
            citations_output.append({
                "id": f"CIT-00{index+1}",
                "distance": f"{hit['score']:.4f}",
                "reference": f"{hit['source']} (Chunk {hit['chunk_index']})"
            })
            
        return {
            "result": grounded_answer,
            "citations": citations_output
        }
        
    except Exception as e:
        logger.exception("Failed execution of semantic matrix spatial query.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query Execution Failure: {str(e)}"
        )


# ---------------------------------------------------------------------------
# Module Main Bootstrap Execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    # Standalone diagnostic runner launch mapping
    logger.info("Booting local ASGI server target...")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)