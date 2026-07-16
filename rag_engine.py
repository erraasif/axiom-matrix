"""
=============================================================================
Axiom Matrix // Semantic Spatial Lab
Module: rag_engine.py (Standalone Decoupled RAG Pipeline)
=============================================================================
This backend service manages Base64 raw document encoding, multimodal vision 
OCR ingestion using Groq, sliding-window chunking, Voyage AI dense 1024-dim 
embeddings generation, and local Qdrant memory indexing.
"""

import os
import base64
import uuid
import logging
from typing import List, Dict, Any, Optional
import requests
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s"
)
logger = logging.getLogger("AxiomMatrix.RAGEngine")

# ---------------------------------------------------------------------------
# Qdrant Client Check & Import
# ---------------------------------------------------------------------------
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct
except ImportError:
    logger.critical(
        "Dependency missing: qdrant-client. Please install it using: "
        "pip install qdrant-client"
    )
    raise

# ===========================================================================
# 1. Image Encoding & Native Base64 Utility
# ===========================================================================

def determine_mime_type(image_bytes: bytes, filename: str) -> str:
    """
    Determines the correct image MIME type based on file signature headers
    (magic bytes) or extension fallback.
    """
    filename_lower = filename.lower()
    
    # 1. Header Magic Bytes Check
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    elif image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    elif image_bytes.startswith(b"GIF87a") or image_bytes.startswith(b"GIF89a"):
        return "image/gif"
    elif image_bytes.startswith(b"RIFF") and b"WEBP" in image_bytes[:16]:
        return "image/webp"
        
    # 2. Extension Fallback Check
    if filename_lower.endswith(".png"):
        return "image/png"
    elif filename_lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    elif filename_lower.endswith(".webp"):
        return "image/webp"
    elif filename_lower.endswith(".gif"):
        return "image/gif"
        
    return "image/jpeg"  # Default generic safe fallback


def encode_image_to_base64_data_url(image_bytes: bytes, filename: str) -> str:
    """
    Encodes raw image bytes into a native Base64 Data URL string block
    supported natively by vision LLMs.
    """
    # Defensive bounds validation check
    if not image_bytes or len(image_bytes) == 0:
        logger.error("Attempted to encode empty image payload.")
        raise ValueError("Image bytes cannot be empty.")
        
    mime_type = determine_mime_type(image_bytes, filename)
    base64_encoded = base64.b64encode(image_bytes).decode("utf-8")
    
    logger.info(f"Successfully encoded {len(image_bytes)} bytes to Base64 {mime_type} URL structure.")
    return f"data:{mime_type};base64,{base64_encoded}"


# ===========================================================================
# 2. Advanced Vision OCR Extraction Handler (Groq Model Ingestion)
# ===========================================================================

def extract_ocr_from_image(image_bytes: bytes, filename: str) -> str:
    """
    Transmits the Base64 image payload directly to Groq's multimodal vision
    endpoint (llama-3.2-11b-vision-preview) utilizing a strict systemic prompt
    directing it to act as a raw OCR scanner data transcriber.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        logger.error("GROQ_API_KEY is not defined in environment variables.")
        raise ValueError("Missing GROQ_API_KEY environment variable configuration.")
        
    base64_data_url = encode_image_to_base64_data_url(image_bytes, filename)
    
    # Direct strict system prompt to avoid LLM formatting, commentary, or conversational talk
    system_directive = (
        "You are a raw OCR scanner data transcriber. Pull every alphanumeric code, "
        "transaction ID, value, title, and row item parameter from the image with 100% precision. "
        "Do not add conversational talk, explanations, summaries, formatting, or introductions. "
        "Output ONLY the extracted alphanumeric and structural text records exactly as they appear."
    )
    
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama-3.2-11b-vision-preview",
        "messages": [
            {
                "role": "system",
                "content": system_directive
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Transcribe all visible metrics, codes, parameters, and tables from this document layout."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": base64_data_url
                        }
                    }
                ]
            }
        ],
        "temperature": 0.0,  # Minimize extraction variance
        "max_tokens": 1500
    }
    
    try:
        logger.info(f"Initiating OCR vision api-call to Groq for visual target file: {filename}")
        response = requests.post(url, json=payload, headers=headers, timeout=60)
        
        if response.status_code != 200:
            logger.error(f"Groq OCR Vision endpoint failure (HTTP status {response.status_code}): {response.text}")
            raise RuntimeError(f"Groq API returned HTTP error code {response.status_code}")
            
        response_data = response.json()
        transcription = response_data["choices"][0]["message"]["content"]
        
        if not transcription:
            logger.warning("Groq OCR endpoint returned an empty content result block.")
            return ""
            
        logger.info("OCR transcription generated successfully.")
        return transcription.strip()
        
    except Exception as e:
        logger.exception(f"Critical error executing vision OCR processing for file: {filename}")
        raise e


# ===========================================================================
# 3. Pydantic Model Contracts & Sliding Window Chunking Segmenter
# ===========================================================================

class ChunkSegment(BaseModel):
    """
    Represents a validated window segment.
    """
    text: str = Field(..., min_length=1, description="Raw chunk segment text content.")
    word_count: int = Field(..., description="Calculated word count inside chunk boundaries.")

    @field_validator("word_count")
    @classmethod
    def validate_word_count(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Segment word count validation failed: count must be greater than zero.")
        return v


class ChunkingResult(BaseModel):
    """
    Holds a collection of validated chunk segments.
    """
    chunks: List[ChunkSegment] = Field(default_factory=list, description="Array of validated sliding segments.")


def sliding_window_chunking(text: str, chunk_size: int = 45, overlap: int = 10) -> ChunkingResult:
    """
    Splits text inputs and visual OCR output into groups of ~45 words with
    a tight 10-word overlap margin. Validated via strict Pydantic model schemas.
    """
    if not text or not text.strip():
        logger.warning("Empty string block passed to sliding_window_chunking engine.")
        return ChunkingResult(chunks=[])
        
    # Bounds check defense: correct logic loops on extreme parameters
    if chunk_size < 1:
        logger.warning(f"Invalid chunk_size {chunk_size} adjusted to 45.")
        chunk_size = 45
    if overlap < 0:
        logger.warning(f"Invalid negative overlap {overlap} adjusted to 10.")
        overlap = 10
    if overlap >= chunk_size:
        adjusted_overlap = chunk_size - 1 if chunk_size > 1 else 0
        logger.warning(f"Overlap value restricted to {adjusted_overlap} to preserve layout bounds.")
        overlap = adjusted_overlap
        
    words = text.split()
    total_words = len(words)
    
    if total_words == 0:
        return ChunkingResult(chunks=[])
        
    segments_list: List[ChunkSegment] = []
    step = chunk_size - overlap
    
    # Safe step check to prevent loop lock
    if step <= 0:
        step = 1
        
    for i in range(0, total_words, step):
        segment_words = words[i:i + chunk_size]
        segment_text = " ".join(segment_words)
        
        if not segment_text.strip():
            continue
            
        # Pydantic validates input segment conforms to internal type requirements
        chunk_segment = ChunkSegment(
            text=segment_text,
            word_count=len(segment_words)
        )
        segments_list.append(chunk_segment)
        
        # Stop iteration if we reached or exceeded the end bounds
        if i + chunk_size >= total_words:
            break
            
    logger.info(f"Chunking finished. Raw text parsed into {len(segments_list)} segments.")
    return ChunkingResult(chunks=segments_list)


# ===========================================================================
# 4. Voyage AI Mapping (Dense 1024-Dimensional Vectors)
# ===========================================================================

def generate_voyage_embeddings(chunks: List[str]) -> List[List[float]]:
    """
    Generates high-fidelity dense embeddings utilizing Voyage AI's voyage-3.5 
    model with strict document intent configurations.
    Returns 1024-dimensional floating vector matrices.
    """
    if not chunks:
        return []
        
    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        logger.error("VOYAGE_API_KEY environment variable is not defined.")
        raise ValueError("Missing VOYAGE_API_KEY environment variable configuration.")
        
    url = "https://api.voyageai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "input": chunks,
        "model": "voyage-3.5",
        "input_type": "document"
    }
    
    try:
        logger.info(f"Generating voyage-3.5 embeddings for {len(chunks)} target documents.")
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        
        if response.status_code != 200:
            logger.error(f"Voyage AI endpoint returned an error (HTTP {response.status_code}): {response.text}")
            raise RuntimeError(f"Voyage API returned HTTP status {response.status_code}")
            
        response_data = response.json()
        embeddings = [item["embedding"] for item in response_data["data"]]
        
        # Defensive bounds dimension integrity verify checks
        for i, emb in enumerate(embeddings):
            if len(emb) != 1024:
                logger.warning(
                    f"Dimension mismatch at index {i}. Expected 1024 float dimensions, but found {len(emb)}."
                )
                
        return embeddings
        
    except Exception as e:
        logger.exception("Critical exception encountered retrieving Voyage AI embeddings.")
        raise e


# ===========================================================================
# 5. Local Qdrant Engine Instance (:memory:)
# ===========================================================================

class QdrantLocalEngine:
    """
    A localized transactional Qdrant database instance loaded completely in memory
    for low-latency vector management and testing simulation.
    """
    def __init__(self, collection_name: str = "axiom_matrix_vectors", vector_size: int = 1024):
        self.collection_name = collection_name
        self.vector_size = vector_size
        
        # Instantiate localized in-memory sync engine instance
        logger.info("Initializing in-memory local Qdrant engine instance.")
        self.client = QdrantClient(":memory:")
        self._initialize_collection()

    def _initialize_collection(self) -> None:
        """
        Creates collection holding configurations matching Cosine similarity 
        search models.
        """
        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE
                )
            )
            logger.info(
                f"Successfully initialized local memory collection: {self.collection_name} (Dim: {self.vector_size})"
            )
        except Exception as e:
            logger.error(f"Failed to create memory collection {self.collection_name}: {e}")
            raise e

    def upsert_indexed_points(self, chunks: List[str], embeddings: List[List[float]], filename: str) -> int:
        """
        Bundles text data and computed vector arrays together before executing 
        an atomic local database save step.
        """
        # Defensive check
        if len(chunks) != len(embeddings):
            logger.error("Array bounds size mismatch inside parameters mapping schema.")
            raise ValueError("Both chunks and embeddings lists must be identical in length.")
            
        points = []
        for index, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
            if len(embedding) != self.vector_size:
                logger.error(
                    f"Vector configuration size mismatch at index {index}. Expected {self.vector_size} dimensions."
                )
                continue
                
            point_uuid = str(uuid.uuid4())
            points.append(
                PointStruct(
                    id=point_uuid,
                    vector=embedding,
                    payload={
                        "text": chunk_text,
                        "source": filename,
                        "chunk_index": index
                    }
                )
            )
            
        if not points:
            logger.warning("No valid points to index into local memory db.")
            return 0
            
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            logger.info(f"Database sync finished. Upserted {len(points)} elements into collection: {self.collection_name}.")
            return len(points)
        except Exception as e:
            logger.exception("Failed to write to local memory Qdrant collection.")
            raise e

    def search_similarity(self, query_vector: List[float], limit: int = 3) -> List[Dict[str, Any]]:
        """
        Query memory database matching similarity criteria.
        """
        if len(query_vector) != self.vector_size:
            logger.error(f"Inbound query dimension is invalid. Size: {len(query_vector)}")
            raise ValueError(f"Vector size must match configuration parameter size {self.vector_size}.")
            
        try:
            hits = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=limit
            )
            
            records = []
            for hit in hits:
                records.append({
                    "id": hit.id,
                    "score": hit.score,
                    "text": hit.payload.get("text", ""),
                    "source": hit.payload.get("source", ""),
                    "chunk_index": hit.payload.get("chunk_index", 0)
                })
            return records
        except Exception as e:
            logger.exception("Failed search query execution.")
            raise e


# ===========================================================================
# 6. Optional Self-Contained Diagnostic Main Block
# ===========================================================================

if __name__ == "__main__":
    logger.info("Initializing diagnostic runs for verification of pipeline functions...")
    
    # 1. Sliding Window Chunking Validation Test
    mock_input_text = " ".join([f"Word_{x}" for x in range(1, 101)])
    result_chunks = sliding_window_chunking(mock_input_text, chunk_size=45, overlap=10)
    
    assert len(result_chunks.chunks) > 0, "Chunking generated an empty result set."
    logger.info(f"Test Pass: Validated sliding-window logic. Generated chunks: {len(result_chunks.chunks)}")
    for i, chk in enumerate(result_chunks.chunks):
        logger.info(f"Chunk Segment {i} [Size {chk.word_count}]: {chk.text[:60]}...")

    # 2. Local Database Initialization Test
    try:
        engine = QdrantLocalEngine(collection_name="test_diagnostic_index", vector_size=1024)
        logger.info("Test Pass: In-memory Qdrant instance setup verified.")
    except Exception as e:
        logger.error(f"Qdrant engine setup failure in verification step: {e}")