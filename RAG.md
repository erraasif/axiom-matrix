# Axiom Matrix // Semantic Spatial Lab

This repository houses the decoupling logic, processing engine, and UI interface configurations for the **Axiom Matrix // Semantic Spatial Lab**. 

The architecture divides client-side presentation patterns from remote, containerized vector retrieval services, creating an independent pipeline for document data extraction, analysis, and localized memory storage.

---

## 🌌 System Architecture Flow

The system operates across two separate modules communicating via structured HTTP network gateways:

```text
┌────────────────────────────────────────────────────────────────────────┐
│                      FRONTEND PRESENTATION LAYER                       │
│  Symmetric 50/50 Layout | HTML5 Canvas Radar Loop | Decoupled Gateway  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                         Multipart / JSON Requests
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        BACKEND SERVICE LAYER                           │
│             FastAPI Router & Local State Registry Cache                │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
            ┌───────────────────────┴───────────────────────┐
            ▼                                               ▼
   [Image / Doc Input]                            [Query / Prompt Input]
   Groq OCR Vision Pipeline                        Voyage AI Embedding Map
   (llama-3.2-11b-vision-preview)                  (voyage-3.5 @ 1024-dim)
            │                                               │
            ▼                                               ▼
   Sliding Window Chunker                         Qdrant Vector Engine
   (~45 words, 10-word overlap)                   (Cosine Similarity search)
            │                                               │
            ▼                                               ▼
   Voyage AI Embedding Map                         Prompt & Context Assembly
   (voyage-3.5 @ 1024-dim)                                  │
            │                                               ▼
            ▼                                      Groq Reasoning Engine
   Qdrant Indexing (:memory:)                      (llama-3.3-70b-versatile)
            │                                               │
            └───────────────► [System DB] ──────────────────┘
```

---

## 🛠️ Component Breakdown

### 1. Presentation Layer (Frontend Assets)
*   **`assets/css/lab-style.css`**: Manages the high-contrast symmetric 50/50 dashboard layout. Includes a `.light-override` body filter class which instantly drops blur rules, switches ambient dark backgrounds to pure white `#FFFFFF`, and converts header text to sharp charcoal `#0F172A`.
*   **`assets/js/matrix-3d.js`**: Drives an automated, continuous circular radar sweep over the dropzone container using standard HTML5 Canvas 2D render loops locked to 60FPS using `requestAnimationFrame`.
*   **`assets/js/gateway-api.js`**: An independent async client script routing metadata payloads and image vectors to the backend endpoints and outputting reference citation matrices.

### 2. Processing Layer (Backend Services)
*   **`main.py`**: A unified FastAPI application executing asynchronous routers, hosting the CORS middleware profiles, and maintaining the dynamic system metrics logs.
*   **`rag_engine.py`**: The RAG orchestrator, executing:
    *   **Native Base64 Encoder**: Handles file format validation, identifies MIME properties via headers, and translates raw document files into safe Data URLs.
    *   **Groq Multimodal OCR Parser**: Sends document structures to `llama-3.2-11b-vision-preview` under a system instruction to output raw extracted alphanumeric text parameters, records, and table matrices with no conversational filler.
    *   **Sliding Window Tokenizer**: Groups processed outputs into segments of ~45 words with a 10-word overlap, validated via strict Pydantic structures.
    *   **Voyage Embedding Service**: Maps standard text blocks to dense, 1024-dimensional float arrays via Voyage AI's `voyage-3.5` (optimized for document layout representations).
    *   **Qdrant Indexing Engine**: Manages transactional CRUD tasks inside an in-memory (`:memory:`) Qdrant database instance configured for Cosine Similarity matching.

---

## ⚡ API Endpoint Specifications

### 1. Ingest Data Frame
*   **Route**: `POST /api/upload`
*   **Content-Type**: `multipart/form-data`
*   **Parameters**: `file: UploadFile`
*   **Response Model**:
```json
{
  "status": "success",
  "index": "REGISTRY-1",
  "record": {
    "id": "7ac98b11-9a72-4632-9c3f-c68e1a5f6e80",
    "filename": "invoice_90412.png",
    "chunk_count": 3,
    "vector_count": 3,
    "timestamp": "2026-07-15T18:53:20.123456+00:00"
  }
}
```

### 2. Query Spatial Engine
*   **Route**: `POST /api/query`
*   **Content-Type**: `application/json`
*   **Request Model**:
```json
{
  "query": "What is the transaction value for ID 90412?"
}
```
*   **Response Model**:
```json
{
  "result": "The transaction value for ID 90412 is $4,821.50 [invoice_90412.png].",
  "citations": [
    {
      "id": "CIT-001",
      "distance": "0.0815",
      "reference": "invoice_90412.png (Chunk 0)"
    }
  ]
}
```

---

## 🛡️ Truth Grounding Protocols

To avoid semantic hallucinations, output paths from the final reasoning layer (`llama-3.3-70b-versatile`) are strictly governed:
1.  **Zero-Variance Temperature (0.0)**: Forces deterministic response generations.
2.  **Context Enforcement Limit**: If the context window lacks explicit proof to satisfy the prompt, the model is strictly configured to return:
    > "I don't know based on the provided documents."
3.  **Strict Source Attribution**: Factual claims must be accompanied by inline bracket citations containing the original filename reference (e.g., `[receipt.png]`).

---

## 🚀 Setup & Execution Guide

### Configuration
Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
VOYAGE_API_KEY=your_voyage_api_key_here
```

### Server Installation & Startup
Open your terminal inside the root project directory and execute:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Boot the FastAPI API server
python main.py
```
The server will bind to `http://127.0.0.1:8000`.

### Running the Presentation Interface
Since the frontend and backend are decoupled, you can host the UI static files locally through any basic server option:

```bash
# Host the UI files on port 3000
python -m http.server 3000
```
Open your browser and navigate to `http://localhost:3000/frontend/index.html` to access the console.
```