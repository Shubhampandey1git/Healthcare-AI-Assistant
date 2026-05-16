"""
main.py
-------
The FastAPI application — entry point for the entire API.

Exposes three endpoints as required by the assignment:
    GET  /health  -> confirm the service is running
    POST /ingest  -> load documents, chunk, embed, store in ChromaDB
    POST /ask     -> run the agentic RAG pipeline and return an answer

Design decisions:
- All business logic lives in embeddings.py, rag.py, llm.py, agent.py.
main.py only handles HTTP concerns: request parsing, response shaping, error handling.
- Pydantic models define the exact shape of requests and responses.
This gives automatic validation and clear API documentation at /docs.
- HTTPException is used for client errors (4xx), generic Exception for server errors (5xx).
"""

import logging
import sys
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.embeddings import ingest_documents
from app.agent import run_agent

# ---------------------------------------------------------------------------
# LOGGING SETUP
# ---------------------------------------------------------------------------
# Configure once here — all other modules use logging.getLogger(__name__)
# and inherit this configuration automatically.

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)   # print logs to console
    ]
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FASTAPI APP
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Healthcare AI Assistant",
    description=(
        "A RAG-based AI assistant that answers questions from healthcare documents. "
        "Built with LangChain, ChromaDB, and a local Ollama LLM."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# PYDANTIC MODELS — Request and Response shapes
# ---------------------------------------------------------------------------
# Pydantic models do three things:
#   1. Validate incoming request bodies automatically
#   2. Serialize outgoing responses to JSON
#   3. Power the auto-generated API docs at /docs

class AskRequest(BaseModel):
    """Request body for POST /ask"""
    question: str = Field(
        ...,                            # ... means required (no default)
        min_length=3,
        max_length=500,
        description="The healthcare question to answer",
        example="Can a patient request a medication refill through telehealth?"
    )


class SourceDocument(BaseModel):
    """A single source citation returned with an answer"""
    document: str = Field(description="Filename of the source document")
    chunk: str = Field(description="Relevant excerpt from the document")


class AskResponse(BaseModel):
    """Response body for POST /ask"""
    answer: str = Field(description="Generated answer grounded in the documents")
    sources: list[SourceDocument] = Field(description="Source documents used to generate the answer")
    confidence: str = Field(description="One of: high, medium, not_found")
    intent: str = Field(description="Detected intent: knowledge, appointment, or emergency")


class IngestResponse(BaseModel):
    """Response body for POST /ingest"""
    status: str
    documents_loaded: int
    chunks_created: int
    vector_store: str
    message: str


class HealthResponse(BaseModel):
    """Response body for GET /health"""
    status: str
    timestamp: str
    model: str
    embedding_model: str


# ---------------------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"]
)
def health_check():
    """
    Confirm the API is running and return current configuration.

    Always returns 200 if the server is up.
    Does NOT check whether Ollama is running or ChromaDB has data —
    those are checked lazily when /ask is called.
    """
    logger.info("Health check called")
    return HealthResponse(
        status="ok",
        timestamp=datetime.utcnow().isoformat() + "Z",
        model=settings.LLM_MODEL,
        embedding_model=settings.EMBEDDING_MODEL
    )


@app.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest healthcare documents",
    tags=["Documents"]
)
def ingest():
    """
    Load all .txt documents from the /data folder, chunk them,
    generate embeddings, and store them in ChromaDB.

    This must be called once before /ask will work.
    Safe to call again — it will overwrite the existing vector store.

    Returns a summary of how many documents and chunks were processed.
    """
    logger.info("POST /ingest called")

    try:
        result = ingest_documents()
        return IngestResponse(
            status=result["status"],
            documents_loaded=result["documents_loaded"],
            chunks_created=result["chunks_created"],
            vector_store=result["vector_store"],
            message=(
                f"Successfully ingested {result['documents_loaded']} documents "
                f"into {result['chunks_created']} chunks."
            )
        )

    except FileNotFoundError as e:
        # Data folder doesn't exist — client error
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=404, detail=str(e))

    except ValueError as e:
        # No documents found in folder — client error
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        # Unexpected error — server error
        logger.error(f"Ingestion failed with unexpected error: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a healthcare question",
    tags=["Q&A"]
)
def ask(request: AskRequest):
    """
    Answer a healthcare question using the RAG pipeline.

    The question is routed through the agent:
    - Emergency questions -> immediate safety response
    - Appointment questions -> mock scheduling tool
    - All other questions -> RAG pipeline (ChromaDB + Ollama LLM)

    If the answer cannot be found in the documents, the response will
    clearly state this rather than hallucinating an answer.
    """
    logger.info(f"POST /ask called with question: '{request.question}'")

    try:
        result = run_agent(request.question)

        # Normalise sources into SourceDocument objects.
        # run_agent returns sources as raw dicts — Pydantic needs typed objects.
        sources = [
            SourceDocument(
                document=s.get("document", "unknown"),
                chunk=s.get("chunk", "")
            )
            for s in result.get("sources", [])
        ]

        return AskResponse(
            answer=result["answer"],
            sources=sources,
            confidence=result["confidence"],
            intent=result.get("intent", "knowledge")
        )

    except ValueError as e:
        # e.g. vector store not found, empty question — client error
        logger.warning(f"Bad request to /ask: {e}")
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        # e.g. Ollama not running, ChromaDB read error — server error
        logger.error(f"/ask failed with unexpected error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate answer: {str(e)}"
        )


# ---------------------------------------------------------------------------
# STARTUP EVENT
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    """
    Runs once when the FastAPI server starts.
    Logs the configuration so it's easy to confirm settings at a glance.
    """
    logger.info("=" * 60)
    logger.info("Healthcare AI Assistant starting up")
    logger.info(f"  LLM model       : {settings.LLM_MODEL}")
    logger.info(f"  Ollama URL      : {settings.OLLAMA_BASE_URL}")
    logger.info(f"  Embedding model : {settings.EMBEDDING_MODEL}")
    logger.info(f"  Vector store    : {settings.VECTOR_STORE_DIR}")
    logger.info(f"  Data directory  : {settings.DATA_DIR}")
    logger.info(f"  Chunk size      : {settings.CHUNK_SIZE}")
    logger.info(f"  Top-k retrieval : {settings.TOP_K_RESULTS}")
    logger.info("=" * 60)
    logger.info("API docs available at: http://localhost:8000/docs")