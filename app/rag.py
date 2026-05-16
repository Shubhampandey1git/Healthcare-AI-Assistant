"""
rag.py
------
Responsible for:
1. Taking a user question
2. Converting it to an embedding and searching ChromaDB for similar chunks
3. Passing the retrieved chunks to the LLM for answer generation
4. Returning the final answer with citations

This is the core RAG loop:
    Question -> Embed -> Retrieve -> Augment Prompt -> Generate -> Return

Why RAG over pure LLM?
- A plain LLM answers from training data — it halluccinates and has no knowledge
of your specific documents.
- RAG grounds the LLM in your actual documents — it can only answer what's there.
- It also gives you citations, so users can verify the source.
"""

import logging
import os

from app.config import settings
from app.embeddings import get_embedding_model, load_vector_store
from app.llm import generate_answer

logger = logging.getLogger(__name__)


def vector_store_exists() -> bool:
    """
    Check whether the ChromaDB vector store has been built yet.

    ChromaDB creates a file called 'chroma.sqlite3' inside the persist directory
    when documents are ingested. We use this as a proxy to check if ingestion
    has been run at least once.

    Returns:
        True if the vector store exists on disk, False otherwise
    """
    db_file = os.path.join(settings.VECTOR_STORE_DIR, "chroma.sqlite3")
    return os.path.exists(db_file)


def retrieve_relevant_chunks(question: str, vector_store) -> list:
    """
    Search ChromaDB for the most semantically similar chunks to the question.

    How it works:
    1. The question is converted to an embedding vector (same model used during ingestion).
    2. ChromaDB computes cosine similarity between the question vector and all stored chunk vectors.
    3. The top-k most similar chunks are returned.

    This is pure semantic search — it finds meaning, not just keywords.
    For example, "Can I get my prescription renewed online?" will match chunks
    about "medication refill via patient portal" even though the words differ.

    Args:
        question: The user's raw question string
        vector_store: Loaded Chroma instance

    Returns:
        List of Document objects (chunks) most relevant to the question
    """
    logger.info(f"Searching vector store for: '{question}' (top_k={settings.TOP_K_RESULTS})")

    # similarity_search embeds the question and finds the nearest chunks
    retrieved_chunks = vector_store.similarity_search(
        query=question,
        k=settings.TOP_K_RESULTS
    )

    logger.info(f"Retrieved {len(retrieved_chunks)} chunks")

    # Log which documents were retrieved — useful for debugging during demo
    for i, chunk in enumerate(retrieved_chunks):
        source = chunk.metadata.get("source", "unknown")
        logger.info(f"  Chunk {i+1}: {source} — '{chunk.page_content[:80].strip()}...'")

    return retrieved_chunks


def answer_question(question: str) -> dict:
    """
    End-to-end RAG pipeline for a single question. Called by the /ask endpoint.

    Full flow:
        1. Validate input
        2. Check vector store exists (i.e. /ingest has been run)
        3. Load embedding model + vector store
        4. Retrieve relevant chunks via semantic search
        5. Pass chunks + question to LLM for grounded answer generation
        6. Return structured response with answer, sources, and confidence

    Args:
        question: The user's question string

    Returns:
        dict with keys: answer, sources, confidence

    Raises:
        ValueError: If question is empty or vector store doesn't exist
        Exception: If retrieval or LLM generation fails
    """

    # --- Input validation ---
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    # --- Guard: make sure /ingest has been called first ---
    if not vector_store_exists():
        raise ValueError(
            "Vector store not found. Please call POST /ingest first to process the documents."
        )

    try:
        # --- Step 1: Load embedding model ---
        # Must be the same model used during ingestion — if they differ,
        # the similarity search will return garbage results.
        embeddings = get_embedding_model()

        # --- Step 2: Load the persisted ChromaDB vector store ---
        vector_store = load_vector_store(embeddings)

        # --- Step 3: Semantic search — find relevant chunks ---
        retrieved_chunks = retrieve_relevant_chunks(question, vector_store)

        # --- Step 4: Generate grounded answer using LLM ---
        # generate_answer builds the prompt, calls Ollama, and returns
        # the answer + sources + confidence level
        result = generate_answer(question, retrieved_chunks)

        logger.info(f"Answer generated. Confidence: {result['confidence']}")
        return result

    except ValueError:
        raise  # re-raise validation errors as-is for the API layer to handle
    except Exception as e:
        logger.error(f"RAG pipeline failed for question '{question}': {e}")
        raise