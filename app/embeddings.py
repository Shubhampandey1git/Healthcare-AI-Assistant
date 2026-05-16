"""
embeddings.py
-------------
Responsible for:
1. Loading .txt documents from the /data folder
2. Splitting them into overlapping chunks
3. Generating vector embeddings using a local HuggingFace model
4. Storing chunks + embeddings + metadata in ChromaDB

Why these choices:
- HuggingFace 'all-MiniLM-L6-v2': small (80MB), fast, runs locally, no API key needed,
and performs well on semantic similarity tasks. Good enough for a prototype.
- ChromaDB: file-based vector store, zero infrastructure needed, works out of the box.
- RecursiveCharacterTextSplitter: smarter than splitting on fixed character counts —
it tries to split on paragraphs first, then sentences, then words, preserving meaning.
"""

import os
import logging
from typing import List

from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.config import settings

# Set up logging — every important step gets logged so we can trace issues
logger = logging.getLogger(__name__)

def load_documents(data_dir: str) -> list:
    """
    Load all .txt files from the given directory.

    Uses LangChain's DirectoryLoader which wraps TextLoader for each file.
    Each loaded document has:
        - page_content: the raw text
        - metadata: {"source": "data/filename.txt"}

    Args:
        data_dir: Path to the folder containing .txt healthcare documents

    Returns:
        List of LangChain Document objects
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    logger.info(f"Loading documents from: {data_dir}")

    loader = DirectoryLoader(
        data_dir,
        glob="**/*.txt",          # match all .txt files, including subdirectories
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True
    )

    docs = loader.load()

    if not docs:
        raise ValueError(f"No .txt documents found in {data_dir}")

    logger.info(f"Loaded {len(docs)} document(s)")
    return docs


def split_documents(docs: list) -> list:
    """
    Split documents into overlapping chunks.

    Why chunking?
    - LLMs have token limits — you can't feed a whole document as context.
    - Smaller chunks = more precise retrieval (you get exactly the relevant section).
    - Overlap ensures that sentences at chunk boundaries aren't lost.

    chunk_size=500:  ~500 characters per chunk. Small enough for precise retrieval,
                    large enough to contain a complete thought/paragraph.
    chunk_overlap=50: Last 50 characters of a chunk are repeated at the start of the next.
                    This prevents answers from being cut off at chunk boundaries.

    Args:
        docs: List of LangChain Document objects

    Returns:
        List of smaller Document chunks with metadata preserved
    """
    logger.info("Splitting documents into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        # Order matters: try splitting on double newline (paragraph) first,
        # then single newline, then sentence period, then space, then character.
        # This preserves logical structure as much as possible.
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(docs)

    # Enrich metadata: add chunk index and clean up the source path to just the filename.
    # This metadata is what gets returned as "citations" in the /ask response.
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        # e.g. "data/medication_refill_policy.txt" -> "medication_refill_policy.txt"
        chunk.metadata["source"] = os.path.basename(chunk.metadata.get("source", "unknown"))

    logger.info(f"Created {len(chunks)} chunks from {len(docs)} document(s)")
    return chunks


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Load the HuggingFace sentence-transformer embedding model.

    'all-MiniLM-L6-v2' is the standard choice for RAG prototypes:
    - 384-dimensional embeddings (small = fast storage and retrieval)
    - Trained specifically for semantic similarity
    - Runs fully locally, no internet needed after first download
    - First run downloads ~80MB to ~/.cache/huggingface/

    Returns:
        HuggingFaceEmbeddings instance ready to embed text
    """
    logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")

    embeddings = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},   # use "cuda" if GPU is available
        encode_kwargs={"normalize_embeddings": True}
        # normalize_embeddings=True: vectors are unit length.
        # This makes cosine similarity = dot product, which is what ChromaDB uses.
    )

    return embeddings


def build_vector_store(chunks: list, embeddings: HuggingFaceEmbeddings) -> Chroma:
    """
    Create a ChromaDB vector store from document chunks and their embeddings.

    ChromaDB stores:
    - The raw chunk text (page_content)
    - The embedding vector (384 floats)
    - The metadata (source filename, chunk_index)

    persist_directory: ChromaDB saves the index to disk here so it survives restarts.
    collection_name: Logical grouping of documents inside ChromaDB.

    Args:
        chunks: List of Document chunks with metadata
        embeddings: Initialized embedding model

    Returns:
        Chroma vector store instance
    """
    logger.info(f"Building ChromaDB vector store at: {settings.VECTOR_STORE_DIR}")

    # Chroma.from_documents does three things in one call:
    # 1. Calls embeddings.embed_documents() on all chunk texts
    # 2. Stores the vectors in ChromaDB
    # 3. Persists the collection to disk
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=settings.VECTOR_STORE_DIR,
        collection_name=settings.CHROMA_COLLECTION_NAME
    )

    logger.info(f"Vector store built with {len(chunks)} chunks")
    return vector_store


def load_vector_store(embeddings: HuggingFaceEmbeddings) -> Chroma:
    """
    Load an existing ChromaDB vector store from disk.

    Called by the /ask endpoint — we don't rebuild the index on every query,
    we just load what was persisted during /ingest.

    Args:
        embeddings: Same embedding model used during ingestion (must match!)

    Returns:
        Chroma vector store instance ready for similarity search
    """
    logger.info(f"Loading existing vector store from: {settings.VECTOR_STORE_DIR}")

    vector_store = Chroma(
        persist_directory=settings.VECTOR_STORE_DIR,
        embedding_function=embeddings,
        collection_name=settings.CHROMA_COLLECTION_NAME
    )

    return vector_store


def ingest_documents() -> dict:
    """
    End-to-end ingestion pipeline. Called by the POST /ingest endpoint.

    Steps:
        load docs -> split into chunks -> load embedding model -> build vector store

    Returns:
        Summary dict with counts for the API response
    """
    try:
        # Step 1: Load raw documents
        docs = load_documents(settings.DATA_DIR)

        # Step 2: Chunk them
        chunks = split_documents(docs)

        # Step 3: Load the embedding model
        embeddings = get_embedding_model()

        # Step 4: Embed and store in ChromaDB
        build_vector_store(chunks, embeddings)

        summary = {
            "status": "success",
            "documents_loaded": len(docs),
            "chunks_created": len(chunks),
            "vector_store": settings.VECTOR_STORE_DIR
        }
        logger.info(f"Ingestion complete: {summary}")
        return summary

    except FileNotFoundError as e:
        logger.error(f"Ingestion failed — data directory missing: {e}")
        raise
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise