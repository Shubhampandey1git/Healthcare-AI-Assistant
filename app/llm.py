"""
llm.py
------
Responsible for:
1. Connecting to the local Ollama LLM (LLaMA3 or Mistral)
2. Building the prompt with retrieved context
3. Sending the prompt and returning a grounded answer
4. Detecting when the answer is not in the documents

Why Ollama?
- Runs 100% locally — no API key, no cost, no data leaving your machine.
- Bonus points in the assignment for using a local/on-premise LLM.
- Simple HTTP API that LangChain wraps cleanly.
- Supports LLaMA3, Mistral, Phi, Gemma — all valid choices.
"""

import logging
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

from app.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PROMPT TEMPLATE
# ---------------------------------------------------------------------------
# This is the most important part of the entire system.
# The prompt does four things:
#   1. Tells the LLM it is a healthcare assistant (sets persona)
#   2. Gives it the retrieved document chunks as context
#   3. Tells it to ONLY answer from that context (prevents hallucination)
#   4. Tells it what to say when it doesn't know (graceful fallback)
#
# {context} and {question} are placeholders filled in at runtime.
# ---------------------------------------------------------------------------

HEALTHCARE_PROMPT_TEMPLATE = """You are a professional healthcare assistant at a hospital. \
Your job is to answer patient questions accurately and clearly based solely on the \
provided document excerpts below.

STRICT RULES YOU MUST FOLLOW:
- Answer ONLY using the information in the provided context.
- If the context does not contain enough information to answer the question, respond with exactly:
  "I could not find this information in the provided documents."
- Do NOT guess, infer, or use any outside knowledge.
- Do NOT provide personal medical diagnoses or specific medical advice.
- Keep your response professional, clear, and concise.
- If the answer spans multiple points, use a short numbered list.

CONTEXT FROM DOCUMENTS:
{context}

PATIENT QUESTION:
{question}

ANSWER:"""

# Build the LangChain PromptTemplate object.
# input_variables tells LangChain which placeholders to expect.
PROMPT = PromptTemplate(
    template=HEALTHCARE_PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)


def get_llm() -> OllamaLLM:
    """
    Initialize and return the Ollama LLM client.

    OllamaLLM connects to the Ollama server running locally.
    The model must already be pulled: `ollama pull llama3`

    temperature=0.0: We want deterministic, factual answers.
                    Higher temperature = more creative but also more likely to hallucinate.

    Returns:
        OllamaLLM instance
    """
    logger.info(f"Connecting to Ollama: model={settings.LLM_MODEL}, url={settings.OLLAMA_BASE_URL}")

    llm = OllamaLLM(
        model=settings.LLM_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=settings.LLM_TEMPERATURE,
        num_predict=settings.LLM_MAX_TOKENS,  # max tokens to generate
    )

    return llm


def format_context(retrieved_chunks: list) -> str:
    """
    Format retrieved document chunks into a single context string for the prompt.

    Each chunk gets labelled with its source filename and chunk index.
    This makes it easy for the LLM to reference which document it's using,
    and it's also what we parse for citations in the API response.

    Example output:
        [Source: medication_refill_policy.txt | Chunk 3]
        Medication refill requests may be reviewed during telehealth visits...

        [Source: telehealth_guidelines.txt | Chunk 7]
        Telehealth is appropriate for follow-up consultations...

    Args:
        retrieved_chunks: List of LangChain Document objects from ChromaDB retrieval

    Returns:
        Formatted string to insert into the prompt as {context}
    """
    formatted_parts = []

    for chunk in retrieved_chunks:
        source = chunk.metadata.get("source", "unknown")
        chunk_index = chunk.metadata.get("chunk_index", "?")
        text = chunk.page_content.strip()

        formatted_parts.append(
            f"[Source: {source} | Chunk {chunk_index}]\n{text}"
        )

    return "\n\n".join(formatted_parts)


def is_unanswerable(answer: str) -> bool:
    """
    Check whether the LLM responded with the fallback "not found" message.

    We use a simple string check rather than asking the LLM to output a
    confidence score — simpler, more reliable, and easier to explain.

    Args:
        answer: The raw answer string from the LLM

    Returns:
        True if the answer indicates information was not found
    """
    fallback_phrase = "I could not find this information in the provided documents"
    return fallback_phrase.lower() in answer.lower()


def generate_answer(question: str, retrieved_chunks: list) -> dict:
    """
    Core function: build prompt from context + question, call LLM, return result.

    This is called by rag.py after ChromaDB has retrieved the relevant chunks.

    Args:
        question: The user's raw question string
        retrieved_chunks: List of Document objects retrieved from ChromaDB

    Returns:
        dict with keys:
            - answer (str): The LLM's response
            - confidence (str): "high", "medium", or "not_found"
            - sources (list): List of source dicts for citations
    """
    try:
        logger.info(f"Generating answer for question: '{question}'")
        logger.info(f"Using {len(retrieved_chunks)} retrieved chunks as context")

        # Step 1: Format retrieved chunks into a readable context string
        context = format_context(retrieved_chunks)

        # Step 2: Get the LLM
        llm = get_llm()

        # Step 3: Build the chain using LCEL (LangChain Expression Language)
        # The | operator pipes output of PROMPT into llm.
        # This is the modern replacement for the deprecated LLMChain.
        # PROMPT.format() fills in {context} and {question}, then llm() generates the answer.
        chain = PROMPT | llm

        # Step 4: Run the chain
        raw_answer = chain.invoke({"context": context, "question": question})
        answer = raw_answer.strip()

        logger.info(f"LLM response received ({len(answer)} chars)")

        # Step 5: Build the sources list for citations
        # Each source tells the API caller which document and chunk was used
        sources = []
        for chunk in retrieved_chunks:
            sources.append({
                "document": chunk.metadata.get("source", "unknown"),
                "chunk": chunk.page_content.strip()[:200] + "..."  # first 200 chars as preview
            })

        # Step 6: Determine confidence level
        # not_found: LLM explicitly said it couldn't find the answer
        # high: we retrieved chunks AND got a real answer
        # medium: fallback (shouldn't normally occur, but just in case)
        if is_unanswerable(answer):
            confidence = "not_found"
            sources = []  # no sources to cite if we couldn't answer
        elif retrieved_chunks:
            confidence = "high"
        else:
            confidence = "medium"

        return {
            "answer": answer,
            "confidence": confidence,
            "sources": sources
        }

    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        raise