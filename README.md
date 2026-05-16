# Healthcare AI Assistant

A RAG-based AI assistant that answers patient questions from a healthcare knowledge base. Built with LangChain, ChromaDB, Ollama (LLaMA3), and FastAPI.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup and Installation](#setup-and-installation)
- [Running the Application](#running-the-application)
- [API Endpoints](#api-endpoints)
- [Logging and Observability](#logging-and-observability)
- [Frontend](#frontend)
- [Demo Video](#demo-video)
- [Sample Questions and Responses](#sample-questions-and-responses)
- [Prompt Engineering Strategy](#prompt-engineering-strategy)
- [Agentic Workflow](#agentic-workflow)
- [Dataset](#dataset)
- [Limitations and Future Improvements](#limitations-and-future-improvements)

---

## Overview

Healthcare organisations need AI assistants that can answer questions from internal clinical, operational, and compliance documents — without hallucinating information that isn't there.

This prototype demonstrates:
- A full **RAG pipeline** (ingest → embed → retrieve → generate)
- A **local LLM** via Ollama (LLaMA3) — no API keys, no data leaving the machine
- A **basic agentic router** that directs questions to the right tool
- Graceful **"not found" handling** — no hallucination when the answer isn't in the documents
- Source **citations** with every answer
- A clean **FastAPI** backend with auto-generated docs
- Structured logging across API, retrieval, routing, and LLM layers

---

## Architecture

```
            User Question
                │
                ▼
┌─────────────────────────────────────┐
│           agent.py (Router)         │
│                                     │
│  ┌──────────┐  ┌─────────────────┐  │
│  │Emergency │  │  Appointment    │  │
│  │ Handler  │  │  Mock Tool      │  │
│  └──────────┘  └─────────────────┘  │
│         ┌──────────────┐            │
│         │  RAG Pipeline│            │
│         └──────────────┘            │
└─────────────────────────────────────┘
               │
    ┌──────────▼──────────┐
    │     rag.py          │
    │  Semantic Search    │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │   embeddings.py     │
    │  ChromaDB Vector    │
    │  Store (top-k=4)    │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │      llm.py         │
    │  Ollama LLaMA3      │
    │  Grounded Answer    │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │  Structured Response│
    │  answer + sources   │
    │  + confidence       │
    └─────────────────────┘
```

**RAG Flow:**
1. Documents are loaded from `/data`, split into 500-character overlapping chunks, embedded using `all-MiniLM-L6-v2`, and stored in ChromaDB
2. When a question arrives, it is embedded using the same model
3. ChromaDB performs cosine similarity search and returns the top 4 most relevant chunks
4. The chunks are injected into a structured prompt as context
5. LLaMA3 (via Ollama) generates a grounded answer using only that context
6. The answer is returned with source citations and a confidence level

---

## Tech Stack

| Component | Technology | Reason |
|---|---|---|
| LLM | LLaMA3 via Ollama | Local, no API key, GPU accelerated, bonus points |
| Embedding Model | `all-MiniLM-L6-v2` (HuggingFace) | Small, fast, local, strong semantic similarity |
| Vector Database | ChromaDB | File-based, zero infrastructure, simple API |
| Orchestration | LangChain | Clean RAG pipeline, well-documented |
| API Framework | FastAPI | Auto docs, Pydantic validation, async support |
| Deployment | Docker + Docker Compose | Reproducible, containerised, assignment requirement |

---

## Project Structure

```
healthcare-ai-assistant/
├── app/
│   ├── __init__.py          # Makes app/ a Python package
│   ├── main.py              # FastAPI app — all three endpoints
│   ├── rag.py               # RAG pipeline — retrieval + generation
│   ├── embeddings.py        # Document loading, chunking, ChromaDB storage
│   ├── llm.py               # Ollama LLM integration and prompt construction
│   ├── agent.py             # Intent router — emergency / appointment / RAG
│   └── config.py            # All settings loaded from .env
├── data/
│   ├── discharge_instructions.txt
│   ├── appointment_policy.txt
│   ├── hipaa_guidelines.txt
│   ├── medication_refill_policy.txt
│   ├── telehealth_guidelines.txt
│   └── insurance_faq.txt
├── tests/
│   ├── Screenshot_2026-05-15_172117.png   # not_found response test
│   └── Screenshot_2026-05-15_172308.png   # appointment routing test
├── vector_store/            # ChromaDB index (auto-created on /ingest)
├── frontend.py              # Streamlit chat interface
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env
├── .dockerignore
└── README.md
```

---

## Setup and Installation

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- [Docker Desktop](https://www.docker.com/products/docker-desktop) (for containerised run)
- LLaMA3 model pulled: `ollama pull llama3`

### Option A — Run Locally (Recommended)

You need three terminals running simultaneously.

**Terminal 1 — Start Ollama**
```bash
ollama serve
```

**Terminal 2 — Start the API**
```bash
# Activate virtual environment
Virtual\Scripts\activate        # Windows
source Virtual/bin/activate     # Mac/Linux

uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 3 — Start the Frontend**
```bash
streamlit run frontend.py
```

**Then ingest documents (first time only):**

Either click "Ingest Documents" in the Streamlit sidebar, or run:
```bash
Invoke-WebRequest -Method POST -Uri http://localhost:8000/ingest | Select-Object -ExpandProperty Content
```

| Interface | URL |
|---|---|
| Streamlit Chat UI | http://localhost:8501 |
| Swagger API Docs | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

---

### Option B — Run with Docker Compose

**1. Make sure Docker Desktop is running and Ollama models are downloaded**

```bash
ollama pull llama3
```

**2. Update the Ollama models volume path in `docker-compose.yml`**

Find this line and update it to match where Ollama stores models on your machine:
```yaml
- M:\ollama\models:/root/.ollama/models   # Windows default
# or
- ~/.ollama/models:/root/.ollama/models   # Mac/Linux default
```

**3. Build and start all containers**
```bash
docker-compose up --build
```

**4. Ingest documents (in a new terminal)**
```bash
# Windows PowerShell
Invoke-WebRequest -Method POST -Uri http://localhost:8000/ingest | Select-Object -ExpandProperty Content

# Mac/Linux
curl -X POST http://localhost:8000/ingest
```

**5. Open interactive docs**

Navigate to `http://localhost:8000/docs`

---

### Option C — Run with Docker + Streamlit

**1. Make sure Docker Desktop is running**

Open Docker Desktop and wait for "Engine running" in the bottom left.

**2. Start the containers**
```bash
docker-compose up --build
```

**3. Ingest documents (in a new terminal)**
```bash
# Windows PowerShell
Invoke-WebRequest -Method POST -Uri http://localhost:8000/ingest | Select-Object -ExpandProperty Content

# Mac/Linux
curl -X POST http://localhost:8000/ingest
```

**4. Start the Streamlit frontend (in a new terminal)**
```bash
Virtual\Scripts\activate        # Windows
source Virtual/bin/activate     # Mac/Linux

streamlit run frontend.py
```

| Interface | URL |
|---|---|
| Streamlit Chat UI | http://localhost:8501 |
| Swagger API Docs | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

> Note: Streamlit runs on your host machine and connects to the FastAPI container via `localhost:8000`. The containers handle the API and LLM; Streamlit is the only component that runs outside Docker.

---

## API Endpoints

### `GET /health`
Confirm the service is running.

**Response:**
```json
{
  "status": "ok",
  "timestamp": "2026-05-15T09:36:18.835873Z",
  "model": "llama3",
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"
}
```

---

### `POST /ingest`
Load all documents from `/data`, chunk them, generate embeddings, and store in ChromaDB. Must be called once before `/ask`.

**Response:**
```json
{
  "status": "success",
  "documents_loaded": 6,
  "chunks_created": 97,
  "vector_store": "./vector_store",
  "message": "Successfully ingested 6 documents into 97 chunks."
}
```

---

### `POST /ask`
Answer a healthcare question using the RAG pipeline.

**Request:**
```json
{
  "question": "Can a patient request a medication refill through telehealth?"
}
```

**Response:**
```json
{
  "answer": "Yes, patients can request medication refills through telehealth. Refill requests may be reviewed and approved during a telehealth visit for medications that do not require an in-person physical examination. Physicians may also issue prescriptions electronically during the session.",
  "sources": [
    {
      "document": "medication_refill_policy.txt",
      "chunk": "Refill requests may be reviewed and approved during a telehealth visit. Applicable for medications that do not require an in-person physical examination..."
    },
    {
      "document": "telehealth_guidelines.txt",
      "chunk": "Physicians may issue prescriptions during a telehealth consultation for eligible medications. Prescriptions will be sent electronically..."
    }
  ],
  "confidence": "high",
  "intent": "knowledge"
}
```

---

## Logging and Observability
The application includes structured logging across the API, RAG pipeline, vector retrieval, agent routing, and LLM inference layers to improve debugging, monitoring, and transparency during development and evaluation.

### Logging Events
The system logs:
- API requests and endpoint usage
- Intent routing decisions
- Vector database retrieval operations
- Retrieved document chunks
- Ollama model connections and inference lifecycle
- Response confidence classification
- Docker container activity
- Error conditions and failures

### Example Log Entry
```json
2026-05-15 11:52:59,526 | INFO | app.main | POST /ask called with question: 'Can I book a cardiology appointment for Monday?'

2026-05-15 11:52:59,526 | INFO | app.agent | Intent detected: APPOINTMENT

2026-05-15 11:49:42,248 | INFO | app.rag | Searching vector store for: 'How do I fix a flat tire?' (top_k=4)

2026-05-15 11:49:42,293 | INFO | app.rag | Retrieved 4 chunks

2026-05-15 11:49:42,293 | INFO | app.llm | Connecting to Ollama: model=llama3, url=http://ollama:11434

2026-05-15 11:50:32,464 | INFO | app.rag | Answer generated. Confidence: not_found
```

### Why Logging Matters

Logging improves:

- Debugging during development
- Transparency of retrieval and generation
- Observability of RAG behavior
- API monitoring
- Production readiness
- Faster troubleshooting during live demos

---

## Sample Questions and Responses

### 1. RAG — Question answerable from documents
**Question:** `"Can a patient request a medication refill through telehealth?"`
**Intent:** `knowledge` | **Confidence:** `high`
**Result:** Answer grounded in `medication_refill_policy.txt` and `telehealth_guidelines.txt` with citations.

---

### 2. Agentic routing — Appointment booking
**Question:** `"Can I book a cardiology appointment for Monday?"`
**Intent:** `appointment` | **Confidence:** `high`
**Result:** Routed to mock scheduling tool. Returns available slots. No documents cited.

![Appointment routing test](tests/rag_test.png)

---

### 3. Graceful fallback — Out of scope question
**Question:** `"How do I fix a flat tire?"`
**Intent:** `knowledge` | **Confidence:** `not_found`
**Result:** `"I could not find this information in the provided documents."` No hallucination.

![Not found response test](tests/halucination_test.png)

---

### 4. Emergency detection
**Question:** `"I am having chest pain and can't breathe"`
**Intent:** `emergency` | **Confidence:** `high`
**Result:** Immediate hardcoded safety response directing to emergency services. LLM not invoked.

---

### 5. Privacy / HIPAA question
**Question:** `"What are my rights regarding my health information?"`
**Intent:** `knowledge` | **Confidence:** `high`
**Result:** Answer grounded in `hipaa_guidelines.txt` covering access, amendment, and complaint rights.

---

## Prompt Engineering Strategy

The system prompt is defined in `app/llm.py`. It follows a structured approach:

```
You are a professional healthcare assistant at a hospital.
Your job is to answer patient questions accurately and clearly based solely on the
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

ANSWER:
```

**Key design decisions:**

- **Persona first** — establishes the assistant as a professional healthcare role, not a general chatbot
- **Exact fallback phrase** — the "I could not find..." phrase is hardcoded so `is_unanswerable()` can detect it reliably with a string check
- **No outside knowledge** — prevents the LLM from mixing training data with document content
- **No medical diagnosis** — safety guardrail for a healthcare context
- **`temperature=0.0`** — fully deterministic output, no creative guessing for a factual assistant

---

## Agentic Workflow

The agent (`app/agent.py`) uses keyword-based intent detection to route questions:

```
Question
   │
   ├── Emergency keywords detected?  → Immediate safety response (no LLM)
   │
   ├── Appointment keywords detected? → check_available_slots() mock tool
   │
   └── Default                        → RAG pipeline
```

**Intent categories:**
- `emergency` — triggered by: "chest pain", "can't breathe", "heart attack", "stroke", etc.
- `appointment` — triggered by: "book", "schedule", "appointment", "available slots", etc.
- `knowledge` — everything else

**Why keyword matching over an LLM classifier?**
For three intents, keyword matching is faster, cheaper, fully predictable, and easier to debug. An LLM classifier would add latency and an extra API call for no meaningful benefit at this scale. In production with many intents, an embedding-based or fine-tuned classifier would be appropriate.

---

## Dataset

All documents are **synthetic** — created specifically for this project. No real patient data or PHI is used.

| File | Content |
|---|---|
| `discharge_instructions.txt` | Post-hospitalisation instructions — medications, activity, wound care, emergency signs |
| `appointment_policy.txt` | Scheduling policy — departments, wait times, new/returning patients, cancellations |
| `hipaa_guidelines.txt` | Patient privacy rights — PHI definition, consent, data security, patient rights |
| `medication_refill_policy.txt` | Refill procedures — eligible medications, telehealth refills, controlled substances |
| `telehealth_guidelines.txt` | Telehealth guidelines — eligible conditions, preparation, prescriptions, privacy |
| `insurance_faq.txt` | Insurance FAQ — eligibility, pre-authorisation, billing, cashless hospitalisation |

Documents were designed to cover the core scenarios in the assignment and to have deliberate cross-document relationships (e.g. telehealth refills are covered in both `telehealth_guidelines.txt` and `medication_refill_policy.txt`) to test multi-document retrieval.

---

## Frontend

A Streamlit-based chat interface is included for interactive demos.

**Run the frontend:**
```bash
streamlit run frontend.py
```

Opens at `http://localhost:8501`. Make sure the FastAPI backend is already running before starting the frontend.

**Features:**
- Chat interface with conversation history
- One-click sample questions in the sidebar
- Source citations expandable under each answer
- Intent and confidence displayed per response
- Ingest Documents and API health check buttons in the sidebar

---

## Demo Video

A screen recording walkthrough of the application is available here:

[Watch Demo Video](https://youtu.be/Th0aVWRgfUo)

The video covers:
- Starting the API and Streamlit frontend
- Ingesting the healthcare documents
- RAG answer with source citations
- Appointment booking via the agent tool
- Graceful not-found response for out-of-scope questions

---

## Limitations and Future Improvements

### Current Limitations

- **Keyword-based intent router** — a question phrased unusually might be misrouted. An embedding-based classifier would be more robust.
- **No conversation history** — each question is answered independently. There is no multi-turn memory.
- **CPU-based embeddings** — the HuggingFace embedding model runs on CPU. Fine for small datasets; would need GPU acceleration for large-scale ingestion.
- **Mock appointment tool** — does not connect to a real scheduling system.
- **No authentication** — the API has no auth layer. In production, all endpoints would require authentication.
- **Single collection in ChromaDB** — all documents share one collection. A production system would separate collections by document type or department.

### Future Improvements

- **Conversation memory** — add LangChain `ConversationBufferMemory` to support follow-up questions
- **Re-ranking** — add a cross-encoder re-ranker after retrieval to improve chunk relevance
- **Streaming responses** — stream LLM output token-by-token for better UX
- **Real tool integrations** — connect appointment tool to a real scheduling API
- **PHI detection** — add a PII/PHI scanner on incoming questions to flag sensitive input
- **Evaluation pipeline** — use `RAGAs` or `DeepEval` to measure answer faithfulness and relevance automatically
- **Fine-tuned embedding model** — fine-tune `all-MiniLM-L6-v2` on medical terminology for better retrieval on clinical language
- **Role-based access control** — different document collections for different user roles (patient vs. clinician)

---

## Author
**Shubham Pandey**
AI/ML Developer | Python | RAG Systems | Generative AI

GitHub: [https://github.com/Shubhampandey1git](https://github.com/Shubhampandey1git)

LinkedIn: [https://www.linkedin.com/in/shubham-pandey-6a65a524a/](https://www.linkedin.com/in/shubham-pandey-6a65a524a/)

Email: [shubhamppandey1084@gmail.com](mailto:shubhamppandey1084@gmail.com)