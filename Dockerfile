# Dockerfile
# ---------
# A Dockerfile is a recipe for building a container image.
# Each line is a "layer" — Docker caches layers, so unchanged lines
# don't get rebuilt. Order matters: put things that change least at the top.

# --- Base Image ---
# We start from an official Python 3.11 image on Debian Slim.
# "Slim" means it's a minimal Debian Linux with just Python — no bloat.
# This gives us a consistent, reproducible Linux environment regardless
# of whether the host machine is Windows, Mac, or Linux.
FROM python:3.11-slim

# --- Metadata ---
LABEL maintainer="Healthcare AI Assistant"
LABEL description="RAG-based healthcare Q&A assistant using LangChain, ChromaDB, and Ollama"

# --- Environment Variables ---
# PYTHONDONTWRITEBYTECODE: stops Python from writing .pyc cache files (not needed in containers)
# PYTHONUNBUFFERED: forces Python to print logs immediately instead of buffering them.
#                   Critical for seeing logs in real time in Docker.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# --- Working Directory ---
# All subsequent commands run from /app inside the container.
# This is the root of our project inside the container filesystem.
WORKDIR /app

# --- System Dependencies ---
# Install OS-level packages needed before Python packages.
# --no-install-recommends: keeps image size small by skipping optional extras.
# rm -rf /var/lib/apt/lists/*: cleans up apt cache after install to reduce image size.
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# --- Python Dependencies ---
# Copy requirements.txt FIRST, before copying the rest of the code.
# Why? Docker layer caching. If requirements.txt hasn't changed,
# Docker reuses the cached pip install layer — much faster rebuilds.
# If you copied all code first, any code change would invalidate the pip cache.
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --- Application Code ---
# Now copy the rest of the project into the container.
# .dockerignore controls what gets excluded (like Virtual/, __pycache__, etc.)
COPY . .

# --- Data and Vector Store Directories ---
# Create the directories the app expects to exist.
# vector_store/ will be populated when /ingest is called.
RUN mkdir -p /app/data /app/vector_store

# --- Port ---
# Tell Docker this container listens on port 8000.
# This is documentation — the actual port binding happens in docker-compose.yml.
EXPOSE 8000

# --- Startup Command ---
# This runs when the container starts.
# uvicorn: the ASGI server that runs FastAPI.
# app.main:app — the FastAPI app object inside app/main.py.
# --host 0.0.0.0: listen on all interfaces inside the container
#                 (not just localhost, which would be unreachable from outside).
# --port 8000: match the EXPOSE above.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]