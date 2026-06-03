# EngineeringPhysicsGPT

A production-ready Retrieval-Augmented Generation (RAG) system for Engineering Physics, built using FastAPI, Streamlit, LangChain, ChromaDB, and Google Gemini API.

## Features
- **FastAPI Backend**: Exposes clean, structured RESTful API endpoints for querying and document ingestion.
- **Streamlit Frontend**: A modern, interactive, and beautifully styled chat interface for asking complex physics questions, with automatic references and expandable document citations.
- **ChromaDB**: High-performance local vector database storing embeddings of research documents.
- **LangChain**: Orchestrates document loading, chunking, and similarity-based retrieval.
- **Gemini API**: Synthesizes structured, accurate physics answers using the `gemini-1.5-flash` model.

---

## Folder Structure
```
EngineeringPhysicsGPT/
├── .env.example
├── .gitignore
├── requirements.txt
├── docker-compose.yml
├── Dockerfile.backend
├── Dockerfile.frontend
├── data/
│   ├── raw/                 # Uploaded files
│   └── chromadb/            # ChromaDB database
├── backend/
│   └── app/
│       ├── main.py          # FastAPI Entrypoint
│       ├── api/             # Routes
│       ├── core/            # Configs & Settings
│       ├── models/          # Schemas
│       └── services/        # Business Logic (RAG, Vector DB, LLM)
└── frontend/
    ├── app.py               # Streamlit UI
    ├── api_client.py        # Streamlit-Backend client
    └── style.css            # Custom CSS
```

---

## Local Setup (Direct Python)

### 1. Prerequisites
- Python 3.10 or 3.11
- A Google Gemini API Key (get one from Google AI Studio)

### 2. Configure Environment
Copy `.env.example` to `.env` and fill in your Gemini API key:
```bash
cp .env.example .env
```

### 3. Installation
Create a virtual environment and install the dependencies:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Run Backend
Start the FastAPI server:
```bash
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
API Documentation will be available at `http://127.0.0.1:8000/docs`.

### 5. Run Frontend
Open a new terminal session, activate the virtual environment, and start Streamlit:
```bash
streamlit run frontend/app.py
```
The interface will open automatically in your browser at `http://localhost:8501`.

---

## Docker Compose Setup

Simply run:
```bash
docker-compose up --build
```
This boots:
- The FastAPI Backend on `http://localhost:8000`
- The Streamlit Frontend on `http://localhost:8501`

*(Make sure you have created `.env` at the root directory before running the docker command).*
