from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.core.config import settings
from backend.app.core.logging import setup_logging
from backend.app.api.routes import router as api_router
from loguru import logger

# Initialize Logging
setup_logging()

# Initialize FastAPI application
app = FastAPI(
    title="Engineering Physics GPT API",
    description="A modular RAG system for querying physics textbook materials using LangChain, ChromaDB, and Gemini API.",
    version="1.0.0"
)

# Set up CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production as needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(api_router)

@app.on_event("startup")
def startup_event():
    logger.info("Initializing EngineeringPhysicsGPT API Backend Service...")
    if not settings.GEMINI_API_KEY:
        logger.error("WARNING: GEMINI_API_KEY is not configured. LLM and Embedding features will not work.")
    else:
        logger.info("GEMINI_API_KEY detected successfully.")

@app.get("/")
def read_root():
    return {
        "message": "Welcome to the EngineeringPhysicsGPT API",
        "docs_url": "/docs",
        "health_check": "/api/health",
        "status": "/api/status"
    }

if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting server on {settings.BACKEND_HOST}:{settings.BACKEND_PORT}")
    uvicorn.run(
        "backend.app.main:app",
        host=settings.BACKEND_HOST,
        port=settings.BACKEND_PORT,
        reload=True
    )
