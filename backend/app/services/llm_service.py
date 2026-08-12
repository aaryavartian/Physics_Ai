from typing import Optional
from langchain_groq import ChatGroq
from backend.app.core.config import settings
from loguru import logger

class LLMService:
    def __init__(self):
        self.api_key = settings.GROQ_API_KEY
        if not self.api_key:
            logger.warning("GROQ_API_KEY is not set. Groq calls will fail.")

    def get_llm(self, model_name: Optional[str] = None) -> ChatGroq:
        """Instantiate a ChatGroq model using LangChain."""
        model = model_name or settings.GENERATIVE_MODEL
        if model and model.startswith("gemini"):
            model = "llama-3.3-70b-versatile"
            
        logger.info(f"Initializing Groq LLM: {model}")
        
        # Ensure we have the api key
        api_key = self.api_key or settings.GROQ_API_KEY
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Please set it in your environment or .env file.")

        return ChatGroq(
            model=model,
            groq_api_key=api_key,
            temperature=0.2,
        )

llm_service = LLMService()
