from typing import Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from backend.app.core.config import settings
from loguru import logger

class LLMService:
    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        if not self.api_key:
            logger.warning("GEMINI_API_KEY is not set. Gemini calls will fail.")

    def get_llm(self, model_name: Optional[str] = None) -> ChatGoogleGenerativeAI:
        """Instantiate a ChatGoogleGenerativeAI model using LangChain."""
        model = model_name or settings.GENERATIVE_MODEL
        logger.info(f"Initializing Gemini LLM: {model}")
        
        # Ensure we have the api key
        api_key = self.api_key or settings.GEMINI_API_KEY
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Please set it in your environment or .env file.")

        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0.2,
            max_output_tokens=2048,
        )

llm_service = LLMService()
