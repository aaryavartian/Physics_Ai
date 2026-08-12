from altair.utils import Optional
import os
from typing import List, Dict, Any
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from backend.app.core.config import settings
from loguru import logger

class VectorStoreService:
    def __init__(self):
        # Create directories if they do not exist
        os.makedirs(settings.CHROMA_PERSIST_DIRECTORY, exist_ok=True)
        os.makedirs(settings.RAW_DATA_DIRECTORY, exist_ok=True)
        
        self._vector_store = None

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Instantiate local HuggingFaceEmbeddings."""
        logger.info(f"Loading local HuggingFace embeddings: {settings.EMBEDDING_MODEL}")
        return HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"}
        )

    @property
    def vector_store(self) -> Chroma:
        """Lazy-loaded Chroma vector store."""
        if self._vector_store is None:
            logger.info(f"Connecting to ChromaDB at {settings.CHROMA_PERSIST_DIRECTORY}")
            self._vector_store = Chroma(
                collection_name="engineering_physics_docs_hf",
                embedding_function=self.embeddings,
                persist_directory=settings.CHROMA_PERSIST_DIRECTORY
            )
        return self._vector_store

    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add LangChain documents to Chroma DB and return list of IDs."""
        logger.info(f"Adding {len(documents)} document chunks to ChromaDB.")
        ids = self.vector_store.add_documents(documents)
        logger.info(f"Successfully ingested and indexed {len(documents)} chunks.")
        return ids

    def similarity_search(self, query: str, k: int = 4, filter: Optional[Dict[str, Any]] = None) -> List[Document]:
        """Perform semantic search for query with optional metadata filter."""
        logger.info(f"Performing similarity search for: '{query}' (k={k}, filter={filter})")
        results = self.vector_store.similarity_search(query, k=k, filter=filter)
        logger.info(f"Retrieved {len(results)} chunks from ChromaDB.")
        return results

    def get_status(self) -> Dict[str, Any]:
        """Retrieve count of vectors and list of unique source filenames."""
        try:
            # We only request metadatas to avoid fetching huge chunk text or embeddings
            data = self.vector_store.get(include=["metadatas"])
            metadatas = data.get("metadatas", [])
            
            unique_sources = set()
            for meta in metadatas:
                if meta and "source" in meta:
                    unique_sources.add(os.path.basename(str(meta["source"])))
            
            return {
                "document_count": len(metadatas),
                "documents": sorted(list(unique_sources))
            }
        except Exception as e:
            logger.error(f"Error fetching Chroma database status: {e}")
            return {
                "document_count": 0,
                "documents": []
            }

vector_store_service = VectorStoreService()
