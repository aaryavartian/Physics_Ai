from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from loguru import logger

class Chunker:
    """Chunks cleaned text using LangChain's RecursiveCharacterTextSplitter."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Custom separators to ensure math/LaTeX formulas remain cohesive
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            add_start_index=True
        )

    def split_pages(self, pages: List[Dict[str, Any]]) -> List[Document]:
        """Split a list of page dicts into LangChain Document chunks."""
        logger.info(f"Splitting {len(pages)} pages into chunks...")
        documents = []
        for page in pages:
            text = page["text"]
            if not text:
                continue
                
            # Create a Document to split (maintaining baseline page metadata)
            temp_doc = Document(
                page_content=text,
                metadata={
                    "source": page["source"],
                    "page": page["page_number"],
                    "full_path": page["full_path"]
                }
            )
            
            # Split page text into chunks
            chunks = self.text_splitter.split_documents([temp_doc])
            documents.extend(chunks)
            
        logger.info(f"Split completed: created {len(documents)} chunks from {len(pages)} pages.")
        return documents
