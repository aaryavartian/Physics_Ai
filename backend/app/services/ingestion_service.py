import os
from typing import List
from langchain_core.documents import Document
from loguru import logger

# Import modular ingestion components
from backend.app.ingestion.pdf_loader import PDFLoader
from backend.app.ingestion.chunker import Chunker
from backend.app.ingestion.metadata_extractor import MetadataExtractor

class IngestionService:
    """Facade for the document ingestion pipeline, maintaining backwards compatibility."""

    def __init__(self):
        self.loader = PDFLoader()
        self.chunker = Chunker(chunk_size=1000, chunk_overlap=200)
        self.extractor = MetadataExtractor()

    def clean_text(self, text: str) -> str:
        """Compatibility wrapper for cleaning raw text."""
        return self.loader.clean_text(text)

    def process_pdf(self, file_path: str) -> List[Document]:
        """Extract pages from PDF, chunk them, enrich metadata, and return Document objects."""
        logger.info(f"IngestionService routing PDF file to modular pipeline: {file_path}")
        
        # 1. Load pages via PyMuPDF
        pages = self.loader.load(file_path)
        if not pages:
            logger.warning(f"No pages extracted from: {file_path}")
            return []

        # 2. Split pages into chunks
        chunks = self.chunker.split_pages(pages)

        # 3. Extract and enrich subject metadata
        for chunk in chunks:
            page_num = chunk.metadata.get("page", 1)
            enriched_meta = self.extractor.enrich_metadata(file_path, page_num)
            chunk.metadata.update(enriched_meta)

        return chunks

    def process_text_file(self, file_path: str) -> List[Document]:
        """Process plain text files (.txt, .md), chunking and enriching metadata."""
        logger.info(f"IngestionService processing text file: {file_path}")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        filename = os.path.basename(file_path)
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                raw_text = f.read()
                
            cleaned_text = self.loader.clean_text(raw_text)
            
            # Temporary document list for chunker compatibility
            temp_pages = [{
                "text": cleaned_text,
                "page_number": 1,
                "source": filename,
                "full_path": file_path
            }]
            
            chunks = self.chunker.split_pages(temp_pages)
            
            # Enrich metadata
            for chunk in chunks:
                page_num = chunk.metadata.get("page", 1)
                enriched_meta = self.extractor.enrich_metadata(file_path, page_num)
                chunk.metadata.update(enriched_meta)
                
            return chunks
        except Exception as e:
            logger.error(f"Error reading text file {file_path}: {e}")
            raise RuntimeError(f"Text file loading error: {str(e)}")

ingestion_service = IngestionService()
