import os
import sys
import time
from dotenv import load_dotenv

# 1. Load environment variables from .env file
load_dotenv()

# 2. Resolve absolute paths to allow imports to work correctly
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from loguru import logger
from backend.app.ingestion.pdf_loader import PDFLoader
from backend.app.ingestion.chunker import Chunker
from backend.app.ingestion.metadata_extractor import MetadataExtractor
from backend.app.services.vector_store import vector_store_service
from backend.app.core.config import settings

def main():
    logger.info("Starting EngineeringPhysicsGPT CLI Ingestion Pipeline...")

    # Validate Gemini API Key configuration
    if not settings.GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY environment variable is not configured. Ingestion aborted.")
        sys.exit(1)

    # Initialize modular ingestion components
    loader = PDFLoader()
    chunker = Chunker(chunk_size=1000, chunk_overlap=200)
    extractor = MetadataExtractor()

    # Verify/create raw directory
    raw_dir = os.path.abspath(settings.RAW_DATA_DIRECTORY)
    if not os.path.exists(raw_dir):
        logger.warning(f"Raw data directory '{raw_dir}' does not exist. Creating it.")
        os.makedirs(raw_dir, exist_ok=True)

    logger.info(f"Scanning raw folder recursively for PDFs: {raw_dir}")
    
    pdf_files = []
    for root, _, files in os.walk(raw_dir):
        for file in files:
            if file.lower().endswith(".pdf"):
                pdf_files.append(os.path.join(root, file))

    if not pdf_files:
        logger.info("No PDF files found to ingest in data/raw.")
        return

    logger.info(f"Found {len(pdf_files)} PDF file(s) to process.")

    start_time = time.time()
    total_chunks_added = 0
    processed_count = 0

    for pdf_path in pdf_files:
        logger.info(f"Ingesting: {pdf_path}")
        try:
            # 1. Extract raw page texts
            pages = loader.load(pdf_path)
            if not pages:
                logger.warning(f"No text extracted from PDF: {pdf_path}. Skipping.")
                continue

            # 2. Chunk text
            chunks = chunker.split_pages(pages)
            if not chunks:
                logger.warning(f"No text chunks generated for PDF: {pdf_path}. Skipping.")
                continue

            # 3. Enrich chunk metadata with filename, page number, and subject folder
            for chunk in chunks:
                page_num = chunk.metadata.get("page", 1)
                enriched_meta = extractor.enrich_metadata(pdf_path, page_num)
                chunk.metadata.update(enriched_meta)

            # 4. Insert chunks to ChromaDB database
            logger.info(f"Uploading {len(chunks)} chunks to ChromaDB...")
            vector_store_service.add_documents(chunks)
            
            total_chunks_added += len(chunks)
            processed_count += 1
            subject = extractor.extract_subject(pdf_path)
            logger.info(f"Ingestion successful for '{os.path.basename(pdf_path)}' [Subject: {subject}]")

        except Exception as e:
            logger.error(f"Failed to ingest document '{pdf_path}': {e}")

    elapsed_time = time.time() - start_time
    logger.info("==================================================")
    logger.info("INGESTION EXECUTION COMPLETE")
    logger.info(f"Documents Ingested: {processed_count} / {len(pdf_files)}")
    logger.info(f"Total Database Chunks Added: {total_chunks_added}")
    logger.info(f"Time Taken: {elapsed_time:.2f} seconds")
    logger.info("==================================================")

if __name__ == "__main__":
    main()
