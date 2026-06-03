import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from backend.app.ingestion.pdf_loader import PDFLoader
from backend.app.ingestion.chunker import Chunker
from backend.app.ingestion.metadata_extractor import MetadataExtractor

# ================= TESTS FOR PDFLoader =================

def test_pdf_loader_clean_text():
    loader = PDFLoader()
    
    # 1. Clean line endings
    assert loader.clean_text("Hello\r\nWorld") == "Hello\nWorld"
    
    # 2. Keep printable characters and clean non-printables
    assert loader.clean_text("Hello\x00\x08 World") == "Hello World"
    
    # 3. Clean spaces
    assert loader.clean_text("Hello    World") == "Hello World"
    
    # 4. Collapse triple newlines
    assert loader.clean_text("Hello\n\n\n\nWorld") == "Hello\n\nWorld"
    
    # 5. Clean up surrounding line spaces
    assert loader.clean_text("  Line 1  \n  Line 2  ") == "Line 1\nLine 2"

@patch("fitz.open")
def test_pdf_loader_load(mock_fitz_open):
    # Setup PyMuPDF mock
    mock_doc = MagicMock()
    mock_page = MagicMock()
    mock_page.get_text.return_value = "  Extracted Text from PDF Page 1  "
    mock_doc.__len__.return_value = 1
    mock_doc.load_page.return_value = mock_page
    mock_fitz_open.return_value = mock_doc
    
    loader = PDFLoader()
    with patch("os.path.exists", return_value=True):
        pages = loader.load("data/raw/quantum_mechanics/test.pdf")
        
    assert len(pages) == 1
    assert pages[0]["text"] == "Extracted Text from PDF Page 1"
    assert pages[0]["page_number"] == 1
    assert pages[0]["source"] == "test.pdf"


# ================= TESTS FOR Chunker =================

def test_chunker_split_pages():
    chunker = Chunker(chunk_size=50, chunk_overlap=10)
    
    mock_pages = [
        {
            "text": "This is a long sentence that should be split into smaller blocks because the chunk size is set to fifty.",
            "page_number": 1,
            "source": "physics_notes.pdf",
            "full_path": "/data/physics_notes.pdf"
        }
    ]
    
    chunks = chunker.split_pages(mock_pages)
    assert len(chunks) > 1
    assert all(isinstance(chunk, Document) for chunk in chunks)
    # Check that metadata is carried over
    assert chunks[0].metadata["source"] == "physics_notes.pdf"
    assert chunks[0].metadata["page"] == 1


# ================= TESTS FOR MetadataExtractor =================

def test_metadata_extractor_subjects():
    extractor = MetadataExtractor()
    
    # 1. Test standard subject extraction
    assert extractor.extract_subject("/data/raw/quantum_mechanics/intro.pdf") == "Quantum Mechanics"
    assert extractor.extract_subject("C:\\workspace\\data\\solid_state\\notes.pdf") == "Solid State"
    assert extractor.extract_subject("/data/pyqs/2025_exam.pdf") == "Pyqs"
    
    # 2. Test fallback to parent folder name
    assert extractor.extract_subject("/data/raw/thermodynamics/laws.pdf") == "Thermodynamics"
    
    # 3. Test fallback to general if no subject directory found
    assert extractor.extract_subject("/data/raw/chapter1.pdf") == "General"

def test_metadata_extractor_enrich():
    extractor = MetadataExtractor()
    
    meta = extractor.enrich_metadata("/data/raw/solid_state/notes.pdf", 5)
    assert meta["source"] == "notes.pdf"
    assert meta["page"] == 5
    assert meta["subject"] == "Solid State"
