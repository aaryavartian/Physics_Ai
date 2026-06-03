import os
import re
import fitz  # PyMuPDF
from loguru import logger
from typing import List, Dict, Any

class PDFLoader:
    """PDF document loader utilizing PyMuPDF (fitz) for text extraction."""

    def __init__(self):
        pass

    def clean_text(self, text: str) -> str:
        """Apply normalization and cleaning to the raw text while preserving equations/symbols."""
        if not text:
            return ""
            
        # 1. Standardize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        
        # 2. Remove non-printable control characters but keep tabs and newlines
        text = "".join(ch for ch in text if ch.isprintable() or ch in ["\n", "\t"])
        
        # 3. Clean up multiple spaces within lines
        text = re.sub(r"[ \t]+", " ", text)
        
        # 4. Remove triple or more consecutive newlines (reduce to double newlines)
        text = re.sub(r"\n{3,}", "\n\n", text)
        
        # 5. Clean up leading/trailing white space for each line
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)
        
        return text.strip()

    def load(self, file_path: str) -> List[Dict[str, Any]]:
        """Load PDF file and return clean text page by page.

        Each page is represented as a dictionary:
        {
            "text": str,
            "page_number": int,
            "source": str,
            "full_path": str
        }
        """
        logger.info(f"Extracting text from PDF: {file_path}")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        pages = []
        try:
            doc = fitz.open(file_path)
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                raw_text = page.get_text("text")
                cleaned_text = self.clean_text(raw_text)
                
                # Only keep page if it contains text
                if cleaned_text:
                    pages.append({
                        "text": cleaned_text,
                        "page_number": page_num + 1,  # 1-indexed for physics reference
                        "source": os.path.basename(file_path),
                        "full_path": file_path
                    })
            logger.info(f"Successfully extracted {len(pages)} pages from {file_path}")
            return pages
        except Exception as e:
            logger.error(f"Error loading PDF {file_path} via PyMuPDF: {e}")
            raise RuntimeError(f"PyMuPDF loading error: {str(e)}")
