import os
from typing import Dict, Any
from loguru import logger

class MetadataExtractor:
    """Extracts metadata from ingested physics documents, including subject mapping from paths."""

    def __init__(self):
        # List of predefined physics sub-disciplines
        self.known_subjects = [
            "quantum_mechanics",
            "statistical_mechanics",
            "solid_state",
            "nuclear_physics",
            "electronics",
            "mathematical_physics",
            "pyqs"
        ]

    def extract_subject(self, file_path: str) -> str:
        """Determines the subject of the document based on its folder hierarchy."""
        normalized_path = file_path.replace("\\", "/").lower()
        
        # Check if absolute path contains any of the known subject folders
        for subject in self.known_subjects:
            if f"/{subject}/" in normalized_path or f"/{subject}" in normalized_path:
                return subject.replace("_", " ").title()

        # Fallback to the immediate parent directory if not a predefined subject
        parent_dir = os.path.basename(os.path.dirname(file_path))
        if parent_dir and parent_dir not in ["raw", "data", "EP_GPT", "ep_gpt", ""]:
            return parent_dir.replace("_", " ").title()

        return "General"

    def enrich_metadata(self, file_path: str, page_number: int) -> Dict[str, Any]:
        """Generate metadata dictionary containing source, page, and subject."""
        source_name = os.path.basename(file_path)
        subject = self.extract_subject(file_path)
        
        metadata = {
            "source": source_name,
            "page": page_number,
            "subject": subject
        }
        return metadata
