import os
import json
from typing import List, Dict, Any, Optional
from loguru import logger

class FormulaDBService:
    """Manages queries and keyword searches against the formulas.json database."""

    def __init__(self):
        # Resolve absolute path to backend/app/data/formulas.json
        self.db_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "formulas.json"
        )
        self.formulas: List[Dict[str, Any]] = []
        self._load_db()

    def _load_db(self):
        """Loads formulas list from JSON file into memory."""
        if not os.path.exists(self.db_path):
            logger.error(f"Formulas database file not found at: {self.db_path}")
            # Try to fall back or keep empty list
            self.formulas = []
            return
            
        try:
            with open(self.db_path, "r", encoding="utf-8") as f:
                self.formulas = json.load(f)
            logger.info(f"Loaded {len(self.formulas)} formulas from JSON database.")
        except Exception as e:
            logger.error(f"Failed to parse formulas.json: {e}")
            self.formulas = []

    def list_formulas(self, subject: Optional[str] = None, keyword: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return formulas list filtered by subject or keyword."""
        results = self.formulas
        
        # 1. Filter by subject
        if subject:
            subj_lower = subject.lower().replace("_", " ")
            results = [
                f for f in results 
                if subj_lower in f.get("subject", "").lower().replace("_", " ")
            ]
            
        # 2. Filter by keyword (searches name, meaning, variables)
        if keyword:
            kw_lower = keyword.lower()
            filtered = []
            for f in results:
                name_match = kw_lower in f.get("name", "").lower()
                meaning_match = kw_lower in f.get("meaning", "").lower()
                var_match = any(kw_lower in str(k).lower() or kw_lower in str(v).lower() for k, v in f.get("variables", {}).items())
                
                if name_match or meaning_match or var_match:
                    filtered.append(f)
            results = filtered
            
        return results

    def get_formula(self, formula_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a specific formula by ID."""
        for f in self.formulas:
            if f.get("id") == formula_id:
                return f
        return None

formula_db = FormulaDBService()
