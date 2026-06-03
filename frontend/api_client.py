import os
from typing import List, Dict, Any, Optional, Tuple
import requests

class APIClient:
    def __init__(self):
        # Default to localhost if running outside container, or docker service name if set
        self.base_url = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

    def get_status(self) -> Tuple[bool, Dict[str, Any]]:
        """Fetch system configuration, document count, and list of files from backend."""
        try:
            response = requests.get(f"{self.base_url}/api/status", timeout=5)
            if response.status_code == 200:
                return True, response.json()
            return False, {"detail": f"Backend returned status code {response.status_code}"}
        except requests.exceptions.RequestException as e:
            return False, {"detail": f"Could not connect to backend at {self.base_url}: {e}"}

    def chat_query(self, query: str, model_name: Optional[str] = None, subject: Optional[str] = None) -> Tuple[bool, Dict[str, Any]]:
        """Submit query to backend and retrieve answer with citations, supporting subject filter."""
        try:
            payload = {
                "query": query,
                "model_name": model_name,
                "subject": subject
            }
            response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=30)
            if response.status_code == 200:
                return True, response.json()
            else:
                detail = response.json().get("detail", "Unknown server error")
                return False, {"detail": detail}
        except requests.exceptions.RequestException as e:
            return False, {"detail": f"Network error connecting to backend: {e}"}

    def upload_documents(self, files: List[Tuple[str, bytes]], subject: Optional[str] = None) -> Tuple[bool, Dict[str, Any]]:
        """Upload multiple files to backend for ingestion under a specific subject."""
        try:
            multipart_files = []
            for filename, file_bytes in files:
                multipart_files.append(
                    ("files", (filename, file_bytes, "application/octet-stream"))
                )
            
            url = f"{self.base_url}/api/ingest"
            if subject:
                url += f"?subject={requests.utils.quote(subject)}"
                
            response = requests.post(
                url,
                files=multipart_files,
                timeout=60
            )
            if response.status_code == 200:
                return True, response.json()
            else:
                detail = response.json().get("detail", "Error during ingestion")
                return False, {"detail": detail}
        except requests.exceptions.RequestException as e:
            return False, {"detail": f"Network error during document upload: {e}"}

    def list_formulas(self, subject: Optional[str] = None, keyword: Optional[str] = None) -> Tuple[bool, List[Dict[str, Any]]]:
        """Fetch list of formulas from backend, with optional filtering."""
        try:
            params = {}
            if subject:
                params["subject"] = subject
            if keyword:
                params["keyword"] = keyword
                
            response = requests.get(f"{self.base_url}/api/physics/formulas", params=params, timeout=5)
            if response.status_code == 200:
                return True, response.json()
            return False, []
        except requests.exceptions.RequestException:
            return False, []

    def solve_formula(self, formula_id: str, known_variables: Dict[str, float]) -> Tuple[bool, Dict[str, Any]]:
        """Submit math variables to sympy solver backend."""
        try:
            payload = {"formula_id": formula_id, "known_variables": known_variables}
            response = requests.post(f"{self.base_url}/api/physics/solve", json=payload, timeout=10)
            if response.status_code == 200:
                return True, response.json()
            return False, {"detail": response.json().get("detail", "Error solving equation")}
        except requests.exceptions.RequestException as e:
            return False, {"detail": str(e)}

    def convert_unit(self, value: float, category: str, conversion_type: str) -> Tuple[bool, Dict[str, Any]]:
        """Submit unit conversion details to backend."""
        try:
            payload = {"value": value, "category": category, "conversion_type": conversion_type}
            response = requests.post(f"{self.base_url}/api/physics/convert", json=payload, timeout=5)
            if response.status_code == 200:
                return True, response.json()
            return False, {"detail": response.json().get("detail", "Error converting units")}
        except requests.exceptions.RequestException as e:
            return False, {"detail": str(e)}

    def generate_quiz(self, num_questions: int, topic: Optional[str] = None) -> Tuple[bool, Dict[str, Any]]:
        """Request custom quiz generation from backend."""
        try:
            payload = {"num_questions": num_questions, "topic": topic}
            response = requests.post(f"{self.base_url}/api/physics/quiz", json=payload, timeout=30)
            if response.status_code == 200:
                return True, response.json()
            return False, {"detail": response.json().get("detail", "Error generating quiz")}
        except requests.exceptions.RequestException as e:
            return False, {"detail": str(e)}

    def derive_formula(self, formula_name: str) -> Tuple[bool, Dict[str, Any]]:
        """Request step-by-step mathematical physics derivation from backend."""
        try:
            payload = {"formula_name": formula_name}
            response = requests.post(f"{self.base_url}/api/physics/derive", json=payload, timeout=40)
            if response.status_code == 200:
                return True, response.json()
            return False, {"detail": response.json().get("detail", "Error deriving formula")}
        except requests.exceptions.RequestException as e:
            return False, {"detail": str(e)}

    def evaluate_distribution(self, distribution_type: str, params: Dict[str, float], num_points: int = 100) -> Tuple[bool, Dict[str, Any]]:
        """Request NumPy coordinate evaluation from backend for plotting."""
        try:
            payload = {
                "distribution_type": distribution_type,
                "params": params,
                "num_points": num_points
            }
            response = requests.post(f"{self.base_url}/api/physics/evaluate", json=payload, timeout=10)
            if response.status_code == 200:
                return True, response.json()
            return False, {"detail": response.json().get("detail", "Error evaluating numerical distribution")}
        except requests.exceptions.RequestException as e:
            return False, {"detail": str(e)}

api_client = APIClient()
