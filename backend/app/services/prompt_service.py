import os
from loguru import logger

class PromptService:
    def __init__(self):
        # Resolve prompt directory relative to backend/app/
        self.prompts_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
            "prompts"
        )

    def load_template(self, template_name: str) -> str:
        """Load prompt template text from file system."""
        # Sanitize name
        clean_name = os.path.basename(template_name).replace(".txt", "")
        file_path = os.path.join(self.prompts_dir, f"{clean_name}.txt")
        
        if not os.path.exists(file_path):
            logger.error(f"Prompt template not found: {file_path}")
            raise FileNotFoundError(f"Prompt template '{clean_name}' does not exist.")
            
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                template_content = f.read()
            logger.info(f"Successfully loaded prompt template: {clean_name}")
            return template_content
        except Exception as e:
            logger.error(f"Error reading prompt template file {file_path}: {e}")
            raise RuntimeError(f"Failed to load prompt template: {str(e)}")

prompt_service = PromptService()
