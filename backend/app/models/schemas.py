from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class SourceDocument(BaseModel):
    source: str = Field(..., description="Name or path of the source document")
    page: Optional[int] = Field(default=None, description="Page number of the source text")
    content: str = Field(..., description="Snippet of text retrieved as context")

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The physics query text")
    model_name: Optional[str] = Field(default=None, description="Optional LLM model override")
    subject: Optional[str] = Field(default=None, description="Optional subject channel filter")

class QueryResponse(BaseModel):
    answer: str = Field(..., description="The synthesized response from the LLM")
    sources: List[SourceDocument] = Field(default=[], description="Source metadata for citations")

class IngestResponse(BaseModel):
    message: str = Field(..., description="Status message of the ingestion task")
    success: bool = Field(..., description="Indicates if files were ingested successfully")
    ingested_files: List[str] = Field(default=[], description="List of names of files successfully ingested")

class StatusResponse(BaseModel):
    is_configured: bool = Field(..., description="Whether the database and settings are configured")
    database_path: str = Field(..., description="Path to the local ChromaDB database")
    document_count: int = Field(..., description="Number of distinct chunks stored in the database")
    documents: List[str] = Field(default=[], description="List of distinct source document names")

class SolveRequest(BaseModel):
    formula_id: str = Field(..., description="Target formula ID (e.g. braggs_law)")
    known_variables: Dict[str, float] = Field(..., description="Known variable values as name-value pairs")

class SolveResponse(BaseModel):
    success: bool = Field(..., description="Solver status flag")
    target_variable: Optional[str] = Field(default=None, description="The solved variable name")
    solutions: List[float] = Field(default=[], description="Solved numerical values")
    latex_steps: Optional[str] = Field(default=None, description="LaTeX formatted step explanation")
    error: Optional[str] = Field(default=None, description="Details if solving failed")

class ConvertRequest(BaseModel):
    value: float = Field(..., description="The value to convert")
    category: str = Field(..., description="The measurement type (energy, length, mass, angle)")
    conversion_type: str = Field(..., description="Conversion conversion factor key (e.g., ev_to_joules)")

class ConvertResponse(BaseModel):
    original_value: float = Field(..., description="Input value")
    converted_value: float = Field(..., description="Result value")

class QuizRequest(BaseModel):
    num_questions: int = Field(default=3, description="Number of questions to generate")
    topic: Optional[str] = Field(default=None, description="Optional topic focus")

class DerivationRequest(BaseModel):
    formula_name: str = Field(..., description="Name of the formula to derive")

class FormulaDetail(BaseModel):
    id: str = Field(..., description="Formula ID")
    name: str = Field(..., description="Formula Name")
    formula: str = Field(..., description="Formula representation")
    latex: str = Field(..., description="LaTeX representation")
    meaning: str = Field(..., description="Physical meaning")
    subject: str = Field(..., description="Physics subject category")
    variables: Dict[str, str] = Field(..., description="Variable descriptions")
    units: Dict[str, str] = Field(..., description="SI Units descriptions")

class EvaluateRequest(BaseModel):
    distribution_type: str = Field(..., description="Type of distribution (e.g. wavefunction_1d, fermi_dirac)")
    params: Dict[str, float] = Field(..., description="Input parameters dictionary")
    num_points: Optional[int] = Field(default=100, description="Number of points in the generated grid")

class EvaluateResponse(BaseModel):
    success: bool = Field(..., description="Evaluation status flag")
    x: List[float] = Field(default=[], description="Generated X coordinate array")
    y: List[float] = Field(default=[], description="Calculated Y coordinate array")
    x_label: Optional[str] = Field(default=None, description="Graph X axis label")
    y_label: Optional[str] = Field(default=None, description="Graph Y axis label")
    title: Optional[str] = Field(default=None, description="Graph title")
    error: Optional[str] = Field(default=None, description="Details if evaluation failed")
