import os
import shutil
from typing import List
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from backend.app.core.config import settings
from backend.app.models import schemas
from backend.app.services.rag_service import rag_service
from backend.app.services.vector_store import vector_store_service
from backend.app.services.physics_service import physics_service
from backend.app.services.formula_db import formula_db
from backend.app.services.physics_solver import physics_solver
from loguru import logger

router = APIRouter(prefix="/api")

@router.get("/health", response_model=dict)
def health_check():
    """Simple service health validation."""
    return {"status": "healthy", "service": "EngineeringPhysicsGPT"}

@router.get("/status", response_model=schemas.StatusResponse)
def get_database_status():
    """Fetch status of ChromaDB vector store including list of documents."""
    is_configured = bool(settings.GEMINI_API_KEY)
    
    db_status = vector_store_service.get_status()
    
    return schemas.StatusResponse(
        is_configured=is_configured,
        database_path=os.path.abspath(settings.CHROMA_PERSIST_DIRECTORY),
        document_count=db_status["document_count"],
        documents=db_status["documents"]
    )

@router.post("/chat", response_model=schemas.QueryResponse)
def chat_query(request: schemas.QueryRequest):
    """Query the RAG pipeline for answers with source citations and subject filtering."""
    try:
        response = rag_service.answer_query(
            query=request.query,
            model_name=request.model_name,
            subject=request.subject
        )
        return response
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Internal query error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while compiling your RAG response."
        )

@router.post("/ingest", response_model=schemas.IngestResponse)
async def ingest_documents(files: List[UploadFile] = File(...), subject: Optional[str] = None):
    """Upload documents and ingest them into ChromaDB under a specific subject folder."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files uploaded."
        )
        
    ingested_names = []
    failed_names = []
    
    # Resolve directory path based on subject
    target_dir = settings.RAW_DATA_DIRECTORY
    if subject and subject.strip() and subject.lower() not in ["all subjects", "general"]:
        subj_folder = subject.strip().lower().replace(" ", "_")
        target_dir = os.path.join(settings.RAW_DATA_DIRECTORY, subj_folder)
        
    os.makedirs(target_dir, exist_ok=True)
    
    for upload_file in files:
        filename = upload_file.filename
        ext = os.path.splitext(filename)[1].lower()
        if ext not in [".pdf", ".txt", ".md"]:
            logger.warning(f"Skipping unsupported file type: {filename}")
            failed_names.append(filename)
            continue
            
        save_path = os.path.join(target_dir, filename)
        
        try:
            # Write file locally
            with open(save_path, "wb") as buffer:
                shutil.copyfileobj(upload_file.file, buffer)
            
            # Process and ingest
            rag_service.ingest_file(save_path)
            ingested_names.append(filename)
            logger.info(f"Successfully processed and ingested: {filename}")
            
        except Exception as e:
            logger.error(f"Failed to ingest document {filename}: {e}")
            failed_names.append(filename)
            # Remove failed file copy if exists
            if os.path.exists(save_path):
                os.remove(save_path)
                
    if not ingested_names:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest uploaded documents: {', '.join(failed_names)}"
        )
        
    msg = f"Successfully ingested {len(ingested_names)} file(s)."
    if failed_names:
        msg += f" Failed to process: {', '.join(failed_names)}."
        
    return schemas.IngestResponse(
        message=msg,
        success=True,
        ingested_files=ingested_names
    )

@router.get("/physics/formulas", response_model=List[schemas.FormulaDetail])
def list_formulas(subject: Optional[str] = None, keyword: Optional[str] = None):
    """Get list of physics equations in system with subject/keyword filtering."""
    return formula_db.list_formulas(subject=subject, keyword=keyword)

@router.get("/physics/formulas/{formula_id}", response_model=schemas.FormulaDetail)
def get_formula_detail(formula_id: str):
    """Fetch details for a specific formula."""
    formula = formula_db.get_formula(formula_id)
    if not formula:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Formula with ID '{formula_id}' not found."
        )
    return formula

@router.post("/physics/solve", response_model=schemas.SolveResponse)
def solve_physics_formula(request: schemas.SolveRequest):
    """Solve for the missing variable in a physics equation using SymPy."""
    try:
        sol_data = physics_solver.solve_symbolic(
            formula_id=request.formula_id,
            known_variables=request.known_variables
        )
        if sol_data.get("success"):
            return schemas.SolveResponse(
                success=True,
                target_variable=sol_data["target_variable"],
                solutions=sol_data["solutions"],
                latex_steps=sol_data["latex_steps"]
            )
        return schemas.SolveResponse(
            success=False,
            error=sol_data.get("error", "Failed to solve.")
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Error solving formula: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error resolving math equation."
        )

@router.post("/physics/evaluate", response_model=schemas.EvaluateResponse)
def evaluate_physics_distribution(request: schemas.EvaluateRequest):
    """Evaluate numerical values for physics distributions over a coordinate grid using NumPy."""
    try:
        eval_data = physics_solver.evaluate_distribution(
            distribution_type=request.distribution_type,
            params=request.params,
            num_points=request.num_points or 100
        )
        if eval_data.get("success"):
            return schemas.EvaluateResponse(
                success=True,
                x=eval_data["x"],
                y=eval_data["y"],
                x_label=eval_data.get("x_label"),
                y_label=eval_data.get("y_label"),
                title=eval_data.get("title")
            )
        return schemas.EvaluateResponse(
            success=False,
            error=eval_data.get("error", "Numerical evaluation failed.")
        )
    except Exception as e:
        logger.error(f"Error evaluating distribution: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Numerical evaluation error: {str(e)}"
        )

@router.post("/physics/convert", response_model=schemas.ConvertResponse)
def convert_physics_units(request: schemas.ConvertRequest):
    """Perform physics-related unit conversion."""
    try:
        conv_val = physics_service.convert_unit(
            value=request.value,
            category=request.category,
            conversion_type=request.conversion_type
        )
        return schemas.ConvertResponse(
            original_value=request.value,
            converted_value=conv_val
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

@router.post("/physics/quiz", response_model=dict)
def generate_quiz(request: schemas.QuizRequest):
    """Generate a textbook quiz for physics study."""
    try:
        quiz_content = physics_service.generate_physics_quiz(
            num_questions=request.num_questions,
            topic=request.topic
        )
        return {"quiz": quiz_content}
    except Exception as e:
        logger.error(f"Error generating quiz: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error generating physics test questions."
        )

@router.post("/physics/derive", response_model=dict)
def derive_physics_formula(request: schemas.DerivationRequest):
    """Fetch step-by-step formula derivation details."""
    try:
        derivation_content = physics_service.assist_derivation(
            formula_name=request.formula_name
        )
        return {"derivation": derivation_content}
    except Exception as e:
        logger.error(f"Error deriving formula: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error compiling derivation assistance documentation."
        )
