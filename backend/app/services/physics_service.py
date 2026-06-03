import math
from typing import List, Dict, Any, Optional, Tuple
import sympy as sp
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.app.core.config import settings
from backend.app.services.vector_store import vector_store_service
from backend.app.services.llm_service import llm_service
from backend.app.services.prompt_service import prompt_service
from loguru import logger

# 1. Define Formula Lookup Database
# Each formula has metadata and a SymPy equation representation for symbolic solving
_d, _theta, _n, _wavelength = sp.symbols("d theta n wavelength", real=True, positive=True)
_h, _f, _phi, _E_k = sp.symbols("h f phi E_k", real=True, positive=True)
_R_H, _n_carrier, _e_charge = sp.symbols("R_H n_carrier e_charge", real=True)
_A21, _B21, _c = sp.symbols("A21 B21 c", real=True, positive=True)
_m, _v, _L = sp.symbols("m v L", real=True, positive=True)

FORMULA_DB: Dict[str, Dict[str, Any]] = {
    "braggs_law": {
        "name": "Bragg's Law",
        "latex": "2d \\sin(\\theta) = n \\lambda",
        "description": "Describes x-ray diffraction conditions off a crystal lattice.",
        "variables": {
            "d": "Lattice plane spacing (m)",
            "theta": "Diffraction angle (rad)",
            "n": "Order of reflection (integer)",
            "wavelength": "Incident wave wavelength (m)"
        },
        "symbols": {"d": _d, "theta": _theta, "n": _n, "wavelength": _wavelength},
        "equation": sp.Eq(2 * _d * sp.sin(_theta), _n * _wavelength)
    },
    "photoelectric_effect": {
        "name": "Einstein's Photoelectric Equation",
        "latex": "E_k = h f - \\phi",
        "description": "Calculates the maximum kinetic energy of emitted photoelectrons.",
        "variables": {
            "E_k": "Maximum kinetic energy of electron (J)",
            "h": "Planck's constant (J·s, default: 6.626e-34)",
            "f": "Incident light frequency (Hz)",
            "phi": "Work function of the metal (J)"
        },
        "symbols": {"E_k": _E_k, "h": _h, "f": _f, "phi": _phi},
        "equation": sp.Eq(_E_k, _h * _f - _phi)
    },
    "hall_coefficient": {
        "name": "Hall Coefficient",
        "latex": "R_H = \\frac{1}{n_{carrier} \\cdot e_{charge}}",
        "description": "Determines the carrier density and type in semiconductor physics.",
        "variables": {
            "R_H": "Hall coefficient (m³/C)",
            "n_carrier": "Charge carrier concentration (m⁻³)",
            "e_charge": "Elementary charge (C, default: 1.602e-19)"
        },
        "symbols": {"R_H": _R_H, "n_carrier": _n_carrier, "e_charge": _e_charge},
        "equation": sp.Eq(_R_H, 1 / (_n_carrier * _e_charge))
    },
    "einstein_laser_coefficients": {
        "name": "Einstein Laser Coefficients",
        "latex": "\\frac{A_{21}}{B_{21}} = \\frac{8 \\pi h f^3}{c^3}",
        "description": "Relates the probability of spontaneous emission to stimulated processes in lasers.",
        "variables": {
            "A21": "Spontaneous emission rate coefficient (s⁻¹)",
            "B21": "Stimulated emission rate coefficient (m³/(J·s²))",
            "h": "Planck's constant (J·s, default: 6.626e-34)",
            "f": "Transition frequency (Hz)",
            "c": "Speed of light (m/s, default: 3e8)"
        },
        "symbols": {"A21": _A21, "B21": _B21, "h": _h, "f": _f, "c": _c},
        "equation": sp.Eq(_A21 / _B21, (8 * sp.pi * _h * _f**3) / _c**3)
    },
    "de_broglie_wavelength": {
        "name": "De Broglie Wavelength",
        "latex": "\\lambda = \\frac{h}{m v}",
        "description": "Calculates the wave-like wavelength of a moving particle.",
        "variables": {
            "wavelength": _wavelength,
            "h": _h,
            "m": _m,
            "v": _v
        },
        "symbols": {"wavelength": _wavelength, "h": _h, "m": _m, "v": _v},
        "equation": sp.Eq(_wavelength, _h / (_m * _v))
    }
}

# 2. Unit Conversion Constants
UNIT_CONVERSIONS: Dict[str, Dict[str, float]] = {
    "energy": {
        "ev_to_joules": 1.602176634e-19,
        "joules_to_ev": 1.0 / 1.602176634e-19
    },
    "length": {
        "angstrom_to_m": 1e-10,
        "m_to_angstrom": 1e10,
        "nm_to_m": 1e-9,
        "m_to_nm": 1e9,
        "micron_to_m": 1e-6,
        "m_to_micron": 1e6
    },
    "mass": {
        "amu_to_kg": 1.660539066e-27,
        "kg_to_amu": 1.0 / 1.660539066e-27
    },
    "angle": {
        "deg_to_rad": math.pi / 180.0,
        "rad_to_deg": 180.0 / math.pi
    }
}

class PhysicsService:
    # --- Feature 1: Formula Lookup ---
    def list_formulas(self) -> List[Dict[str, Any]]:
        """List all available formulas with variables and documentation."""
        result = []
        for key, value in FORMULA_DB.items():
            result.append({
                "id": key,
                "name": value["name"],
                "latex": value["latex"],
                "description": value["description"],
                "variables": value["variables"]
            })
        return result

    def get_formula(self, formula_id: str) -> Optional[Dict[str, Any]]:
        """Lookup a specific formula by ID."""
        return FORMULA_DB.get(formula_id)

    # --- Feature 2: SymPy Numerical Solving ---
    def solve_formula(self, formula_id: str, known_variables: Dict[str, float]) -> Dict[str, Any]:
        """Use SymPy to solve for the single missing variable in a physics equation."""
        formula = self.get_formula(formula_id)
        if not formula:
            raise ValueError(f"Formula ID '{formula_id}' not found.")
            
        eq = formula["equation"]
        symbols_map = formula["symbols"]
        
        # Determine missing variables
        provided_keys = set(known_variables.keys())
        all_keys = set(symbols_map.keys())
        missing_keys = all_keys - provided_keys
        
        if len(missing_keys) != 1:
            raise ValueError(
                f"Equation solving requires exactly one unknown variable. "
                f"Missing variables list: {list(missing_keys)}. Provided: {list(provided_keys)}."
            )
            
        target_var = list(missing_keys)[0]
        target_symbol = symbols_map[target_var]
        
        # Substitute known values into equation
        subs_dict = {}
        for var_name, value in known_variables.items():
            if var_name in symbols_map:
                subs_dict[symbols_map[var_name]] = value
                
        substituted_eq = eq.subs(subs_dict)
        logger.info(f"Solving {formula_id} for {target_var}. Substituted equation: {substituted_eq}")
        
        # Solve using SymPy
        try:
            solutions = sp.solve(substituted_eq, target_symbol)
            # Filter solutions to keep real values
            real_solutions = [float(sol.evalf()) for sol in solutions if sol.is_real]
            
            if not real_solutions:
                # If no real solution, try evalf directly
                real_solutions = [float(sp.re(sol.evalf())) for sol in solutions]
                
            return {
                "success": True,
                "target_variable": target_var,
                "solutions": real_solutions,
                "latex_steps": f"Given: {known_variables} \\rightarrow Solved: {target_var} = {real_solutions}"
            }
        except Exception as e:
            logger.error(f"SymPy solving error: {e}")
            return {
                "success": False,
                "error": f"Failed to solve symbolically: {str(e)}"
            }

    # --- Feature 3: Unit Conversion ---
    def convert_unit(self, value: float, category: str, conversion_type: str) -> float:
        """Convert a physical parameter value according to standard conversions."""
        cat_conversions = UNIT_CONVERSIONS.get(category.lower())
        if not cat_conversions:
            raise ValueError(f"Unsupported unit category: {category}. Choose from: {list(UNIT_CONVERSIONS.keys())}")
            
        conv_factor = cat_conversions.get(conversion_type.lower())
        if not conv_factor:
            raise ValueError(
                f"Unsupported conversion type: {conversion_type} in category {category}. "
                f"Choose from: {list(cat_conversions.keys())}"
            )
            
        return value * conv_factor

    # --- Feature 4: Quiz Generation (Integration with Gemini) ---
    def generate_physics_quiz(self, num_questions: int = 3, topic: Optional[str] = None) -> str:
        """Generate a physics quiz based on text corpus context and prompt template."""
        # 1. Fetch relevant context if a topic is provided
        context_str = "No specific document context provided."
        if topic:
            try:
                retrieved_docs = vector_store_service.similarity_search(topic, k=3)
                if retrieved_docs:
                    context_str = "\n\n".join([doc.page_content for doc in retrieved_docs])
            except Exception as e:
                logger.error(f"Failed to fetch context for quiz topic: {e}")
                
        # 2. Load prompt template
        template = prompt_service.load_template("generate_quiz")
        prompt_tmpl = ChatPromptTemplate.from_messages([
            ("system", template),
            ("human", "Generate a quiz for: {number_of_questions} questions.")
        ])
        
        # 3. Call LLM
        try:
            llm = llm_service.get_llm()
            chain = prompt_tmpl | llm | StrOutputParser()
            result = chain.invoke({
                "context": context_str,
                "number_of_questions": str(num_questions)
            })
            return result
        except Exception as e:
            logger.error(f"Failed to generate quiz: {e}")
            return f"Error generating quiz: {str(e)}"

    # --- Feature 5: Derivation Assistance (Integration with Gemini) ---
    def assist_derivation(self, formula_name: str) -> str:
        """Provide detailed physics derivation assistance."""
        # 1. Fetch relevant context
        context_str = "No specific textbook context was found."
        try:
            retrieved_docs = vector_store_service.similarity_search(formula_name, k=4)
            if retrieved_docs:
                context_str = "\n\n".join([
                    f"[Doc: {doc.metadata.get('source')} Page: {doc.metadata.get('page')}]\n{doc.page_content}"
                    for doc in retrieved_docs
                ])
        except Exception as e:
            logger.error(f"Failed to fetch context for derivation: {e}")
            
        # 2. Load prompt template
        template = prompt_service.load_template("derive_formula")
        prompt_tmpl = ChatPromptTemplate.from_messages([
            ("system", template),
            ("human", "Please derive the formula for: {formula_name}")
        ])
        
        # 3. Call LLM
        try:
            llm = llm_service.get_llm()
            chain = prompt_tmpl | llm | StrOutputParser()
            result = chain.invoke({
                "context": context_str,
                "formula_name": formula_name
            })
            return result
        except Exception as e:
            logger.error(f"Failed to generate derivation: {e}")
            return f"Error generating derivation guide: {str(e)}"

physics_service = PhysicsService()
