import math
from typing import Dict, Any, List, Tuple, Optional
import sympy as sp
import numpy as np
from sympy.parsing.sympy_parser import parse_expr
from backend.app.services.formula_db import formula_db
from loguru import logger

class PhysicsSolverService:
    """Combines SymPy for algebraic solving and NumPy for numerical grid calculations."""

    def __init__(self):
        # Boltzmann constant in Joules/Kelvin
        self.k_B = 1.380649e-23
        # Planck's constant in Joule-seconds
        self.h = 6.62607015e-34

    # --- SymPy Solver ---
    def solve_symbolic(self, formula_id: str, known_variables: Dict[str, float]) -> Dict[str, Any]:
        """Parse formula from DB, substitute knowns, and symbolically solve for target variable."""
        formula = formula_db.get_formula(formula_id)
        if not formula:
            raise ValueError(f"Formula ID '{formula_id}' not found.")

        expr_str = formula["formula"]
        logger.info(f"SymPy parsing formula: {expr_str}")
        
        try:
            # Parse formula string into SymPy expression
            expr = parse_expr(expr_str)
            
            # Map string keys to SymPy Symbol instances
            free_symbols = expr.free_symbols
            symbols_by_name = {s.name: s for s in free_symbols}
            
            # Create substitution dictionary using standard symbols
            subs_dict = {}
            for name, val in known_variables.items():
                if name in symbols_by_name:
                    subs_dict[symbols_by_name[name]] = val
                    
            # Identify missing symbols
            provided_names = set(known_variables.keys())
            all_names = set(symbols_by_name.keys())
            missing_names = all_names - provided_names
            
            if len(missing_names) != 1:
                # Some symbols have defaults we can inject if missing (e.g. h, k_B, e_charge, c)
                defaults = {
                    "h": 6.626e-34,
                    "k_B": 1.38e-23,
                    "e_charge": 1.602e-19,
                    "c": 3e8,
                    "pi": math.pi
                }
                
                injected = {}
                for name in list(missing_names):
                    if name in defaults and name not in known_variables:
                        subs_dict[symbols_by_name[name]] = defaults[name]
                        injected[name] = defaults[name]
                
                # Recalculate missing names
                provided_names.update(injected.keys())
                missing_names = all_names - provided_names
                
                if len(missing_names) != 1:
                    raise ValueError(
                        f"Equation solver requires exactly one unknown variable. "
                        f"Missing variables list: {list(missing_names)}."
                    )
            
            target_name = list(missing_names)[0]
            target_symbol = symbols_by_name[target_name]
            
            # Substitute and solve (solve expression = 0)
            substituted_expr = expr.subs(subs_dict)
            logger.info(f"Solving sub-expression: {substituted_expr} = 0 for {target_name}")
            
            solutions = sp.solve(substituted_expr, target_symbol)
            
            # Keep real positive solutions where appropriate, or all real solutions
            real_solutions = []
            for sol in solutions:
                eval_sol = sol.evalf()
                # If complex, check if imaginary part is negligible
                if eval_sol.is_real:
                    real_solutions.append(float(eval_sol))
                else:
                    # In some solutions, floating points create small imaginary parts (e.g. 1e-25*I)
                    # Keep real part if imaginary part is very small
                    r, img = eval_sol.as_real_imag()
                    if abs(img) < 1e-12:
                        real_solutions.append(float(r))
                        
            return {
                "success": True,
                "target_variable": target_name,
                "solutions": real_solutions,
                "latex_steps": f"Equation: {formula['latex']} \\rightarrow solved for {target_name}"
            }
            
        except Exception as e:
            logger.error(f"SymPy symbolic solver failed: {e}")
            return {
                "success": False,
                "error": f"SymPy solver error: {str(e)}"
            }

    # --- NumPy Evaluator for Distributions ---
    def evaluate_distribution(
        self, 
        distribution_type: str, 
        params: Dict[str, float], 
        num_points: int = 100
    ) -> Dict[str, Any]:
        """Generate NumPy coordinate grids for distribution graphs."""
        logger.info(f"Evaluating distribution: {distribution_type} with params {params}")
        
        try:
            if distribution_type == "wavefunction_1d":
                # Schrödinger 1D Box: psi_n(x) = sqrt(2/L) * sin(n * pi * x / L)
                L = params.get("L", 1e-9)  # Default box width 1 nm
                n = int(params.get("n", 1))   # Default quantum number n=1
                
                x = np.linspace(0, L, num_points)
                y = np.sqrt(2 / L) * np.sin(n * np.pi * x / L)
                
                return {
                    "success": True,
                    "x": x.tolist(),
                    "y": y.tolist(),
                    "x_label": "Position x (meters)",
                    "y_label": "Wavefunction Amplitude \u03c8(x)",
                    "title": f"1D Particle-in-a-Box Wavefunction (n={n}, L={L:g} m)"
                }
                
            elif distribution_type == "probability_density_1d":
                # Schrödinger 1D Box probability density: |psi_n(x)|^2
                L = params.get("L", 1e-9)
                n = int(params.get("n", 1))
                
                x = np.linspace(0, L, num_points)
                y = (2 / L) * (np.sin(n * np.pi * x / L) ** 2)
                
                return {
                    "success": True,
                    "x": x.tolist(),
                    "y": y.tolist(),
                    "x_label": "Position x (meters)",
                    "y_label": "Probability Density |\u03c8(x)|\u00b2",
                    "title": f"1D Box Probability Density (n={n}, L={L:g} m)"
                }
                
            elif distribution_type == "fermi_dirac":
                # Fermi-Dirac probability curve: f(E) = 1 / (exp((E - E_f)/k_B T) + 1)
                E_f = params.get("E_f", 5.0)  # Fermi Energy in eV (default 5 eV)
                T = params.get("T", 300.0)    # Temperature in Kelvin (default 300K)
                
                # Define Energy range in eV around E_f
                # (E_f - 1.0 eV) to (E_f + 1.0 eV)
                E = np.linspace(max(0.1, E_f - 1.5), E_f + 1.5, num_points)
                
                # Boltzmann constant in eV/K: 8.617333262145e-5 eV/K
                k_B_ev = 8.61733e-5
                
                if T < 0.1:
                    # Near absolute zero, step function behavior
                    y = np.where(E < E_f, 1.0, np.where(E == E_f, 0.5, 0.0))
                else:
                    y = 1.0 / (np.exp((E - E_f) / (k_B_ev * T)) + 1.0)
                    
                return {
                    "success": True,
                    "x": E.tolist(),
                    "y": y.tolist(),
                    "x_label": "Energy E (eV)",
                    "y_label": "Occupancy Probability f(E)",
                    "title": f"Fermi-Dirac Distribution (E_f={E_f} eV, T={T} K)"
                }
                
            elif distribution_type == "em_attenuation":
                # EM attenuation: E(z) = E_0 * exp(-z / delta)
                delta = params.get("delta", 1e-3)  # Skin depth (default 1 mm)
                E_0 = params.get("E_0", 1.0)       # Initial amplitude (default 1 V/m)
                
                z = np.linspace(0, 5 * delta, num_points)
                y = E_0 * np.exp(-z / delta)
                
                return {
                    "success": True,
                    "x": z.tolist(),
                    "y": y.tolist(),
                    "x_label": "Penetration Depth z (meters)",
                    "y_label": "Electric Field Amplitude E(z) (V/m)",
                    "title": f"EM Wave Field Attenuation (Skin Depth \u03b4={delta:g} m)"
                }
                
            else:
                raise ValueError(f"Unknown distribution type: {distribution_type}")
                
        except Exception as e:
            logger.error(f"NumPy numerical evaluation failed: {e}")
            return {
                "success": False,
                "error": f"NumPy evaluator error: {str(e)}"
            }

physics_solver = PhysicsSolverService()
