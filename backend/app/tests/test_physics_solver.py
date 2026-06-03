import pytest
from backend.app.services.formula_db import formula_db
from backend.app.services.physics_solver import physics_solver

# ================= TESTS FOR FormulaDBService =================

def test_formula_db_list_all():
    formulas = formula_db.list_formulas()
    assert len(formulas) >= 4  # Should load at least Bragg's Law, Schrodinger, Fermi-Dirac, EM wave impedance
    
def test_formula_db_filter_subject():
    # Filter by Quantum Mechanics
    qm_formulas = formula_db.list_formulas(subject="Quantum Mechanics")
    assert len(qm_formulas) > 0
    assert all("quantum" in f.get("subject", "").lower() for f in qm_formulas)
    
def test_formula_db_filter_keyword():
    # Filter by Bragg
    bragg_formulas = formula_db.list_formulas(keyword="Bragg")
    assert len(bragg_formulas) == 1
    assert bragg_formulas[0]["id"] == "braggs_law"

def test_formula_db_get_by_id():
    formula = formula_db.get_formula("braggs_law")
    assert formula is not None
    assert formula["name"] == "Bragg's Law"
    assert "d" in formula["variables"]


# ================= TESTS FOR PhysicsSolverService (SymPy) =================

def test_sympy_solver_braggs_law():
    # Solve Bragg's Law: 2 * d * sin(theta) - n * wavelength = 0
    # Solve for wavelength: wavelength = 2 * d * sin(theta) / n
    # Knowns: d = 1.0, theta = pi/6 (0.52359877), n = 1
    # Wavelength should be 2 * 1.0 * sin(pi/6) / 1 = 1.0
    import math
    knowns = {
        "d": 1.0,
        "theta": math.pi / 6,
        "n": 1.0
    }
    
    res = physics_solver.solve_symbolic("braggs_law", knowns)
    assert res["success"] is True
    assert res["target_variable"] == "wavelength"
    assert len(res["solutions"]) == 1
    assert pytest.approx(res["solutions"][0], abs=1e-5) == 1.0

def test_sympy_solver_de_broglie():
    # Solve de_broglie_wavelength: wavelength - h / (m * v) = 0
    # Solve for v: v = h / (m * wavelength)
    # Use h = 6.626e-34 (default), m = 1.0, wavelength = 6.626e-34
    # v should be 1.0
    knowns = {
        "m": 1.0,
        "wavelength": 6.626e-34
    }
    
    res = physics_solver.solve_symbolic("de_broglie_wavelength", knowns)
    assert res["success"] is True
    assert res["target_variable"] == "v"
    assert len(res["solutions"]) == 1
    assert pytest.approx(res["solutions"][0], abs=1e-5) == 1.0


# ================= TESTS FOR PhysicsSolverService (NumPy) =================

def test_numpy_evaluator_wavefunction():
    params = {"L": 1e-9, "n": 1}
    res = physics_solver.evaluate_distribution("wavefunction_1d", params, num_points=50)
    
    assert res["success"] is True
    assert len(res["x"]) == 50
    assert len(res["y"]) == 50
    # Boundary conditions: wavefunction should be 0 at x=0 and x=L
    assert pytest.approx(res["y"][0], abs=1e-9) == 0.0
    assert pytest.approx(res["y"][-1], abs=1e-9) == 0.0

def test_numpy_evaluator_fermi_dirac():
    params = {"E_f": 5.0, "T": 300.0}
    res = physics_solver.evaluate_distribution("fermi_dirac", params, num_points=101)
    
    assert res["success"] is True
    assert len(res["x"]) == 101
    assert len(res["y"]) == 101
    # Occupancy probability should decrease as energy increases
    assert res["y"][0] > res["y"][-1]
    # At E = E_f, probability should be approximately 0.5
    # Find index closest to E = 5.0
    closest_idx = min(range(len(res["x"])), key=lambda i: abs(res["x"][i] - 5.0))
    assert pytest.approx(res["y"][closest_idx], abs=1e-2) == 0.5
