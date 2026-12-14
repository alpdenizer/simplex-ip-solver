"""Regression tests: the 11 textbook models must reproduce their known optima."""

import numpy as np
import pytest

from simplex_ip.runner import load_folder, solve_folder
from simplex_ip.textbook_models import ALL_PROBLEMS

# name -> (LP optimum, integer-variant optimum or None); verified against scipy/HiGHS
EXPECTED = {
    "production_composition": (65520.0, 65520.0),
    "distribution_logistics": (3400000.0, None),
    "currency_exchange": (3.597496765, None),
    "personnel_scheduling": (36600.0, 36600.0),
    "cash_flow": (519.5428785, None),
    "production_stock_balancing": (91948.888889, 91948.95),
    "investment_planning": (20444.444444, 18000.0),
    "job_assignment": (83.0, 83.0),
    "advertising_planning": (67968.098958, 67100.0),
    "assembly_line_balancing": (556.521739, None),
    "feed_mix": (4554.309236, None),
}


@pytest.mark.parametrize("builder", ALL_PROBLEMS, ids=lambda f: f.__name__)
def test_model_optimum(builder):
    model = builder()
    lp_expected, ip_expected = EXPECTED[model.name]

    lp = model.solve()
    assert lp["status"] == "optimal"
    assert lp["objective"] == pytest.approx(lp_expected, rel=1e-6)

    if ip_expected is not None:
        ip = model.solve(integer=True)
        assert ip["status"] == "optimal"
        assert ip["objective"] == pytest.approx(ip_expected, rel=1e-8)
        ints = [ip["values"][v] for v in model.var_names if v in model.integer_variant]
        assert np.allclose(ints, np.round(ints), atol=1e-6)


@pytest.mark.parametrize("builder", ALL_PROBLEMS, ids=lambda f: f.__name__)
def test_exported_files_give_same_answer(builder, tmp_path):
    """Model -> txt files -> runner must equal solving the model directly."""
    model = builder()
    model.export(tmp_path)
    data = load_folder(str(tmp_path))
    result = solve_folder(data)
    assert result["status"] == "optimal"
    assert result["objective"] == pytest.approx(model.solve()["objective"], rel=1e-9)
    assert result["violation"] < 1e-6
