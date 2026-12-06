"""Check aggregate-derived claims used to interpret uneven prediction errors."""
import json
from pathlib import Path

import pytest

from seoul_foreigners_ml.results_interpretation import interpretation_statistics


def test_interpretation_preserves_error_denominators_and_pooled_squared_error():
    root = Path(__file__).resolve().parents[1] / "report"
    benchmark = json.loads((root / "oss_benchmark.json").read_text(encoding="utf-8"))
    audit = json.loads((root / "current_model_audit.json").read_text(encoding="utf-8"))
    derived = interpretation_statistics(benchmark, audit)
    assert derived["pooled_rmse"] == pytest.approx(benchmark["tasks"]["regression"]["test"]["rmse"])
    assert derived["boundary_n"] == 331 and derived["boundary_errors"] == 111
    assert derived["boundary_error_rate"] == pytest.approx(111 / 331)
    assert derived["other_error_rate"] == pytest.approx(32 / 169)
    assert derived["within_one"] == pytest.approx(371 / 500)
    assert derived["extreme_fraction"] == pytest.approx(79 / 500)
    assert derived["extreme_sse_fraction"] == pytest.approx(.5630186229187948)
    assert derived["additional_lower_detected"] == 40
    assert derived["additional_false_alerts"] == 51
