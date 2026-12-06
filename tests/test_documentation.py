"""The published reports must remain navigable and use the canonical evidence."""
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_current_documentation_links_and_packaged_assets():
    spec = importlib.util.spec_from_file_location("check_documentation", ROOT / "scripts/check_documentation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.check()


def test_public_landing_page_uses_current_evidence_and_connected_pages():
    result = json.loads((ROOT / "report/oss_benchmark.json").read_text(encoding="utf-8"))
    page = (ROOT / "report/oss_demo/index.html").read_text(encoding="utf-8")
    for task, metric in [("regression", "rmse"), ("regression", "mae"), ("classification", "macro_f1")]:
        assert f"{result['tasks'][task]['test'][metric]:.3f}" in page
    assert 'current_model_audit.html' in page and 'comparison.html' in page
    assert 'previously inspected' in page.lower()
    assert not re.search(r'<script[^>]+src="https?://', page)
