"""End-to-end smoke tests: run app.py with Streamlit's AppTest and check the page structure."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
pytestmark = pytest.mark.skipif(not (Path(APP).parent / "data" / "STA TP.xlsx").exists(), reason="data missing")


@pytest.fixture(scope="module")
def at():
    a = AppTest.from_file(APP, default_timeout=120)
    a.run()
    return a


def _md(a):
    return " ".join(m.value for m in a.markdown)


def test_app_runs_and_has_five_steps(at):
    assert not at.exception and not at.error
    md = _md(at)
    for h in ["① Question", "② Hypotheses", "③ Assumptions", "④ Result", "⑤ Meaning"]:
        assert md.count(h) == 4  # four test pages
    assert "This page answers **RQ2**" in md  # t-test default: Origin × IMDb_Score
    assert "Bottom line:" in md


def test_app_chi_same_variable_has_no_meaning_box(at):
    at.selectbox(key="cs_row").set_value("Format")
    at.selectbox(key="cs_col").set_value("Format")
    at.run()
    assert not at.exception
    assert _md(at).count("⑤ Meaning") == 3
