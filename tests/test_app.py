"""The app keeps its results while the user looks around, and refuses simulations shorter than a month."""
import pytest

from pipeline.config import PROJECT_ROOT

pytestmark = pytest.mark.skipif(not (PROJECT_ROOT / "data" / "app" / "returns.npz").exists(), reason="run precompute first")


def simulation_script():
    from pipeline.interface import app
    app.init_state()
    app.simulation_page({})


def test_simulation_survives_a_new_as_of_date_and_needs_a_month():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(simulation_script, default_timeout=120).run()
    next(b for b in at.button if b.label == "Run to the end").click().run()
    at.session_state["asof"] = at.session_state["sim_start"]
    at.run()
    assert not at.exception and "sim" in at.session_state

    at.session_state["sim_end"] = at.session_state["sim_start"]
    at.run()
    assert not at.exception and any("at least" in m.value for m in at.markdown)
