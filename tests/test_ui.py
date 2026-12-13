from pathlib import Path

from streamlit.testing.v1 import AppTest

UI = Path(__file__).resolve().parents[1] / "src" / "hbu" / "app" / "ui.py"

TASK = {
    "title": "Make tea",
    "finished": False,
    "issues": [{"type": "out_of_order", "frame": 90, "message": "You started adding tea before pouring water."}],
    "steps": [
        {"step_id": "pour", "title": "Pour", "status": "done_late", "optional": False},
        {"step_id": "add_tea", "title": "Add tea", "status": "done", "optional": False},
        {"step_id": "add_sugar", "title": "Add sugar", "status": "upcoming", "optional": True},
        {"step_id": "stir", "title": "Stir", "status": "upcoming", "optional": False},
    ],
    "completions": [{"step": "add_tea", "frame": 90}, {"step": "pour", "frame": 200}],
}


def test_ui_loads_with_all_tabs_and_tea_default():
    at = AppTest.from_file(str(UI), default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 6 and at.tabs[5].label == "Live Monitor"
    routine = [s for s in at.selectbox if s.label == "Routine"][0]
    assert routine.value == "make_tea"


def test_checklist_reconstruction_over_time():
    import importlib.util
    import sys

    # import only the helper (module import runs the Streamlit script in bare mode, which is harmless)
    spec = importlib.util.spec_from_file_location("hbu_ui_module", UI)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hbu_ui_module"] = mod
    spec.loader.exec_module(mod)
    at_100 = dict(mod.checklist_at(TASK, 100))
    assert at_100["Pour"] == "missed" and at_100["Add tea"] == "done" and at_100["Add sugar (optional)"] == "current"
    at_end = dict(mod.checklist_at(TASK, None))
    assert at_end["Pour"] == "done_late"
