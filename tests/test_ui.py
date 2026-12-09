"""End-to-end Streamlit AppTest smoke tests for Landing Page, Demo access, 7 SaaS modules, and Logout."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_landing_demo_and_all_seven_saas_pages_render(tmp_path: Path, monkeypatch) -> None:
    test_db = tmp_path / "ui_smoke.db"
    monkeypatch.setattr("src.config.get_database_url", lambda: str(test_db))
    monkeypatch.setattr("src.config.AppSettings.resolve_db_target", lambda self: test_db)
    monkeypatch.setattr("src.db.database.resolve_db_target", lambda db_target=None: test_db if db_target is None else db_target)
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    # Verify Landing Page top-bar buttons switch immediately to their relevant views
    for btn_key, expected_sec in [
        ("ln_feat", "features"),
        ("ln_how", "how"),
        ("ln_int", "integrations"),
        ("ln_doc", "docs"),
        ("ln_home", "home"),
    ]:
        at.button(key=btn_key).click().run()
        assert not at.exception
        assert at.session_state["landing_section"] == expected_sec

    # Toggle Light/Dark theme on Landing Page
    at.button(key="ln_theme_btn").click().run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"
    at.button(key="ln_theme_btn").click().run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"

    # Click "Explore Live Demo" on Public Landing Page
    at.button(key="hero_cta_demo").click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "Dashboard"

    # Toggle Light Mode in sidebar and verify Dashboard renders cleanly
    at.radio(key="sb_theme_radio").set_value("Light").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"

    # Test Dashboard Quick Action buttons (must navigate cleanly with zero widget errors)
    at.button(key="dash_qa_connect").click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "My Agents"
    assert at.radio(key="my_agents_subpage").value == "External Integrations"

    at.radio(key="nav_page").set_value("Dashboard").run()
    at.button(key="dash_qa_eval").click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "Evaluations"

    at.radio(key="nav_page").set_value("Dashboard").run()
    at.button(key="dash_qa_play").click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "My Agents"
    assert at.radio(key="my_agents_subpage").value == "Agent Playground"

    at.radio(key="nav_page").set_value("Dashboard").run()
    at.button(key="dash_qa_traces").click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "Activity & Traces"

    # Navigate every one of the 7 sidebar modules
    for page in [
        "My Agents",
        "Evaluations",
        "Activity & Traces",
        "Experiments",
        "Reports",
        "Settings",
        "Dashboard",
    ]:
        at.radio(key="nav_page").set_value(page).run()
        assert not at.exception, f"Exception on page {page}: {at.exception}"

    # Return to Auth screen via sidebar button
    at.button(key="sb_auth_cta").click().run()
    assert not at.exception
