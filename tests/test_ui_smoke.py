from streamlit.testing.v1 import AppTest

import config
import src.ingestion as ingestion


def test_app_renders_welcome_without_exceptions(tmp_path, monkeypatch):
    vs_dir = tmp_path / "vectorstore"
    papers_dir = tmp_path / "papers"
    vs_dir.mkdir(parents=True, exist_ok=True)
    papers_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "VECTORSTORE_DIR", vs_dir)
    monkeypatch.setattr(config, "PAPERS_DIR", papers_dir)
    monkeypatch.setattr(ingestion, "VECTORSTORE_DIR", vs_dir)

    at = AppTest.from_file("app.py").run(timeout=180)
    assert not at.exception
    assert any("Welcome to" in t.value for t in at.title)
