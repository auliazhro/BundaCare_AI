import pytest


@pytest.fixture(autouse=True)
def offline_groq(monkeypatch):
    """Keep tests offline and deterministic: no real Groq calls unless a test opts in."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
