"""The agent's tests run from agent/, as training does: config paths (pools/, data/, runs/) are relative to the
working directory."""
from pathlib import Path

import pytest

AGENT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _run_from_agent(monkeypatch):
    monkeypatch.chdir(AGENT)
