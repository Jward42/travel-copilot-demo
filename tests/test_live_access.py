"""The live-mode access code is checked when entered, not only at confirmation."""
from types import SimpleNamespace

from fastapi.testclient import TestClient

from services.planner.app import api


class Guard:
    def __init__(self, state):
        self.value = state

    async def state(self):
        return self.value


def client(monkeypatch, state=("normal", None)):
    monkeypatch.setenv("LIVE_MODE_TOKEN", "pilot-code")
    monkeypatch.setattr(api, "_runner", SimpleNamespace(guard=Guard(state)))
    return TestClient(api.app)


def test_a_valid_code_reports_whether_live_prices_are_available(monkeypatch):
    for state, expected in ((("normal", None), "ready"), (("degraded", "OPERATOR_FIXTURE_ONLY"), "paused"),
                            (("refusing", "DAILY_SPEND_LIMIT"), "refused")):
        response = client(monkeypatch, state).post("/live-access", headers={"X-Live-Mode-Token": "pilot-code"})
        assert response.status_code == 200 and response.json()["status"] == expected
        assert response.json()["message"]


def test_a_wrong_or_missing_code_is_rejected(monkeypatch):
    http = client(monkeypatch)
    assert http.post("/live-access", headers={"X-Live-Mode-Token": "guess"}).status_code == 403
    assert http.post("/live-access").status_code == 400
