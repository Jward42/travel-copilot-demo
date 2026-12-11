"""A saved plan remains authoritative when the progress stream cannot deliver it."""
import asyncio

import pytest

from services.planner.app.graph import build_planning_graph
from services.planner.app.runs import PlanRunner
from services.tools.app.retrieval import fixture_envelope
from tests.test_domain import request


@pytest.mark.parametrize("failure", [ConnectionError, asyncio.CancelledError])
def test_progress_delivery_failure_after_commit_keeps_the_saved_result(failure):
    class Store:
        result = None
        status = "planning"

        async def save_plan_version(self, result):
            self.result = result
            self.status = "completed"
            return 1

        async def finish_request(self, _request_id, status):
            self.status = status

        async def request_outcome(self, _request_id):
            return self.status, self.result

    class Progress:
        events = []

        async def emit(self, _request_id, kind, stage, status, _message, **_kwargs):
            if stage == "composing" and status == "completed":
                raise failure("Delivery stopped after the plan was saved")
            self.events.append(kind)

    async def tool(query):
        return fixture_envelope(query, "complete")

    store, progress = Store(), Progress()
    runner = PlanRunner(store, progress, build_planning_graph(tool=tool))
    if failure is asyncio.CancelledError:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(runner._run(request(), "fixture", []))
    else:
        asyncio.run(runner._run(request(), "fixture", []))
    assert store.status == "completed" and store.result is not None
    assert "error" not in progress.events
