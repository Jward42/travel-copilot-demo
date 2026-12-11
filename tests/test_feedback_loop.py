"""Online feedback loop: review queueing, promotion into the regression set, and the nightly gate."""
import json
from datetime import datetime, timezone
from types import SimpleNamespace

from services.common.contracts import Explanation, SavedPlan
from services.planner.app import observability
from services.planner.app.domain import build_plan, evaluate_alternative
from scripts import promote_feedback, run_explanation_eval
from scripts.judge_production import gate, plan_ids
from tests.test_domain import envelope, flight, request, stay


def saved_plan() -> SavedPlan:
    trip = request()
    plan = build_plan(trip, "trace-1", "plan-1", [evaluate_alternative(
        trip, "SEA", envelope([flight("F1", "900.00")], [stay("H1", "720.00")]))], [])
    plan = plan.model_copy(update={"explanation": Explanation(text="For SEA ...", source="model", attempts=1,
                                                              violations=[])})
    return SavedPlan(schema_version=2, plan_version_id="plan-1", request_id="r1", version_number=1,
                     created_at=datetime(2026, 10, 15, tzinfo=timezone.utc), is_stale=False, request=trip, result=plan)


class FakeLangfuse:
    def __init__(self):
        self.items = []

    def create_dataset(self, **_):
        raise RuntimeError("exists")  # an existing dataset must not stop queueing

    def create_dataset_item(self, **item):
        self.items.append(item)

    def flush(self):
        pass


def test_a_not_helpful_plan_is_queued_for_review_without_the_travelers_note(monkeypatch):
    fake = FakeLangfuse()
    monkeypatch.setattr(observability, "langfuse_client", lambda: fake)
    assert observability.queue_for_review(saved_plan())
    [item] = fake.items
    assert item["dataset_name"] == "plan-feedback-review" and item["id"] == "feedback-plan-1"
    assert item["input"]["plan"]["plan_version_id"] == "plan-1" and item["input"]["request"]["origin"] == "SFO"
    assert item["metadata"]["session_id"] == "r1" and "note" not in json.dumps(item)
    monkeypatch.setattr(observability, "langfuse_client", lambda: None)
    assert not observability.queue_for_review(saved_plan())  # tracing off: nothing queued, nothing fails


def test_a_promoted_plan_joins_the_frozen_set_once_without_its_explanation(tmp_path, monkeypatch):
    target = tmp_path / "feedback_plans.jsonl"
    saved = saved_plan()
    item = SimpleNamespace(id="feedback-plan-1", input={"plan": saved.result.model_dump(mode="json")},
                           metadata={"session_id": "r1"})
    assert promote_feedback.promote([item], "hostel presented as a hotel", target) == ["feedback-plan-1"]
    assert promote_feedback.promote([item], "again", target) == []  # promotion is idempotent
    [case] = promote_feedback.load_promoted(target)
    assert case["plan"]["explanation"] is None and case["provenance"]["reason"] == "hostel presented as a hotel"
    monkeypatch.setattr(promote_feedback, "FEEDBACK_PLANS", target)
    monkeypatch.setattr(promote_feedback, "load_promoted", lambda path=target: [case])
    promoted = [item for item in run_explanation_eval.all_cases() if item["id"] == "feedback-plan-1"]
    assert promoted and run_explanation_eval.frozen_plan(promoted[0]).explanation is None


def test_production_plan_ids_are_newest_first_unique_and_bounded():
    def observation(start, output):
        return {"startTime": start, "output": output}

    observations = [
        observation("2026-10-15T01:00:00Z", json.dumps({"result": {"plan_version_id": "a"}})),
        observation("2026-10-15T03:00:00Z", {"result": {"plan_version_id": "b"}}),
        observation("2026-10-15T02:00:00Z", json.dumps({"result": {"plan_version_id": "b"}})),
        observation("2026-10-15T04:00:00Z", json.dumps({"error": "stopped"})),  # no plan
        observation("2026-10-15T05:00:00Z", "not json"),
    ]
    assert plan_ids(observations, 10) == ["b", "a"]
    assert plan_ids(observations, 1) == ["b"]


def test_the_nightly_gate_fails_on_any_check_violation_or_low_mean_grounding():
    good = {"plan_version_id": "a", "violations": [], "scores": {"grounding": 0.9}}
    assert gate([good, {**good, "scores": None}], 0.8) == []  # a template explanation is not judged
    assert gate([], 0.8) == []
    low = {**good, "scores": {"grounding": 0.6}}
    assert any("below 0.8" in reason for reason in gate([good, low], 0.8))
    broken = {**good, "violations": ["amount not in the plan: USD 1.00"]}
    assert any("USD 1.00" in reason for reason in gate([broken], 0.8))
