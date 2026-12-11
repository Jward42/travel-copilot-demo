"""The frozen case catalog runs in CI: every case must match its expected deterministic outcome."""
import pytest

from scripts.run_case_report import load_cases, mismatches, run_case

CASES = load_cases()
KINDS = {"synthetic", "recorded_provider", "customer_observation"}


def test_every_case_states_its_provenance_and_expected_behavior():
    assert len({case["id"] for case in CASES}) == len(CASES)
    for case in CASES:
        assert case["provenance"]["kind"] in KINDS and case["provenance"]["source"]
        assert case["behavior"] and case["expected"]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_case_matches_its_expected_outcome(case):
    observed = {}
    for earlier in CASES:  # A revision case compares with the case it revises.
        if earlier["id"] == case.get("revision_of"):
            observed[earlier["id"]] = run_case(earlier, observed)
    assert mismatches(case["expected"], run_case(case, observed)) == []


@pytest.mark.parametrize("case", [case for case in CASES if case["kind"] == "plan"], ids=lambda case: case["id"])
def test_every_shown_option_traces_to_captured_evidence(case):
    observed = run_case(case, {earlier["id"]: run_case(earlier, {}) for earlier in CASES
                               if earlier["id"] == case.get("revision_of")})
    assert observed.get("stopped") or observed["references_resolve"]
