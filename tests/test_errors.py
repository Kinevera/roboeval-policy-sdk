import pytest
from roboeval_policy_sdk import ContractViolation, ParticipantVisibleError, Verdict


def test_contract_violation_is_participant_visible():
    err = ContractViolation(Verdict.WRONG_SHAPE, "expected (16,), got (7,)")
    assert isinstance(err, ParticipantVisibleError)
    assert err.verdict is Verdict.WRONG_SHAPE
    assert "expected (16,)" in str(err)


def test_verdict_members():
    names = {v.name for v in Verdict}
    assert {"WRONG_SHAPE", "WRONG_DTYPE", "NON_FINITE", "JOINT_LIMIT", "DEADLINE",
            "BUDGET_EXCEEDED", "LOAD_TIMEOUT", "MISSING_CAMERA", "BAD_OBSERVATION",
            "BAD_ENTRYPOINT", "POLICY_ERROR"} <= names
