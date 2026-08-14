"""Participant-visible error types and typed contract verdicts."""
from enum import Enum


class Verdict(str, Enum):
    WRONG_SHAPE = "wrong_shape"
    WRONG_DTYPE = "wrong_dtype"
    NON_FINITE = "non_finite"
    JOINT_LIMIT = "joint_limit"
    DEADLINE = "deadline"
    BUDGET_EXCEEDED = "budget_exceeded"
    LOAD_TIMEOUT = "load_timeout"
    MISSING_CAMERA = "missing_camera"
    BAD_OBSERVATION = "bad_observation"
    BAD_ENTRYPOINT = "bad_entrypoint"
    POLICY_ERROR = "policy_error"


class ParticipantVisibleError(Exception):
    """An error whose message is safe to show to a participant verbatim."""


class ContractViolation(ParticipantVisibleError):
    """A typed violation of the Policy API contract."""

    def __init__(self, verdict: Verdict, message: str):
        super().__init__(message)
        self.verdict = verdict
