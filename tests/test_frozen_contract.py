"""Guards on the frozen openarm-v1 and openarm-code-v1 contracts.

The constants below are the 0.1.0 values (for openarm-code-v1, the 0.2.0 value). Changing
any of them needs a Policy API version decision recorded by the user (see AGENTS.md), never
a test update to make a change pass.
"""
import dataclasses
import hashlib
import inspect
from pathlib import Path

from roboeval_policy_sdk import Observation, Verdict
from roboeval_policy_sdk.abi import openarm_code_v1, openarm_v1

FROZEN_VERDICTS = [
    ("WRONG_SHAPE", "wrong_shape"),
    ("WRONG_DTYPE", "wrong_dtype"),
    ("NON_FINITE", "non_finite"),
    ("JOINT_LIMIT", "joint_limit"),
    ("DEADLINE", "deadline"),
    ("BUDGET_EXCEEDED", "budget_exceeded"),
    ("LOAD_TIMEOUT", "load_timeout"),
    ("MISSING_CAMERA", "missing_camera"),
    ("BAD_OBSERVATION", "bad_observation"),
    ("BAD_ENTRYPOINT", "bad_entrypoint"),
    ("POLICY_ERROR", "policy_error"),
]
OPENARM_V1_SHA256 = "22006dca0d48dfa045c40e01249d94729690e1a3d88d708298f451126a3afe5d"
OPENARM_CODE_V1_SHA256 = "851b37e4507b83c20bef6ed14a87d640eafc3d04afb276fc54e06c4bffe07fd2"
OBSERVATION_SOURCE_SHA256 = "fdb67ac879e442c53e809b161c9048c50000ba9dc08340d89dc6edd92a625d34"


def test_verdict_is_exactly_the_frozen_eleven():
    assert [(v.name, v.value) for v in Verdict] == FROZEN_VERDICTS
    assert len(Verdict) == 11


def test_openarm_v1_module_is_byte_identical_to_0_1_0():
    data = Path(openarm_v1.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == OPENARM_V1_SHA256


def test_openarm_code_v1_module_is_byte_identical_to_0_2_0():
    data = Path(openarm_code_v1.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == OPENARM_CODE_V1_SHA256


def test_agents_md_names_both_frozen_abi_modules():
    agents = (Path(__file__).parents[1] / "AGENTS.md").read_text(encoding="utf-8")
    freeze = agents.split("## Boundaries", 1)[1].split("\n## ", 1)[0]
    assert "abi/openarm_v1.py" in freeze and "abi/openarm_code_v1.py" in freeze


def test_observation_class_is_byte_identical_to_0_1_0():
    digest = hashlib.sha256(inspect.getsource(Observation).encode()).hexdigest()
    assert digest == OBSERVATION_SOURCE_SHA256
    assert [f.name for f in dataclasses.fields(Observation)] == ["images", "state", "language"]
