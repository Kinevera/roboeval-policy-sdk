import pytest

from roboeval_policy_sdk import ContractViolation, Verdict
from roboeval_policy_sdk.submission.digests import sha256_file, write_sha256sums
from roboeval_policy_sdk.submission.loader import load_entrypoint

POLICY_SRC = """\
import numpy as np

class Policy:
    def __init__(self, resources_dir, device):
        self.device = device
    def reset(self, seed=None):
        pass
    def predict(self, observation):
        return np.zeros(16, dtype=np.float32)
"""


def test_load_entrypoint_resolves_class(tmp_path):
    (tmp_path / "policy.py").write_text(POLICY_SRC)
    cls = load_entrypoint(tmp_path, "policy:Policy")
    assert cls.__name__ == "Policy"


def test_missing_module_is_bad_entrypoint(tmp_path):
    with pytest.raises(ContractViolation) as e:
        load_entrypoint(tmp_path, "nope:Policy")
    assert e.value.verdict is Verdict.BAD_ENTRYPOINT


def test_missing_class_is_bad_entrypoint(tmp_path):
    (tmp_path / "policy.py").write_text("x = 1\n")
    with pytest.raises(ContractViolation) as e:
        load_entrypoint(tmp_path, "policy:Policy")
    assert e.value.verdict is Verdict.BAD_ENTRYPOINT


def test_sha256_and_sums_file(tmp_path):
    f = tmp_path / "w.bin"
    f.write_bytes(b"abcd")
    digest = sha256_file(f)
    assert len(digest) == 64
    out = tmp_path / "SHA256SUMS"
    write_sha256sums(tmp_path, [f], out)
    assert out.read_text() == f"{digest}  w.bin\n"
