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


def test_absolute_entrypoint_rejected_without_executing_module(tmp_path):
    """An absolute module name must not escape code_dir (pathlib '/' drops the left side)."""
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = tmp_path / "executed.marker"
    (outside / "evil.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('ran')\n"
        "\n"
        "class Evil:\n"
        "    pass\n"
    )
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    with pytest.raises(ContractViolation) as e:
        load_entrypoint(code_dir, f"{outside / 'evil'}:Evil")
    assert e.value.verdict is Verdict.BAD_ENTRYPOINT
    assert not marker.exists()


@pytest.mark.parametrize("entrypoint", [
    "policy",                 # no class part
    "policy:",                # empty class
    ":Policy",                # empty module
    "../policy:Policy",       # parent traversal
    "policy:Policy\nx",       # trailing junk
])
def test_malformed_entrypoints_are_bad_entrypoint(tmp_path, entrypoint):
    (tmp_path / "policy.py").write_text(POLICY_SRC)
    with pytest.raises(ContractViolation) as e:
        load_entrypoint(tmp_path, entrypoint)
    assert e.value.verdict is Verdict.BAD_ENTRYPOINT


def test_sha256_and_sums_file(tmp_path):
    f = tmp_path / "w.bin"
    f.write_bytes(b"abcd")
    digest = sha256_file(f)
    assert len(digest) == 64
    out = tmp_path / "SHA256SUMS"
    write_sha256sums(tmp_path, [f], out)
    assert out.read_text() == f"{digest}  w.bin\n"


def test_sums_file_is_sorted_by_the_emitted_path_not_by_path_object(tmp_path):
    """Path ordering is per-part ('a' < 'a-b') and has moved between 3.11 and 3.12; the
    emitted file must be byte-identical everywhere, so it sorts the strings it writes."""
    (tmp_path / "a-b").mkdir()
    (tmp_path / "a").mkdir()
    first = tmp_path / "a-b" / "z.txt"
    first.write_bytes(b"1")
    second = tmp_path / "a" / "b.txt"
    second.write_bytes(b"2")
    assert [p.name for p in sorted([first, second])] == ["b.txt", "z.txt"], "premise: they differ"

    out = tmp_path / "SHA256SUMS"
    write_sha256sums(tmp_path, [first, second], out)
    names = [line.split("  ", 1)[1] for line in out.read_text().splitlines()]
    assert names == ["a-b/z.txt", "a/b.txt"] == sorted(names)
