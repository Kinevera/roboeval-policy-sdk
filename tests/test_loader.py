import pytest

from roboeval_policy_sdk import ContractViolation, Verdict
from roboeval_policy_sdk.contract.budgets import PROVISIONAL_BUDGETS, Budgets
from roboeval_policy_sdk.submission.digests import sha256_file, write_sha256sums
from roboeval_policy_sdk.submission.loader import (
    INJECTED_ARGS,
    instantiate_policy,
    load_entrypoint,
)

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

FACTORY_SRC = """\
import numpy as np

class _P:
    def __init__(self, resources_dir, device):
        self.device = device
    def reset(self, seed=None):
        pass
    def predict(self, observation):
        return np.zeros(16, dtype=np.float32)

def create_policy(resources_dir, device):
    return _P(resources_dir, device)
"""


class RecordingPolicy:
    """A duck-typed policy that records everything the harness injected into it."""

    def __init__(self, resources_dir, device, budgets):
        self.resources_dir = resources_dir
        self.device = device
        self.budgets = budgets

    def reset(self, seed=None):
        pass

    def predict(self, observation):
        return None


def test_load_entrypoint_resolves_class(tmp_path):
    (tmp_path / "policy.py").write_text(POLICY_SRC)
    cls = load_entrypoint(tmp_path, "policy:Policy")
    assert cls.__name__ == "Policy"


def test_load_entrypoint_resolves_factory_function(tmp_path):
    (tmp_path / "policy.py").write_text(FACTORY_SRC)
    target = load_entrypoint(tmp_path, "policy:create_policy")
    assert target.__name__ == "create_policy"
    assert callable(target)


@pytest.mark.parametrize("source", [
    "Policy = 1\n",          # a plain module attribute
    "Policy = object()\n",   # an instance without __call__
])
def test_non_callable_entrypoint_is_bad_entrypoint(tmp_path, source):
    (tmp_path / "policy.py").write_text(source)
    with pytest.raises(ContractViolation) as e:
        load_entrypoint(tmp_path, "policy:Policy")
    assert e.value.verdict is Verdict.BAD_ENTRYPOINT
    assert "not callable" in str(e.value)


def test_instantiate_policy_injects_by_name_into_a_class(tmp_path):
    budgets = Budgets(predict_seconds=0.5)
    policy = instantiate_policy(
        RecordingPolicy, resources_dir=tmp_path, device="cuda", budgets=budgets)
    assert policy.resources_dir == str(tmp_path)
    assert policy.device == "cuda"
    assert policy.budgets is budgets


def test_instantiate_policy_injects_by_name_into_a_factory(tmp_path):
    seen = {}

    def create_policy(resources_dir, device, budgets, arbitrary_argument):
        seen["arbitrary_argument"] = arbitrary_argument
        return RecordingPolicy(resources_dir, device, budgets)

    policy = instantiate_policy(create_policy, resources_dir=tmp_path, device="cpu")
    assert policy.resources_dir == str(tmp_path)
    assert policy.device == "cpu"
    # A parameter this SDK version knows nothing about is bound to None, not refused.
    assert seen["arbitrary_argument"] is None


def test_instantiate_policy_accepts_partner_platform_spellings(tmp_path):
    budgets = Budgets(predict_seconds=0.25)

    def create_policy(model_directory_path, budget):
        return RecordingPolicy(model_directory_path, "cpu", budget)

    policy = instantiate_policy(
        create_policy, resources_dir=tmp_path, device="cpu", budgets=budgets)
    assert policy.resources_dir == str(tmp_path)
    assert policy.budgets is budgets


def test_instantiate_policy_default_budgets_are_provisional(tmp_path):
    policy = instantiate_policy(RecordingPolicy, resources_dir=tmp_path, device="cpu")
    assert policy.budgets is PROVISIONAL_BUDGETS


def _returns_none():
    return None


def _returns_a_bare_object():
    return object()


def _returns_reset_only():
    class ResetOnly:
        def reset(self, seed=None):
            pass

    return ResetOnly()


@pytest.mark.parametrize("factory", [
    _returns_none,
    _returns_a_bare_object,
    _returns_reset_only,
])
def test_instantiate_policy_rejects_none_and_non_policies(tmp_path, factory):
    with pytest.raises(ContractViolation) as e:
        instantiate_policy(factory, resources_dir=tmp_path, device="cpu")
    assert e.value.verdict is Verdict.BAD_ENTRYPOINT


def test_instantiate_policy_names_the_method_the_returned_object_lacks(tmp_path):
    with pytest.raises(ContractViolation) as e:
        instantiate_policy(_returns_reset_only, resources_dir=tmp_path, device="cpu")
    assert "predict()" in str(e.value)


def test_instantiate_policy_rejects_a_class_object(tmp_path):
    """A factory that returns the class instead of calling it looks callable enough to pass the
    method check, and would then fail deep inside the run — name it at load time."""
    def create_policy(resources_dir, device):
        return RecordingPolicy

    with pytest.raises(ContractViolation) as e:
        instantiate_policy(create_policy, resources_dir=tmp_path, device="cpu")
    assert e.value.verdict is Verdict.BAD_ENTRYPOINT
    assert "instead of an instance" in str(e.value)


def test_injected_args_constant_matches_what_is_injected(tmp_path):
    """INJECTED_ARGS documents the injected names, so it must not drift from them."""
    seen = {}

    def create_policy(resources_dir, device, budgets):
        seen.update(resources_dir=resources_dir, device=device, budgets=budgets)
        return RecordingPolicy(resources_dir, device, budgets)

    instantiate_policy(create_policy, resources_dir=tmp_path, device="cpu")
    assert set(INJECTED_ARGS) == set(seen)
    # Every declared name got a real value: an unknown name would have arrived as None.
    assert all(value is not None for value in seen.values())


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


def test_system_exit_at_import_is_bad_entrypoint(tmp_path):
    import sys

    (tmp_path / "policy.py").write_text("import sys\nsys.exit(0)\n")
    with pytest.raises(ContractViolation) as ei:
        load_entrypoint(tmp_path, "policy:Policy")
    assert ei.value.verdict is Verdict.BAD_ENTRYPOINT
    assert "SystemExit(0)" in str(ei.value)
    assert str(tmp_path) not in sys.path


def test_keyboard_interrupt_at_import_still_propagates(tmp_path):
    (tmp_path / "policy.py").write_text("raise KeyboardInterrupt\n")
    with pytest.raises(KeyboardInterrupt):
        load_entrypoint(tmp_path, "policy:Policy")


def test_system_exit_from_a_module_getattr_is_bad_entrypoint(tmp_path):
    (tmp_path / "policy.py").write_text(
        "import sys\n\n\ndef __getattr__(name):\n    sys.exit(0)\n")
    with pytest.raises(ContractViolation) as ei:
        load_entrypoint(tmp_path, "policy:Policy")
    assert ei.value.verdict is Verdict.BAD_ENTRYPOINT


def test_keyboard_interrupt_from_a_module_getattr_still_propagates(tmp_path):
    (tmp_path / "policy.py").write_text("def __getattr__(name):\n    raise KeyboardInterrupt\n")
    with pytest.raises(KeyboardInterrupt):
        load_entrypoint(tmp_path, "policy:Policy")
