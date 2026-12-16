"""The exit status of real `roboeval-sdk` processes when policy code calls sys.exit (issue #15).

Each case runs the command in its own process, because the exit status is what these tests are
about and an in-process runner reports it differently.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from roboeval_policy_sdk.cli.main import cli

PREFIX = "import numpy as np\nimport sys\n\n\n"
CLASS = ("class Policy:\n    def __init__(self, resources_dir, device):\n        pass\n"
         "    def reset(self, seed=None):\n        pass\n")
GOOD = "    def predict(self, observation):\n        return np.zeros(16, dtype=np.float32)\n"


def _command():
    script = shutil.which("roboeval-sdk", path=str(Path(sys.executable).parent))
    if script:
        return [script]
    return [sys.executable, "-c", "from roboeval_policy_sdk.cli.main import cli; cli()"]


def _run(*args):
    return subprocess.run([*_command(), *args], capture_output=True, text=True,
                          encoding="utf-8", timeout=120, check=False)


def _bundle(tmp_path, source):
    bundle = tmp_path / "sub"
    assert CliRunner().invoke(cli, ["init", str(bundle)]).exit_code == 0
    (bundle / "policy.py").write_text(source)
    return bundle


def _test(tmp_path, source):
    return _run("test", str(_bundle(tmp_path, source)), "--episodes", "2", "--steps", "3")


@pytest.mark.parametrize("code", ["0", "3"])
@pytest.mark.parametrize("dunder", [
    "    def __array__(self, *a, **k):\n        sys.exit({code})\n",
    ("    def __len__(self):\n        return 16\n    def __getitem__(self, i):\n"
     "        sys.exit({code})\n"),
], ids=["array", "getitem"])
def test_an_action_that_exits_while_validated_is_fail_exit_1(tmp_path, code, dunder):
    source = (PREFIX + "class Action:\n" + dunder.format(code=code) + "\n\n" + CLASS +
              "    def predict(self, observation):\n        return Action()\n")
    r = _test(tmp_path, source)
    assert r.returncode == 1, (r.stdout, r.stderr)
    lines = r.stdout.splitlines()
    assert lines[-1] == "FAIL"
    assert "PASS" not in lines
    assert f"  SystemExit: {code}" in lines


@pytest.mark.parametrize("close", [
    "    @property\n    def close(self):\n        sys.exit(3)\n",
    ("    def __getattr__(self, name):\n        if name == 'close':\n            sys.exit(0)\n"
     "        raise AttributeError(name)\n"),
], ids=["property", "getattr"])
def test_a_close_lookup_that_exits_is_fail_exit_1(tmp_path, close):
    r = _test(tmp_path, PREFIX + CLASS + GOOD + close)
    assert r.returncode == 1, (r.stdout, r.stderr)
    lines = r.stdout.splitlines()
    assert "close failed: policy_error" in lines
    assert lines[-1] == "FAIL"


def test_a_module_getattr_that_exits_is_bad_entrypoint_in_test_validate_and_package(tmp_path):
    bundle = _bundle(tmp_path, "import sys\n\n\ndef __getattr__(name):\n    sys.exit(0)\n")
    t = _run("test", str(bundle), "--episodes", "1", "--steps", "1")
    assert t.returncode == 1, (t.stdout, t.stderr)
    assert t.stdout.splitlines()[-1] == "FAIL"
    assert "bad_entrypoint" in t.stderr
    v = _run("validate", str(bundle))
    assert v.returncode == 1, (v.stdout, v.stderr)
    assert "[bad_entrypoint]" in v.stderr
    p = _run("package", str(bundle), "--out", str(tmp_path / "dist"))
    assert p.returncode == 1, (p.stdout, p.stderr)
    assert "[bad_entrypoint]" in p.stderr
    assert not (tmp_path / "dist" / "code.zip").exists()
