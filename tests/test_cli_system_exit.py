"""roboeval-sdk never takes its exit status from a SystemExit raised by policy code (issue #15)."""
import pytest
from click.testing import CliRunner

from roboeval_policy_sdk.cli.main import cli

HEADER = "import numpy as np\n\n\nclass Policy:\n" \
         "    def __init__(self, resources_dir, device):\n        self.n = 0\n" \
         "    def reset(self, seed=None):\n        self.n = 0\n"
GOOD_PREDICT = "    def predict(self, observation):\n        self.n += 1\n" \
               "        return np.zeros(16, dtype=np.float32)\n"
EXIT_PREDICT = "    def predict(self, observation):\n        raise SystemExit({arg})\n"


def _bundle(tmp_path, source):
    runner = CliRunner()
    bundle = tmp_path / "sub"
    assert runner.invoke(cli, ["init", str(bundle)]).exit_code == 0
    (bundle / "policy.py").write_text(source)
    return bundle


def _test(tmp_path, body, charset=None):
    bundle = _bundle(tmp_path, HEADER + body)
    runner = CliRunner(charset=charset) if charset else CliRunner()
    return runner.invoke(cli, ["test", str(bundle), "--episodes", "2", "--steps", "3"])


def test_cli_system_exit_zero_in_predict_is_fail(tmp_path):
    r = _test(tmp_path, EXIT_PREDICT.format(arg="0"))
    assert r.exit_code == 1, r.output
    assert "policy_error" in r.stdout
    assert "  SystemExit: 0" in r.stdout.splitlines()
    assert r.stdout.splitlines()[-1] == "FAIL"
    assert "PASS" not in r.stdout


def test_cli_system_exit_zero_in_verdict_is_fail(tmp_path):
    r = _test(tmp_path, GOOD_PREDICT + "    def verdict(self):\n        raise SystemExit(0)\n")
    assert r.exit_code == 1, r.output
    lines = r.stdout.splitlines()
    assert "policy_error" in r.stdout
    assert "  SystemExit: 0" in lines
    assert "  self-verdict: error" in lines
    assert lines[-1] == "FAIL"


def test_cli_system_exit_in_episode_report_is_fail(tmp_path):
    r = _test(tmp_path, GOOD_PREDICT + "    def episode_report(self):\n        raise SystemExit(0)\n")
    assert r.exit_code == 1, r.output
    assert "  SystemExit: 0" in r.stdout.splitlines()
    assert r.stdout.splitlines()[-1] == "FAIL"


def test_cli_system_exit_in_the_factory_is_fail(tmp_path):
    bundle = _bundle(tmp_path, "import numpy as np\n\n\nclass Policy:\n"
                     "    def __init__(self, resources_dir, device):\n        raise SystemExit(0)\n"
                     "    def reset(self, seed=None):\n        pass\n"
                     "    def predict(self, observation):\n        return np.zeros(16)\n")
    r = CliRunner().invoke(cli, ["test", str(bundle), "--episodes", "1", "--steps", "1"])
    assert r.exit_code == 1, r.output
    lines = r.stdout.splitlines()
    assert "load failed: policy_error" in lines
    assert "  SystemExit: 0" in lines
    assert lines[-1] == "FAIL"


@pytest.mark.parametrize("arg", ["3", "''", "None"])
def test_cli_does_not_forward_the_policys_exit_code(tmp_path, arg):
    r = _test(tmp_path, EXIT_PREDICT.format(arg=arg))
    assert r.exit_code == 1, r.output
    assert r.stdout.splitlines()[-1] == "FAIL"


def test_cli_prints_exit_text_escaped_under_a_narrow_charset(tmp_path):
    r = _test(tmp_path, EXIT_PREDICT.format(arg="'bye \\U0001F600'"), charset="cp1252")
    assert r.exit_code == 1, r.output
    assert "  SystemExit: bye \\U0001f600" in r.stdout.splitlines()
    assert r.stdout.splitlines()[-1] == "FAIL"


def test_cli_system_exit_in_close_prints_close_failed(tmp_path):
    r = _test(tmp_path, GOOD_PREDICT + "    def close(self):\n        raise SystemExit(0)\n")
    assert r.exit_code == 1, r.output
    lines = r.stdout.splitlines()
    assert lines.index("close failed: policy_error") < len(lines) - 1
    assert lines[lines.index("close failed: policy_error") + 1] == "  SystemExit: 0"
    assert lines[-1] == "FAIL"


def test_cli_close_exception_stays_ignored(tmp_path):
    r = _test(tmp_path, GOOD_PREDICT + "    def close(self):\n        raise RuntimeError('x')\n")
    assert r.exit_code == 0, r.output
    assert "close failed" not in r.stdout
    assert r.stdout.splitlines()[-1] == "PASS"


def test_cli_system_exit_at_import_is_bad_entrypoint(tmp_path):
    bundle = _bundle(tmp_path, "import sys\nsys.exit(0)\n")
    r = CliRunner().invoke(cli, ["test", str(bundle), "--episodes", "1", "--steps", "1"])
    assert r.exit_code == 1, r.output
    assert "bad_entrypoint" in r.stderr
    assert "SystemExit(0)" in r.stderr
    assert r.stdout.splitlines()[-1] == "FAIL"


def test_cli_validate_and_package_report_an_import_exit_as_invalid(tmp_path):
    bundle = _bundle(tmp_path, "import sys\nsys.exit(0)\n")
    r = CliRunner().invoke(cli, ["validate", str(bundle)])
    assert r.exit_code == 1, r.output
    assert "[bad_entrypoint]" in r.stderr
    r = CliRunner().invoke(cli, ["package", str(bundle), "--out", str(tmp_path / "dist")])
    assert r.exit_code == 1, r.output
    assert "[bad_entrypoint]" in r.stderr
    assert not (tmp_path / "dist" / "code.zip").exists()


def test_cli_keyboard_interrupt_still_aborts(tmp_path):
    r = _test(tmp_path, "    def predict(self, observation):\n        raise KeyboardInterrupt\n")
    assert r.exit_code == 1, r.output
    assert "Aborted!" in r.output
    assert "PASS" not in r.stdout
