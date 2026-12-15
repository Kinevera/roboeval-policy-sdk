"""roboeval-sdk test prints one self-verdict line per episode (issue #2)."""
from click.testing import CliRunner

from roboeval_policy_sdk.cli.main import cli

HEADER = "import numpy as np\n\n\nclass Policy:\n" \
         "    def __init__(self, resources_dir, device):\n        self.n = 0\n" \
         "    def reset(self, seed=None):\n        self.n = 0\n"
GOOD_PREDICT = "    def predict(self, observation):\n        self.n += 1\n" \
               "        return np.zeros(16, dtype=np.float32)\n"


def _run(tmp_path, body, *args):
    runner = CliRunner()
    bundle = tmp_path / "sub"
    assert runner.invoke(cli, ["init", str(bundle)]).exit_code == 0
    (bundle / "policy.py").write_text(HEADER + body)
    return runner.invoke(cli, ["test", str(bundle), "--episodes", "2", "--steps", "3", *args])


def _sv_lines(output):
    return [ln for ln in output.splitlines() if ln.startswith("  self-verdict:")]


def test_cli_prints_one_self_verdict_line_per_episode(tmp_path):
    r = _run(tmp_path, GOOD_PREDICT +
             "    def verdict(self):\n"
             "        return {'outcome': 'done', 'reason': 'placed it'} if self.n >= 2 else None\n")
    assert r.exit_code == 0, r.output
    assert _sv_lines(r.output) == ["  self-verdict: done at step 1: placed it"] * 2
    lines = r.output.splitlines()
    i = lines.index("  self-verdict: done at step 1: placed it")
    assert lines[i - 1].startswith("episode 0 ")
    assert "PASS" in r.output


def test_cli_template_policy_reports_absent(tmp_path):
    runner = CliRunner()
    bundle = tmp_path / "sub"
    runner.invoke(cli, ["init", str(bundle)])
    r = runner.invoke(cli, ["test", str(bundle), "--episodes", "2", "--steps", "2"])
    assert r.exit_code == 0, r.output
    assert _sv_lines(r.output) == ["  self-verdict: absent"] * 2
    assert "  report:" not in r.output


def test_cli_malformed_and_error_statuses(tmp_path):
    r = _run(tmp_path, GOOD_PREDICT + "    def verdict(self):\n        return 'done'\n")
    assert _sv_lines(r.output) == ["  self-verdict: malformed"] * 2 and r.exit_code == 0
    r = _run(tmp_path / "b", GOOD_PREDICT + "    def verdict(self):\n        raise RuntimeError('x')\n")
    assert _sv_lines(r.output) == ["  self-verdict: error"] * 2 and r.exit_code == 0


def test_cli_prints_a_report_line_only_when_the_report_was_refused(tmp_path):
    r = _run(tmp_path, GOOD_PREDICT +
             "    def episode_report(self):\n        return {'pad': 'x' * 1048566}\n")
    assert r.exit_code == 0, r.output
    assert [ln for ln in r.output.splitlines() if ln.startswith("  report:")] == [
        "  report: too_large (1048577 bytes)"] * 2
    r = _run(tmp_path / "b", GOOD_PREDICT +
             "    def episode_report(self):\n        return {'x': float('nan')}\n")
    assert "  report: not_json" in r.output.splitlines()
    r = _run(tmp_path / "c", GOOD_PREDICT + "    def episode_report(self):\n        return {}\n")
    assert "  report:" not in r.output


def test_cli_reason_with_newlines_and_surrogates_stays_one_line(tmp_path):
    r = _run(tmp_path, GOOD_PREDICT +
             "    def verdict(self):\n"
             "        return {'outcome': 'failed', 'reason': 'a\\nb\\u2028c\\ud800d'}\n")
    assert r.exit_code == 0, r.output
    assert "Traceback" not in r.output
    assert _sv_lines(r.output) == ["  self-verdict: failed at step 0: abcd"] * 2


def test_cli_fail_is_unchanged_by_a_done_self_verdict(tmp_path):
    r = _run(tmp_path,
             "    def predict(self, observation):\n        self.n += 1\n"
             "        return np.zeros(16 if self.n < 3 else 7, dtype=np.float32)\n"
             "    def verdict(self):\n        return {'outcome': 'done', 'reason': 'sure'}\n")
    assert r.exit_code == 1, r.output
    assert "FAIL" in r.output and "wrong_shape" in r.output
    assert _sv_lines(r.output) == ["  self-verdict: done at step 0: sure"] * 2


def _bundle(tmp_path, body):
    bundle = tmp_path / "sub"
    assert CliRunner().invoke(cli, ["init", str(bundle)]).exit_code == 0
    (bundle / "policy.py").write_text(HEADER + body, encoding="utf-8")
    return ["test", str(bundle), "--episodes", "1", "--steps", "2"]


def test_cli_reason_the_stdout_encoding_cannot_represent_is_escaped_not_a_crash(tmp_path):
    reason = "ok \U0001F600 café"
    args = _bundle(tmp_path, GOOD_PREDICT + "    def verdict(self):\n"
                   f"        return {{'outcome': 'done', 'reason': {reason!r}}}\n")
    r = CliRunner(charset="cp1252").invoke(cli, args)
    assert r.exception is None or isinstance(r.exception, SystemExit), r.exception
    assert r.exit_code == 0 and r.output.splitlines()[-1] == "PASS"
    assert _sv_lines(r.output) == ["  self-verdict: done at step 0: ok \\U0001f600 café"]
    r = CliRunner().invoke(cli, args)  # a UTF-8 terminal shows it unchanged
    assert r.exit_code == 0
    assert _sv_lines(r.output) == [f"  self-verdict: done at step 0: {reason}"]


def test_cli_reason_is_escaped_for_latin1_and_ascii_streams(tmp_path):
    args = _bundle(tmp_path, GOOD_PREDICT + "    def verdict(self):\n"
                   "        return {'outcome': 'done', 'reason': 'x \\U0001F600 \\u4e2d'}\n")
    for charset in ("latin-1", "ascii"):
        r = CliRunner(charset=charset).invoke(cli, args)
        assert r.exit_code == 0 and r.output.splitlines()[-1] == "PASS", (charset, r.output)
        assert _sv_lines(r.output) == ["  self-verdict: done at step 0: x \\U0001f600 \\u4e2d"]


def test_cli_failing_run_with_unencodable_error_text_ends_with_fail_not_a_traceback(tmp_path):
    args = _bundle(tmp_path, "    def predict(self, observation):\n"
                   "        raise RuntimeError('boom \\U0001F600')\n")
    r = CliRunner(charset="cp1252").invoke(cli, args)
    assert r.exception is None or isinstance(r.exception, SystemExit), r.exception
    assert r.exit_code == 1 and r.output.splitlines()[-1] == "FAIL"
    assert "boom \\U0001f600" in r.output


def test_cli_failing_run_with_a_lone_surrogate_in_the_error_ends_with_fail(tmp_path):
    args = _bundle(tmp_path, "    def predict(self, observation):\n"
                   "        raise RuntimeError('boom \\ud800')\n")
    r = CliRunner().invoke(cli, args)
    assert r.exception is None or isinstance(r.exception, SystemExit), r.exception
    assert r.exit_code == 1 and r.output.splitlines()[-1] == "FAIL"


def test_cli_prints_the_report_error_line_when_episode_report_raises(tmp_path):
    r = _run(tmp_path, GOOD_PREDICT + "    def episode_report(self):\n        raise RuntimeError('no')\n")
    assert r.exit_code == 0, r.output
    lines = r.output.splitlines()
    assert lines.count("  report: error") == 2
    assert lines[-1] == "PASS"
