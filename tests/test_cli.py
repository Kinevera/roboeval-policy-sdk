import shutil
from importlib import resources as ilr
from pathlib import Path

import pytest
from click.testing import CliRunner

from roboeval_policy_sdk.cli.main import cli
from tests.test_validator import make_bundle


def test_init_then_validate_then_test_then_package(tmp_path):
    runner = CliRunner()
    bundle = tmp_path / "sub"

    r = runner.invoke(cli, ["init", str(bundle)])
    assert r.exit_code == 0, r.output
    assert (bundle / "policy.py").is_file() and (bundle / "submission.yaml").is_file()

    r = runner.invoke(cli, ["validate", str(bundle)])
    assert r.exit_code == 0, r.output

    r = runner.invoke(cli, ["test", str(bundle), "--episodes", "1", "--steps", "2"])
    assert r.exit_code == 0, r.output
    assert "PASS" in r.output

    r = runner.invoke(cli, ["package", str(bundle), "--out", str(tmp_path / "dist")])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "dist" / "code.zip").is_file()
    assert (tmp_path / "dist" / "SHA256SUMS").is_file()


def test_init_refuses_nonempty_directory(tmp_path):
    """A tool error (exit 2): exit 1 is reserved for validation issues and contract FAIL."""
    (tmp_path / "x").write_text("occupied")
    r = CliRunner().invoke(cli, ["init", str(tmp_path)])
    assert r.exit_code == 2, r.output
    assert "Traceback" not in r.output
    assert "error:" in r.stderr
    assert isinstance(r.exception, SystemExit)


def test_init_scaffolds_into_an_existing_empty_directory(tmp_path):
    empty = tmp_path / "sub"
    empty.mkdir()
    r = CliRunner().invoke(cli, ["init", str(empty)])
    assert r.exit_code == 0, r.output
    assert (empty / "policy.py").is_file() and (empty / "resources").is_dir()


def test_init_refuses_an_existing_file(tmp_path):
    """A file where a bundle directory should go is a usage error, not a traceback."""
    occupied = tmp_path / "policy.py"
    occupied.write_text("occupied")
    r = CliRunner().invoke(cli, ["init", str(occupied)])
    assert r.exit_code == 2, r.output
    assert "Traceback" not in r.output
    assert isinstance(r.exception, SystemExit)


def test_init_refuses_an_existing_file_spelled_with_a_trailing_slash(tmp_path):
    """click's own stat fails with ENOTDIR here, so its file_okay check never runs."""
    occupied = tmp_path / "policy.py"
    occupied.write_text("occupied")
    r = CliRunner().invoke(cli, ["init", f"{occupied}/"])
    assert r.exit_code == 2, r.output
    assert "Traceback" not in r.output
    assert isinstance(r.exception, SystemExit)


def test_init_refuses_a_path_below_an_existing_file(tmp_path):
    """Path.exists() swallows ENOTDIR and returns False, so only mkdir finds this one."""
    occupied = tmp_path / "policy.py"
    occupied.write_text("occupied")
    r = CliRunner().invoke(cli, ["init", str(occupied / "sub")])
    assert r.exit_code == 2, r.output
    assert "Traceback" not in r.output
    assert isinstance(r.exception, SystemExit)


def test_init_ignores_bytecode_caches_beside_the_template(tmp_path):
    """pip byte-compiles on install, so an installed template dir can hold a __pycache__/."""
    template = Path(str(ilr.files("roboeval_policy_sdk.cli").joinpath("_templates/basic")))
    cache = template / "__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "policy.cpython-312.pyc").write_bytes(b"\x00")
    try:
        r = CliRunner().invoke(cli, ["init", str(tmp_path / "sub")])
    finally:
        shutil.rmtree(cache, ignore_errors=True)

    assert r.exit_code == 0, r.output
    assert (tmp_path / "sub" / "policy.py").is_file()
    assert not (tmp_path / "sub" / "__pycache__").exists()


def test_init_template_subclasses_the_optional_base(tmp_path):
    """The quickstarter reads the contract off the base, and still passes the contract test."""
    runner = CliRunner()
    bundle = tmp_path / "sub"
    r = runner.invoke(cli, ["init", str(bundle)])
    assert r.exit_code == 0, r.output
    assert "class Policy(sdk.Policy)" in (bundle / "policy.py").read_text()

    r = runner.invoke(cli, ["test", str(bundle), "--episodes", "1", "--steps", "2"])
    assert r.exit_code == 0, r.output
    assert "PASS" in r.output


def test_validate_fails_on_broken_bundle(tmp_path):
    bundle = tmp_path / "sub"
    bundle.mkdir()
    (bundle / "submission.yaml").write_text("nope: true\n")
    r = CliRunner().invoke(cli, ["validate", str(bundle)])
    assert r.exit_code == 1


def test_image_mode_reports_pending(tmp_path):
    runner = CliRunner()
    bundle = tmp_path / "sub"
    runner.invoke(cli, ["init", str(bundle)])
    r = runner.invoke(cli, ["test", str(bundle), "--image"])
    assert r.exit_code == 2
    assert "runtime image" in r.output


def test_test_reports_why_the_policy_failed_to_load(tmp_path):
    """A load failure ends the run before any episode; FAIL alone would not say why."""
    runner = CliRunner()
    bundle = tmp_path / "sub"
    runner.invoke(cli, ["init", str(bundle)])
    (bundle / "policy.py").write_text(
        "class Policy:\n"
        "    def __init__(self, resources_dir, device):\n"
        "        raise RuntimeError('no weights found')\n"
        "    def reset(self, seed=None): pass\n"
        "    def predict(self, observation): return None\n")

    r = runner.invoke(cli, ["test", str(bundle), "--episodes", "1", "--steps", "1"])
    assert r.exit_code == 1, r.output
    assert "policy_error" in r.output
    assert "no weights found" in r.output
    assert "FAIL" in r.output


FACTORY_POLICY_SRC = """\
import numpy as np


class _Policy:
    def __init__(self, model_directory_path, budget):
        assert budget.predict_seconds > 0
        self.model_directory_path = model_directory_path

    def reset(self, seed=None):
        pass

    def predict(self, observation):
        return np.zeros(16, dtype=np.float32)


def create_policy(model_directory_path, budget):
    return _Policy(model_directory_path, budget)
"""


def _use_factory_entrypoint(bundle: Path, source: str) -> None:
    (bundle / "policy.py").write_text(source)
    manifest = bundle / "submission.yaml"
    manifest.write_text(
        manifest.read_text().replace("entrypoint: policy:Policy",
                                     "entrypoint: policy:create_policy"))


def test_test_runs_a_factory_function_entrypoint(tmp_path):
    """A factory function, spelled a partner platform's way, is a first-class entrypoint."""
    runner = CliRunner()
    bundle = tmp_path / "sub"
    runner.invoke(cli, ["init", str(bundle)])
    _use_factory_entrypoint(bundle, FACTORY_POLICY_SRC)

    r = runner.invoke(cli, ["test", str(bundle), "--episodes", "1", "--steps", "2"])
    assert r.exit_code == 0, r.output
    assert "PASS" in r.output

    r = runner.invoke(cli, ["validate", str(bundle)])
    assert r.exit_code == 0, r.output


def test_test_reports_a_factory_that_returns_nothing_as_bad_entrypoint(tmp_path):
    """A factory that forgets to return is the participant's FAIL, with a verdict to name it."""
    runner = CliRunner()
    bundle = tmp_path / "sub"
    runner.invoke(cli, ["init", str(bundle)])
    _use_factory_entrypoint(
        bundle, "def create_policy(model_directory_path, budget):\n    return None\n")

    r = runner.invoke(cli, ["test", str(bundle), "--episodes", "1", "--steps", "1"])
    assert r.exit_code == 1, r.output
    assert "bad_entrypoint" in r.output
    # The message must name the real defect, not the missing reset() it leads to.
    assert "entrypoint returned None instead of a policy" in r.output
    assert "FAIL" in r.output
    assert "Traceback" not in r.output


def test_test_reports_harness_fault_as_clean_tool_error(tmp_path):
    """A bad manifest is a tool error (exit 2), never a traceback the participant must read."""
    runner = CliRunner()
    bundle = tmp_path / "sub"
    runner.invoke(cli, ["init", str(bundle)])
    (bundle / "submission.yaml").write_text(
        "schema_version: 1\npolicy_api: openarm-v1\nentrypoint: policy:Policy\n"
        "runtime_profile: pytorch-general\nresources: []\nsurprise: true\n")

    r = runner.invoke(cli, ["test", str(bundle), "--episodes", "1", "--steps", "1"])
    assert r.exit_code == 2, r.output
    assert "error:" in r.stderr
    assert "Traceback" not in r.output
    assert isinstance(r.exception, SystemExit)


def test_test_reports_an_unreadable_fixture_as_a_tool_error(tmp_path):
    """A corrupt .npz is the harness's problem (exit 2) and must not advise `allow_pickle`."""
    runner = CliRunner()
    bundle = tmp_path / "sub"
    runner.invoke(cli, ["init", str(bundle)])
    fixture = tmp_path / "broken.npz"
    fixture.write_bytes(b"not an npz at all")

    r = runner.invoke(cli, ["test", str(bundle), "--fixture", str(fixture)])
    assert r.exit_code == 2, r.output
    assert "error:" in r.stderr
    assert "Traceback" not in r.output
    assert "allow_pickle" not in r.output
    assert isinstance(r.exception, SystemExit)


def test_test_blames_the_participant_for_an_unloadable_entrypoint(tmp_path):
    """A broken policy.py is a FAIL (exit 1) with a verdict — not the exit 2 of a tool fault."""
    runner = CliRunner()
    bundle = tmp_path / "sub"
    runner.invoke(cli, ["init", str(bundle)])
    (bundle / "policy.py").write_text("raise RuntimeError('boom at import')\n")

    r = runner.invoke(cli, ["test", str(bundle), "--episodes", "1", "--steps", "1"])
    assert r.exit_code == 1, r.output
    assert "bad_entrypoint" in r.stderr
    assert "boom at import" in r.stderr
    assert "FAIL" in r.stdout
    assert "Traceback" not in r.output


@pytest.mark.parametrize("option", ["--episodes", "--steps"])
def test_test_refuses_a_run_of_nothing(option, tmp_path):
    """A run with no episodes (or no steps) tested nothing; it must not print PASS."""
    runner = CliRunner()
    bundle = tmp_path / "sub"
    runner.invoke(cli, ["init", str(bundle)])
    r = runner.invoke(cli, ["test", str(bundle), option, "0"])
    assert r.exit_code == 2, r.output
    assert "PASS" not in r.output


def test_validate_reports_an_unreadable_file_as_a_tool_error(tmp_path, monkeypatch):
    """An I/O fault reaching sha256_file is exit 2, not an OSError traceback."""
    bundle = make_bundle(tmp_path)

    def boom(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("roboeval_policy_sdk.submission.validator.sha256_file", boom)
    r = CliRunner().invoke(cli, ["validate", str(bundle)])
    assert r.exit_code == 2, r.output
    assert "error:" in r.stderr
    assert "Traceback" not in r.output


def test_package_reports_an_unreadable_file_as_a_tool_error(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path)

    def boom(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("roboeval_policy_sdk.submission.packager.sha256_file", boom)
    r = CliRunner().invoke(cli, ["package", str(bundle), "--out", str(tmp_path / "dist")])
    assert r.exit_code == 2, r.output
    assert "error:" in r.stderr
    assert "Traceback" not in r.output


def test_validate_findings_go_to_stderr_so_stdout_stays_pipeable(tmp_path):
    bundle = tmp_path / "sub"
    bundle.mkdir()
    (bundle / "submission.yaml").write_text("nope: true\n")
    r = CliRunner().invoke(cli, ["validate", str(bundle)])
    assert r.exit_code == 1
    assert "[manifest]" in r.stderr
    assert r.stdout == ""


def _code_v1_bundle(tmp_path):
    bundle = make_bundle(tmp_path)
    manifest = (bundle / "submission.yaml").read_text()
    (bundle / "submission.yaml").write_text(
        manifest.replace("policy_api: openarm-v1", "policy_api: openarm-code-v1"))
    return bundle


def test_validate_and_package_a_code_v1_bundle(tmp_path):
    runner = CliRunner()
    bundle = _code_v1_bundle(tmp_path)
    r = runner.invoke(cli, ["validate", str(bundle)])
    assert r.exit_code == 0, r.output
    assert "OK: bundle is valid" in r.output
    out = tmp_path / "dist"
    r = runner.invoke(cli, ["package", str(bundle), "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert (out / "code.zip").is_file() and (out / "SHA256SUMS").is_file()
    assert "code.zip sha256:" in r.output


def _stderr_is_a_tool_error(r):
    assert r.exit_code == 2, r.output
    assert "error:" in r.stderr
    assert "'openarm-v1'" in r.stderr and "'openarm-code-v1'" in r.stderr
    assert "Traceback" not in r.output + r.stderr
    assert "PASS" not in r.output


def test_test_refuses_an_openarm_v1_fixture_for_a_code_v1_bundle(tmp_path):
    from roboeval_policy_sdk.fixtures.format import save_fixture
    from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture

    fixture = tmp_path / "v1.npz"
    save_fixture(make_synthetic_fixture(1, 1), fixture)
    bundle = _code_v1_bundle(tmp_path)
    r = CliRunner().invoke(cli, ["test", str(bundle), "--fixture", str(fixture)])
    _stderr_is_a_tool_error(r)


def test_test_refuses_a_code_v1_fixture_for_an_openarm_v1_bundle(tmp_path):
    from tests._codev1 import write_code_v1_npz

    fixture = tmp_path / "code.npz"
    write_code_v1_npz(fixture, n_steps=1)
    bundle = make_bundle(tmp_path)
    r = CliRunner().invoke(cli, ["test", str(bundle), "--fixture", str(fixture)])
    _stderr_is_a_tool_error(r)


def test_test_without_a_synthetic_fixture_for_the_api_is_a_tool_error(tmp_path, monkeypatch):
    import dataclasses

    from roboeval_policy_sdk.abi.registry import get_policy_api
    from roboeval_policy_sdk.cli import main as cli_main

    real = get_policy_api("openarm-v1")
    monkeypatch.setattr(
        cli_main, "get_policy_api",
        lambda name: dataclasses.replace(real, synthetic_fixture=None))
    r = CliRunner().invoke(cli, ["test", str(make_bundle(tmp_path))])
    assert r.exit_code == 2, r.output
    assert "pass --fixture" in r.stderr
    assert "Traceback" not in r.output + r.stderr


# ---------------------------------------------------------------------------------------
# roboeval-sdk test on openarm-code-v1 fixtures (issue #4)
# ---------------------------------------------------------------------------------------
def _saved_fixture(tmp_path, api, name="fx.npz"):
    from roboeval_policy_sdk.fixtures.format import save_fixture
    from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture

    path = tmp_path / name
    save_fixture(make_synthetic_fixture(1, 2, policy_api=api), path)
    return path


def test_code_v1_bundle_passes_on_the_synthetic_fixture(tmp_path):
    bundle = _code_v1_bundle(tmp_path)
    r = CliRunner().invoke(cli, ["test", str(bundle), "--episodes", "1", "--steps", "2"])
    assert r.exit_code == 0, r.output + r.stderr
    assert "PASS" in r.output
    assert "pass --fixture" not in r.output + r.stderr
    assert "episode 0 (seed=0): 2 steps, ok" in r.output


def test_code_v1_bundle_passes_on_a_saved_synthetic_fixture(tmp_path):
    bundle = _code_v1_bundle(tmp_path)
    fixture = _saved_fixture(tmp_path, "openarm-code-v1")
    r = CliRunner().invoke(cli, ["test", str(bundle), "--fixture", str(fixture)])
    assert r.exit_code == 0, r.output + r.stderr
    assert "PASS" in r.output


@pytest.mark.parametrize("bundle_api, fixture_api", [
    ("openarm-code-v1", "openarm-v1"), ("openarm-v1", "openarm-code-v1")])
def test_test_refuses_a_fixture_of_the_other_policy_api(tmp_path, bundle_api, fixture_api):
    bundle = _code_v1_bundle(tmp_path) if bundle_api == "openarm-code-v1" else make_bundle(tmp_path)
    marker = tmp_path / "imported.marker"
    policy = bundle / "policy.py"
    policy.write_text(f"open({str(marker)!r}, 'w').close()\n" + policy.read_text())
    # the manifest digest covers resources only, so the edited policy.py is still a valid bundle
    fixture = _saved_fixture(tmp_path, fixture_api)
    r = CliRunner().invoke(cli, ["test", str(bundle), "--fixture", str(fixture)])
    assert r.exit_code == 2, r.output + r.stderr
    assert "error:" in r.stderr
    assert bundle_api in r.stderr and fixture_api in r.stderr
    assert "PASS" not in r.output
    assert "Traceback" not in r.output + r.stderr
    assert not marker.exists()


@pytest.mark.parametrize("suffix", ["_depth", "_K", "_T"])
def test_test_reports_a_missing_code_v1_member_as_a_tool_error(tmp_path, suffix):
    import numpy as np

    fixture = _saved_fixture(tmp_path, "openarm-code-v1")
    with np.load(fixture, allow_pickle=False) as data:
        members = {k: data[k] for k in data.files if k != f"ep0_front{suffix}"}
    np.savez_compressed(fixture, **members)
    r = CliRunner().invoke(cli, ["test", str(_code_v1_bundle(tmp_path)), "--fixture", str(fixture)])
    assert r.exit_code == 2, r.output + r.stderr
    assert "unreadable fixture" in r.stderr
    assert "Traceback" not in r.output + r.stderr


def test_test_reports_infinite_depth_in_a_fixture_as_a_tool_error(tmp_path):
    import numpy as np

    fixture = _saved_fixture(tmp_path, "openarm-code-v1")
    with np.load(fixture, allow_pickle=False) as data:
        members = {k: data[k] for k in data.files}
    members["ep0_front_depth"][0, 100, 100] = np.inf
    np.savez_compressed(fixture, **members)
    r = CliRunner().invoke(cli, ["test", str(_code_v1_bundle(tmp_path)), "--fixture", str(fixture)])
    assert r.exit_code == 2, r.output + r.stderr
    assert "NaN or infinite" in r.stderr and "depth" in r.stderr
    assert "PASS" not in r.output
    assert "Traceback" not in r.output + r.stderr


@pytest.mark.parametrize("kind", ["corrupt_deflate", "unsupported_method", "encrypted_member",
                                  "lzma_bad_properties", "lzma_corrupt_body"])
def test_test_reports_an_undecodable_fixture_member_as_a_tool_error(tmp_path, kind):
    from tests.test_fixtures import _undecodable

    fixture = _undecodable(tmp_path, kind)
    r = CliRunner().invoke(cli, ["test", str(_code_v1_bundle(tmp_path)), "--fixture", str(fixture)])
    assert r.exit_code == 2, r.output + r.stderr
    assert "unreadable fixture" in r.stderr
    assert "Traceback" not in r.output + r.stderr
    assert isinstance(r.exception, SystemExit)
