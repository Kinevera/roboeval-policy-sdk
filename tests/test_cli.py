import shutil
from importlib import resources as ilr
from pathlib import Path

from click.testing import CliRunner

from roboeval_policy_sdk.cli.main import cli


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
    (tmp_path / "x").write_text("occupied")
    r = CliRunner().invoke(cli, ["init", str(tmp_path)])
    assert r.exit_code != 0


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
    assert "error:" in r.output
    assert "Traceback" not in r.output
    assert isinstance(r.exception, SystemExit)
