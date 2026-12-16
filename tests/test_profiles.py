import re
from importlib import resources

import pytest
from click.testing import CliRunner

from roboeval_policy_sdk.cli.main import cli
from roboeval_policy_sdk.profiles.registry import get_profile, list_profiles


def test_registered_profiles():
    assert set(list_profiles()) == {"groot-n17", "lerobot", "numpy", "pytorch-general"}


def test_profiles_not_frozen_yet_and_have_no_image():
    for name in list_profiles():
        p = get_profile(name)
        assert p.frozen is False and p.image is None and p.python == "3.11"


def test_unknown_profile_raises():
    with pytest.raises(KeyError):
        get_profile("nope")


def test_validator_now_accepts_known_profile(tmp_path):
    from roboeval_policy_sdk.submission.validator import validate_bundle
    from tests.test_validator import make_bundle
    issues = validate_bundle(make_bundle(tmp_path))
    assert issues == []  # unknown_profile gone: pytorch-general is registered


def _bundle_naming(tmp_path, profile):
    from tests.test_validator import make_bundle
    bundle = make_bundle(tmp_path)
    manifest = bundle / "submission.yaml"
    text = manifest.read_text()
    assert "runtime_profile: pytorch-general" in text
    manifest.write_text(text.replace("runtime_profile: pytorch-general", f"runtime_profile: {profile}"))
    return bundle


def test_numpy_profile_pins_the_numpy_range():
    p = get_profile("numpy")
    assert p.name == "numpy"
    assert p.python == "3.11"
    assert p.packages == {"numpy": ">=1.26,<3"}
    assert p.frozen is False
    assert p.image is None
    assert isinstance(p.display_name, str) and p.display_name


def test_profile_names_fit_the_upload_form_and_their_file_names():
    from roboeval_policy_sdk.profiles.registry import tomllib
    data_dir = resources.files("roboeval_policy_sdk.profiles").joinpath("data")
    files = [e for e in data_dir.iterdir() if e.name.endswith(".toml")]
    assert files
    for entry in files:
        name = tomllib.loads(entry.read_text(encoding="utf-8"))["profile"]["name"]
        assert entry.name == f"{name}.toml"
    for name in list_profiles():
        assert re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name)


_CLAUSE = re.compile(r"^(==|!=|>=|<=|>|<|~=)\d+(\.\d+)*(\.\*)?$")


def test_profile_package_values_follow_the_value_grammar():
    for name in list_profiles():
        p = get_profile(name)
        for dist, value in p.packages.items():
            clauses = value.replace(" ", "").split(",")
            assert all(_CLAUSE.match(c) for c in clauses), (name, dist, value)
            if p.frozen:
                assert len(clauses) == 1, (name, dist, value)
                assert clauses[0].startswith("=="), (name, dist, value)
                assert "*" not in clauses[0], (name, dist, value)


def test_validator_accepts_the_numpy_profile(tmp_path):
    from roboeval_policy_sdk.submission.validator import validate_bundle
    assert validate_bundle(_bundle_naming(tmp_path, "numpy")) == []


def test_cli_validate_accepts_the_numpy_profile(tmp_path):
    r = CliRunner().invoke(cli, ["validate", str(_bundle_naming(tmp_path, "numpy"))])
    assert r.exit_code == 0, r.output
    assert "OK: bundle is valid" in r.stdout


def test_validator_rejects_an_unknown_profile_and_lists_the_known_ones(tmp_path):
    from roboeval_policy_sdk.submission.validator import validate_bundle
    issues = validate_bundle(_bundle_naming(tmp_path, "nope"))
    assert [i.code for i in issues] == ["unknown_profile"]
    assert "'nope'" in issues[0].message
    for name in list_profiles():
        assert name in issues[0].message
    assert "numpy" in issues[0].message


def test_cli_validate_rejects_an_unknown_profile(tmp_path):
    r = CliRunner().invoke(cli, ["validate", str(_bundle_naming(tmp_path, "nope"))])
    assert r.exit_code == 1
    assert "[unknown_profile]" in r.stderr
    assert r.stdout == ""


def test_profile_docs_list_every_profile():
    from pathlib import Path
    doc = Path(__file__).resolve().parents[1] / "docs" / "runtime-profiles.md"
    text = doc.read_text(encoding="utf-8")
    for name in list_profiles():
        assert f"`{name}`" in text
    assert ">=1.26,<3" in text


def test_package_does_not_refuse_an_unknown_profile(tmp_path):
    bundle = _bundle_naming(tmp_path, "nope")
    out = tmp_path / "dist"
    r = CliRunner().invoke(cli, ["package", str(bundle), "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert (out / "code.zip").is_file()


def test_validator_shows_the_registry_import_error_not_an_unbound_name(tmp_path, monkeypatch):
    import sys

    from roboeval_policy_sdk.submission.validator import validate_bundle
    from tests.test_validator import make_bundle

    # A registry that cannot be imported is a broken install, not an unknown profile: the
    # import's own error reaches the caller (it used to end in an UnboundLocalError).
    monkeypatch.setitem(sys.modules, "roboeval_policy_sdk.profiles.registry", None)
    with pytest.raises(ImportError) as info:
        validate_bundle(make_bundle(tmp_path), check_entrypoint_import=False)
    assert "roboeval_policy_sdk.profiles.registry" in str(info.value)


def test_validator_shows_a_key_error_of_the_registry_import_not_an_unbound_name(tmp_path, monkeypatch):
    import importlib.abc
    import importlib.util
    import sys

    from roboeval_policy_sdk.submission.validator import validate_bundle
    from tests.test_validator import make_bundle

    name = "roboeval_policy_sdk.profiles.registry"

    class _Loader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            raise KeyError("display_name")  # what a profile file without a key does at import

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == name:
                return importlib.util.spec_from_loader(fullname, _Loader())
            return None

    monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_Finder(), *sys.meta_path])
    with pytest.raises(KeyError) as info:
        validate_bundle(make_bundle(tmp_path), check_entrypoint_import=False)
    assert info.value.args == ("display_name",)
