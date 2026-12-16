"""Release 0.2.0: the version has one source, both Policy APIs are supported."""
import importlib.metadata
import re
from pathlib import Path

import roboeval_policy_sdk
from roboeval_policy_sdk.abi.registry import SUPPORTED_POLICY_APIS


def test_package_version_is_0_2_0():
    assert roboeval_policy_sdk.__version__ == "0.2.0"
    assert importlib.metadata.version("roboeval-policy-sdk") == roboeval_policy_sdk.__version__


def test_both_policy_apis_are_supported():
    assert SUPPORTED_POLICY_APIS == ("openarm-v1", "openarm-code-v1")


ROOT = Path(__file__).parents[1]


def _changelog_sections():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    new, old = text.split("## [0.1.0]", 1)
    assert "## [0.2.0]" in new
    return new, old


def test_changelog_lists_the_release_and_its_issues():
    new, _ = _changelog_sections()
    for ref in ("#1", "#2", "#3", "#4"):
        assert re.search(rf"{ref}(?!\d)", new), ref
    assert "openarm-code-v1" in new
    assert "numpy" in new


def _read(*parts):
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


def test_policy_api_decision_is_recorded():
    adr = _read("docs", "adr", "0003-policy-api-openarm-code-v1.md")
    assert "2026-11-27" in adr and "Status: Accepted" in adr
    assert "0003-policy-api-openarm-code-v1.md" in _read("docs", "adr", "README.md")
    context = _read("CONTEXT.md")
    assert "## Recorded decisions" in context
    assert "ADR-0003" in context and "openarm-code-v1" in context and "2026-11-27" in context


def test_adr_records_the_loose_points_of_the_frozen_validator():
    adr = _read("docs", "adr", "0003-policy-api-openarm-code-v1.md")
    for token in ("camera_to_base", "-0.0", "str` subclass"):
        assert token in adr, token


def test_context_records_the_release_decisions():
    context = _read("CONTEXT.md")
    for token in ("`v0.2.0`", "`__version__`", "git archive"):
        assert token in context, token


def test_readme_states_the_supported_policy_apis_and_points_to_the_decision():
    readme = _read("README.md")
    section = readme.split("## Policy APIs", 1)[1].split("\n## ", 1)[0]
    for name in SUPPORTED_POLICY_APIS:
        assert f"`{name}`" in section, name
    assert "0.2.0" in readme and "2026-11-27" in readme
    assert "(docs/adr/0003-policy-api-openarm-code-v1.md)" in readme
    assert "(CHANGELOG.md)" in readme


def test_readme_installs_from_the_release_tag():
    readme = _read("README.md")
    assert "git+https://github.com/Kinevera/roboeval-policy-sdk@v0.2.0" in readme
    assert not re.search(r"^\s*pip install roboeval-policy-sdk\s*$", readme, re.MULTILINE)
