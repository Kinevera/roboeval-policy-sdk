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

