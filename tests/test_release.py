"""Release 0.2.0: the version has one source, both Policy APIs are supported."""
import importlib.metadata

import roboeval_policy_sdk
from roboeval_policy_sdk.abi.registry import SUPPORTED_POLICY_APIS


def test_package_version_is_0_2_0():
    assert roboeval_policy_sdk.__version__ == "0.2.0"
    assert importlib.metadata.version("roboeval-policy-sdk") == roboeval_policy_sdk.__version__


def test_both_policy_apis_are_supported():
    assert SUPPORTED_POLICY_APIS == ("openarm-v1", "openarm-code-v1")
