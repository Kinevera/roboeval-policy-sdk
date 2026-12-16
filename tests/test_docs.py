import dataclasses
import re
from pathlib import Path

from roboeval_policy_sdk import Verdict
from roboeval_policy_sdk.abi.openarm_code_v1 import BASE_FRAME
from roboeval_policy_sdk.abi.registry import SUPPORTED_POLICY_APIS
from roboeval_policy_sdk.observation import CodeObservation

ROOT = Path(__file__).parents[1]
DOC = ROOT / "docs" / "openarm-code-v1.md"
# Roots of machine-specific absolute paths, spelled in pieces so this file holds none itself.
_ROOTS = "|".join(["/" + "home/", "/" + "mnt/", "/" + "root/", "/" + "Users/", r"[A-Z]:\\"])
ABSOLUTE_PATH = re.compile(rf"(^|[\s`(])({_ROOTS})")


def test_code_v1_doc_mentions_every_field_and_verdict():
    text = DOC.read_text(encoding="utf-8")
    for field in dataclasses.fields(CodeObservation):
        assert f"`{field.name}`" in text, field.name
    for verdict in Verdict:
        assert f"`{verdict.value}`" in text, verdict.value


def test_code_v1_doc_names_the_spec_and_base_frame():
    text = DOC.read_text(encoding="utf-8")
    for token in ("`ContractSpec`", "`spec=`", "`OPENARM_CODE_V1`", "`DEPTH_INVALID`", BASE_FRAME):
        assert token in text, token


def test_readme_lists_both_policy_apis():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in SUPPORTED_POLICY_APIS:
        assert name in text, name


def test_new_docs_have_no_absolute_paths():
    files = [DOC, *sorted((ROOT / "docs" / "adr").glob("0003-*.md"))]
    assert len(files) == 2
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            assert not ABSOLUTE_PATH.search(line), (path.name, line)


FIXTURE_DOC = ROOT / "docs" / "fixture-format.md"


def test_fixture_doc_states_the_format():
    text = FIXTURE_DOC.read_text(encoding="utf-8")
    tokens = ["meta", "policy_api", "episodes", "seed", "language", "n_steps",
              "ep{i}_{c}", "ep{i}_state", "ep{i}_{c}_depth", "ep{i}_{c}_K", "ep{i}_{c}_T",
              "uint8", "float32", "float64", "front", "high_opposite", "wrist_left",
              "wrist_right", "6 452 064", "pickle", "ignored"]
    for token in tokens:
        assert token in text, token


def test_fixture_doc_has_no_absolute_paths():
    for line in FIXTURE_DOC.read_text(encoding="utf-8").splitlines():
        assert not ABSOLUTE_PATH.search(line), line
