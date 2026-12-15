"""Invariants of the CI workflow (.github/workflows/ci.yml)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import yaml

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
PIN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")


@pytest.fixture(scope="module")
def text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def doc(text: str) -> dict:
    return yaml.safe_load(text)


def _steps(doc: dict):
    for job in doc["jobs"].values():
        yield from job["steps"]


def _runs(job: dict) -> list[str]:
    return [s["run"] for s in job["steps"] if "run" in s]


def test_triggers_are_push_and_pull_request_only(doc, text):
    # PyYAML reads the key `on:` as the boolean True.
    triggers = doc[True]
    assert set(triggers) == {"push", "pull_request"}
    assert triggers["push"] == {"branches": ["main"], "tags": ["v*"]}
    assert "pull_request_target" not in text
    assert "workflow_run" not in text


def test_permissions_are_read_only(doc):
    assert doc["permissions"] == {"contents": "read"}
    for job in doc["jobs"].values():
        assert "permissions" not in job


def test_actions_are_pinned_and_checkout_keeps_no_credentials(doc):
    for step in _steps(doc):
        if "uses" not in step:
            continue
        assert PIN.match(step["uses"]), step["uses"]
        if step["uses"].startswith("actions/checkout@"):
            assert step["with"] == {"persist-credentials": False}


def test_workflow_uses_no_secrets_and_no_expression_in_scripts(doc, text):
    assert "secrets." not in text
    for step in _steps(doc):
        assert "${{" not in step.get("run", "")


def test_lint_and_test_jobs_run_the_repo_commands(doc):
    jobs = doc["jobs"]
    assert "lint" in jobs
    assert "test" in jobs
    assert any("ruff check ." in r for r in _runs(jobs["lint"]))
    assert any("pytest" in r for r in _runs(jobs["test"]))
    for name in ("lint", "test"):
        assert any('pip install -e ".[dev]"' in r for r in _runs(jobs[name]))


def test_test_matrix_covers_the_supported_pythons(doc):
    test = doc["jobs"]["test"]
    versions = test["strategy"]["matrix"]["python-version"]
    # An unquoted 3.10 would load as the float 3.1.
    assert all(isinstance(v, str) for v in versions)
    requires = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["requires-python"]
    floor = re.fullmatch(r">=\s*(3\.\d+)", requires.strip())
    assert floor, requires
    assert versions[0] == floor.group(1)
    minors = [int(v.split(".")[1]) for v in versions]
    assert minors == list(range(minors[0], minors[0] + len(minors)))
    assert test["strategy"]["fail-fast"] is False


def test_every_job_has_a_timeout(doc):
    for job in doc["jobs"].values():
        timeout = job["timeout-minutes"]
        assert isinstance(timeout, int) and not isinstance(timeout, bool)
        assert timeout <= 30
