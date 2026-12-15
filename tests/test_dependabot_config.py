"""Invariants of the Dependabot configuration (.github/dependabot.yml)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".github" / "dependabot.yml"


@pytest.fixture(scope="module")
def doc() -> dict:
    assert CONFIG.is_file(), ".github/dependabot.yml does not exist"
    loaded = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_version_is_2(doc):
    assert doc["version"] == 2


def test_exactly_one_update_entry_for_github_actions_at_root(doc):
    updates = doc["updates"]
    assert len(updates) == 1
    entry = updates[0]
    assert entry["package-ecosystem"] == "github-actions"
    assert entry["directory"] == "/"


def test_schedule_is_weekly(doc):
    assert doc["updates"][0]["schedule"]["interval"] == "weekly"


def test_no_entry_for_another_ecosystem(doc):
    assert {u["package-ecosystem"] for u in doc["updates"]} == {"github-actions"}


def test_commit_message_prefix_is_an_allowed_one(doc):
    assert doc["updates"][0]["commit-message"]["prefix"] == "chore"
