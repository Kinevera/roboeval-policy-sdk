"""The roboeval-sdk command-line interface."""
from __future__ import annotations

import shutil
import sys
from importlib import resources as ilr
from pathlib import Path

import click

from roboeval_policy_sdk.abi.registry import get_policy_api
from roboeval_policy_sdk.contract.budgets import PROVISIONAL_BUDGETS
from roboeval_policy_sdk.contract.runner import run_contract_test
from roboeval_policy_sdk.errors import ContractViolation, ParticipantVisibleError
from roboeval_policy_sdk.fixtures.format import Fixture, load_fixture
from roboeval_policy_sdk.submission.loader import instantiate_policy, load_entrypoint
from roboeval_policy_sdk.submission.packager import package_bundle
from roboeval_policy_sdk.submission.schema import load_manifest
from roboeval_policy_sdk.submission.validator import validate_bundle


@click.group()
def cli():
    """RoboEval Policy SDK: scaffold, validate, contract-test, and package submissions."""


@cli.command()
@click.argument("directory", type=click.Path(file_okay=False, path_type=Path))
def init(directory: Path):
    """Scaffold a new submission bundle from the quickstarter template."""
    # is_dir() rather than exists(): it is False — without raising — for a file, for a missing
    # path, and for a path whose parent is a file (where exists() swallows ENOTDIR anyway).
    # click's file_okay check cannot catch those last two: its own stat fails with ENOTDIR
    # first, so the type check is skipped entirely.
    if directory.is_dir() and any(directory.iterdir()):
        # Refusing to scaffold is a tool error (exit 2) like the OSError arm below, not the
        # exit 1 the taxonomy reserves for validation issues and contract-test FAIL.
        click.echo(f"error: {directory} exists and is not empty", err=True)
        raise SystemExit(2)
    template = ilr.files("roboeval_policy_sdk.cli").joinpath("_templates/basic")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for entry in template.iterdir():
            # The template is a flat set of files. pip byte-compiles the package it installs,
            # so an installed template directory also contains a __pycache__/ that no
            # participant should receive — and that shutil.copyfile would choke on.
            if not entry.is_file() or entry.name.endswith(".pyc"):
                continue
            shutil.copyfile(str(entry), directory / entry.name)
        (directory / "resources").mkdir(exist_ok=True)
    except OSError as exc:
        # A path colliding with a file, an unwritable parent: a tool error (exit 2), not the
        # exit 1 the taxonomy reserves for validation issues and contract-test FAIL — which is
        # also why this is not a click.ClickException.
        click.echo(f"error: {exc}", err=True)
        raise SystemExit(2) from exc
    click.echo(f"Scaffolded submission in {directory}")


@cli.command()
@click.argument("bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
def validate(bundle: Path):
    """Validate bundle structure, manifest, digests, and entrypoint."""
    try:
        issues = validate_bundle(bundle)
    except OSError as exc:
        # An unreadable file reaches sha256_file from here; an I/O fault is a tool error
        # (exit 2), not a traceback for the participant to decode.
        click.echo(f"error: {exc}", err=True)
        raise SystemExit(2) from exc
    # Findings go to stderr so a caller can read stdout on its own.
    for issue in issues:
        click.echo(f"[{issue.code}] {issue.message}", err=True)
    if issues:
        raise SystemExit(1)
    click.echo("OK: bundle is valid")


def _contract_fixture(manifest, fixture_path, episodes: int, steps: int) -> Fixture:
    """The fixture `test` runs: the --fixture file, or the synthetic one for the manifest's API.

    Raises ParticipantVisibleError (a tool error, exit 2) when the file's Policy API is not the
    manifest's, or when this SDK has no synthetic fixture for that API.
    """
    api = get_policy_api(manifest.policy_api)
    if fixture_path is None:
        if api.synthetic_fixture is None:
            raise ParticipantVisibleError(
                f"this SDK has no synthetic fixture for Policy API {api.name!r}; pass --fixture")
        return api.synthetic_fixture(n_episodes=episodes, n_steps=steps)
    fixture = load_fixture(fixture_path)
    if fixture.policy_api != manifest.policy_api:
        raise ParticipantVisibleError(
            f"the fixture is for Policy API {fixture.policy_api!r}, "
            f"but the bundle declares {manifest.policy_api!r}")
    return fixture


@cli.command()
@click.argument("bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--fixture", "fixture_path", type=click.Path(exists=True, path_type=Path),
              default=None, help="Recorded fixture (.npz); default: synthetic")
@click.option("--episodes", default=2, show_default=True, type=click.IntRange(min=1))
@click.option("--steps", default=5, show_default=True, type=click.IntRange(min=1))
@click.option("--device", default="cpu", show_default=True)
@click.option("--image", "image_mode", is_flag=True,
              help="Run inside the pinned runtime-profile image (parity mode)")
def test(bundle: Path, fixture_path, episodes, steps, device, image_mode):
    """Contract-test the bundle against a fixture under compute budgets."""
    if image_mode:
        click.echo("--image parity mode requires the published runtime image for the "
                   "bundle's profile; images ship with the runtime-image release.")
        raise SystemExit(2)
    # This block is harness territory with one exception: a bad manifest or an unusable
    # fixture is a tool error (exit 2), while loading the entrypoint runs the participant's
    # own code and so earns a verdict. Every other policy failure comes back on the report
    # below. Either way the participant reads a message, never a traceback.
    try:
        manifest = load_manifest(bundle / "submission.yaml")
        fixture = _contract_fixture(manifest, fixture_path, episodes, steps)
        # The one participant-attributed step in this block: a policy.py that cannot be
        # imported is the participant's FAIL (exit 1), reported with its verdict like any
        # other. Only this call is wrapped — run_contract_test turns participant faults into
        # report verdicts rather than raising, so a ContractViolation from anywhere else here
        # is fixture or harness territory and belongs in the exit-2 arm below.
        try:
            target = load_entrypoint(bundle, manifest.entrypoint)
        except ContractViolation as exc:
            click.echo(f"entrypoint: {exc.verdict.value}", err=True)
            click.echo(f"  {exc}", err=True)
            click.echo("FAIL")
            raise SystemExit(1) from exc
        # One budgets value for both sides of the run: what the policy is told it has and what
        # the runner enforces cannot drift apart.
        budgets = PROVISIONAL_BUDGETS
        factory = lambda: instantiate_policy(
            target, resources_dir=bundle / "resources", device=device, budgets=budgets)
        report = run_contract_test(factory, fixture, budgets)
    except ParticipantVisibleError as exc:
        click.echo(f"error: {exc}", err=True)
        raise SystemExit(2) from exc
    pct = report.latency_percentiles()
    click.echo(f"load: {report.load_seconds:.2f}s | predict p50 {pct['p50']:.1f}ms "
               f"p95 {pct['p95']:.1f}ms max {pct['max']:.1f}ms | "
               f"peak RSS {report.peak_rss_mb:.0f} MB")
    # A load failure runs no episodes, so the per-episode lines below would say nothing at all
    # about why the run failed.
    if report.load_verdict is not None:
        click.echo(f"load failed: {report.load_verdict.value}")
        if report.load_error:
            click.echo(_for_stdout(f"  {report.load_error.splitlines()[-1]}"))
    for ep in report.episodes:
        status = "ok" if ep.verdict is None else ep.verdict.value
        click.echo(f"episode {ep.index} (seed={ep.seed}): {ep.steps_completed} steps, {status}")
        if ep.error:
            click.echo(_for_stdout(f"  {ep.error.splitlines()[-1]}"))
        for line in _self_verdict_lines(ep):
            click.echo(_for_stdout(line))
    if report.close_verdict is not None:
        click.echo(f"close failed: {report.close_verdict.value}")
        if report.close_error:
            click.echo(_for_stdout(f"  {report.close_error.splitlines()[-1]}"))
    click.echo("PASS" if report.passed else "FAIL")
    raise SystemExit(0 if report.passed else 1)


@cli.command(name="package")
@click.argument("bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--out", "out_dir", type=click.Path(path_type=Path), default=Path("dist"),
              show_default=True)
def package_cmd(bundle: Path, out_dir: Path):
    """Build the immutable code artifact and SHA256SUMS."""
    # OSError alongside ParticipantVisibleError: an unreadable resource reaches sha256_file
    # through both calls below, and an I/O fault is a tool error (exit 2), not a traceback.
    try:
        issues = validate_bundle(bundle)
        blocking = [i for i in issues if i.code != "unknown_profile"]
        if blocking:
            for issue in blocking:
                click.echo(f"[{issue.code}] {issue.message}", err=True)
            raise SystemExit(1)
        result = package_bundle(bundle, out_dir)
    except (ParticipantVisibleError, OSError) as exc:
        click.echo(f"error: {exc}", err=True)
        raise SystemExit(2) from exc
    click.echo(f"code.zip sha256: {result.code_sha256}")
    click.echo(f"wrote {result.code_zip} and {result.sha256sums}")


def _for_stdout(text: str) -> str:
    """`text` as stdout can encode it: unchanged on UTF-8, backslash-escaped elsewhere.

    Policy-controlled text must never crash the report; stdout itself is left alone.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return text.encode(encoding, "backslashreplace").decode(encoding)


def _self_verdict_lines(ep) -> list[str]:
    """One self-verdict line per episode, plus a report line when the report was refused.

    Both are claims the policy makes about itself; neither changes PASS/FAIL. The reason was
    sanitized by the runner (no control characters, at most 512 characters), so it stays on one line.
    """
    if ep.policy_verdict_status == "ok":
        v = ep.policy_verdict
        lines = [f"  self-verdict: {v['outcome']} at step {ep.policy_verdict_step}: {v['reason']}"]
    else:
        lines = [f"  self-verdict: {ep.policy_verdict_status}"]
    if ep.policy_report_status in ("error", "not_json", "too_large"):
        size = "" if ep.policy_report_bytes is None else f" ({ep.policy_report_bytes} bytes)"
        lines.append(f"  report: {ep.policy_report_status}{size}")
    return lines
