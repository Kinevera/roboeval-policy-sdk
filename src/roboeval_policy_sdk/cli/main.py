"""The roboeval-sdk command-line interface."""
from __future__ import annotations

import shutil
from importlib import resources as ilr
from pathlib import Path

import click

from roboeval_policy_sdk.contract.runner import run_contract_test
from roboeval_policy_sdk.errors import ParticipantVisibleError
from roboeval_policy_sdk.fixtures.format import load_fixture
from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture
from roboeval_policy_sdk.injection import smart_call
from roboeval_policy_sdk.submission.loader import load_entrypoint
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
        raise click.ClickException(f"{directory} exists and is not empty")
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
        click.echo(f"error: {exc}")
        raise SystemExit(2) from exc
    click.echo(f"Scaffolded submission in {directory}")


@cli.command()
@click.argument("bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
def validate(bundle: Path):
    """Validate bundle structure, manifest, digests, and entrypoint."""
    issues = validate_bundle(bundle)
    for issue in issues:
        click.echo(f"[{issue.code}] {issue.message}")
    if issues:
        raise SystemExit(1)
    click.echo("OK: bundle is valid")


@cli.command()
@click.argument("bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--fixture", "fixture_path", type=click.Path(exists=True, path_type=Path),
              default=None, help="Recorded fixture (.npz); default: synthetic")
@click.option("--episodes", default=2, show_default=True)
@click.option("--steps", default=5, show_default=True)
@click.option("--device", default="cpu", show_default=True)
@click.option("--image", "image_mode", is_flag=True,
              help="Run inside the pinned runtime-profile image (parity mode)")
def test(bundle: Path, fixture_path, episodes, steps, device, image_mode):
    """Contract-test the bundle against a fixture under compute budgets."""
    if image_mode:
        click.echo("--image parity mode requires the published runtime image for the "
                   "bundle's profile; images ship with the runtime-image release.")
        raise SystemExit(2)
    # Everything inside this block is harness territory: a bad manifest, an unusable fixture,
    # or an entrypoint that cannot be loaded is a tool error, not a policy verdict. Policy
    # failures come back on the report below instead. Either way the participant reads a
    # message, never a traceback.
    try:
        manifest = load_manifest(bundle / "submission.yaml")
        fixture = (load_fixture(fixture_path) if fixture_path
                   else make_synthetic_fixture(n_episodes=episodes, n_steps=steps))
        cls = load_entrypoint(bundle, manifest.entrypoint)
        factory = lambda: smart_call(
            cls, {"resources_dir": str(bundle / "resources"), "device": device})
        report = run_contract_test(factory, fixture)
    except ParticipantVisibleError as exc:
        click.echo(f"error: {exc}")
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
            click.echo(f"  {report.load_error.splitlines()[-1]}")
    for ep in report.episodes:
        status = "ok" if ep.verdict is None else ep.verdict.value
        click.echo(f"episode {ep.index} (seed={ep.seed}): {ep.steps_completed} steps, {status}")
        if ep.error:
            click.echo(f"  {ep.error.splitlines()[-1]}")
    click.echo("PASS" if report.passed else "FAIL")
    raise SystemExit(0 if report.passed else 1)


@cli.command(name="package")
@click.argument("bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--out", "out_dir", type=click.Path(path_type=Path), default=Path("dist"),
              show_default=True)
def package_cmd(bundle: Path, out_dir: Path):
    """Build the immutable code artifact and SHA256SUMS."""
    issues = validate_bundle(bundle)
    blocking = [i for i in issues if i.code != "unknown_profile"]
    if blocking:
        for issue in blocking:
            click.echo(f"[{issue.code}] {issue.message}")
        raise SystemExit(1)
    try:
        result = package_bundle(bundle, out_dir)
    except ParticipantVisibleError as exc:
        click.echo(f"error: {exc}")
        raise SystemExit(2) from exc
    click.echo(f"code.zip sha256: {result.code_sha256}")
    click.echo(f"wrote {result.code_zip} and {result.sha256sums}")
