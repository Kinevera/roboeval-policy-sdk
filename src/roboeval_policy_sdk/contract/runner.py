"""The local contract test: replay a fixture through a policy under budgets.

Mirrors the trusted evaluator's enforcement (same validators, same budget
semantics) so local results predict scored-run behavior.

Error attribution is two-tier and deliberate. Participant code — the factory,
`reset`, `predict` (and the action it returns, while it is validated), `close`, and the optional `verdict()` and `episode_report()` — is wrapped
so any exception becomes a typed verdict on the report (for `verdict()` and `episode_report()`,
a status first). A `SystemExit` raised there is treated as an exception, not as a request to
leave this tool: it is `policy_error` where it happened (for `close`, on `close_verdict`), and
the run goes on. `KeyboardInterrupt` and every other exit that is not an `Exception` still propagate.
Everything else (fixture data, the validators, this module's own
bookkeeping) is evaluator territory: a failure there propagates out of
`run_contract_test` rather than being blamed on the policy.

The fixture's `policy_api` selects the validators (see `abi.registry`); an unknown name is a
tool error raised before the policy is built.

The optional self-verdict and report are recorded as statuses on each episode and never
become a verdict (see `contract/self_verdict.py`).
"""
from __future__ import annotations

import contextlib
import sys
import time
import traceback
from collections.abc import Callable

from roboeval_policy_sdk.abi.registry import PolicyApi, get_policy_api
from roboeval_policy_sdk.contract.budgets import PROVISIONAL_BUDGETS, Budgets
from roboeval_policy_sdk.contract.report import ContractReport, EpisodeResult
from roboeval_policy_sdk.contract.self_verdict import VerdictProbe
from roboeval_policy_sdk.errors import ContractViolation, Verdict
from roboeval_policy_sdk.fixtures.format import EpisodeFixture, Fixture
from roboeval_policy_sdk.injection import smart_call
from roboeval_policy_sdk.submission.loader import check_policy

try:
    import resource
except ImportError:  # pragma: no cover - Windows has no resource module
    resource = None


def _peak_rss_mb() -> float:
    """Peak resident set size in MB, or 0.0 where the platform cannot report it."""
    if resource is None:
        return 0.0
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is kilobytes on Linux and bytes on macOS.
    return ru_maxrss / (1048576.0 if sys.platform == "darwin" else 1024.0)


def run_contract_test(policy_factory: Callable[[], object], fixture: Fixture,
                      budgets: Budgets = PROVISIONAL_BUDGETS) -> ContractReport:
    api = get_policy_api(fixture.policy_api)
    report = ContractReport(load_seconds=0.0, load_verdict=None)
    policy = None
    try:
        t0 = time.perf_counter()
        try:
            policy = policy_factory()
        except ContractViolation as exc:
            # A typed verdict survives the factory: instantiate_policy raises BAD_ENTRYPOINT for
            # an entrypoint that returns no usable policy, and that must not read as a crash.
            # Mirrors how _run_episode treats a ContractViolation out of reset.
            report.load_seconds = time.perf_counter() - t0
            report.load_verdict = exc.verdict
            report.load_error = str(exc)
            return report
        except (Exception, SystemExit):  # noqa: BLE001 - constructing the policy is participant code
            report.load_seconds = time.perf_counter() - t0
            report.load_verdict = Verdict.POLICY_ERROR
            # Negative limit: keep the *innermost* frames. A positive limit keeps this
            # module's own frames instead and cuts off where the policy actually failed.
            report.load_error = traceback.format_exc(limit=-8)
            return report
        report.load_seconds = time.perf_counter() - t0

        if report.load_seconds > budgets.load_seconds:
            report.load_verdict = Verdict.LOAD_TIMEOUT
            report.load_error = (f"policy load took {report.load_seconds:.1f}s, "
                                 f"budget {budgets.load_seconds:.1f}s")
            return report
        # The same check instantiate_policy runs, deliberately shared rather than restated:
        # the CLI reaches a policy through the loader and a direct run_contract_test caller
        # does not, and both must earn the same verdict for the same defect.
        try:
            check_policy(policy)
        except ContractViolation as exc:
            report.load_verdict = exc.verdict
            report.load_error = str(exc)
            return report

        for i, ep in enumerate(fixture.episodes):
            report.episodes.append(_run_episode(policy, i, ep, budgets, report.latencies_ms, api=api))
        return report
    finally:
        # Teardown belongs on every exit path: load timeout, bad entrypoint, a fixture
        # fault propagating out, or a clean run.
        if policy is not None:
            # An Exception from close() stays ignored; a SystemExit fails the run. The look-up
            # of `close` is participant code too (a property, __getattr__), so it sits inside
            # the same guard. Nothing here returns, so a fixture fault propagating through this
            # finally still does.
            try:
                close = getattr(policy, "close", None)
                if callable(close):
                    with contextlib.suppress(Exception):
                        close()
            except SystemExit:
                report.close_verdict = Verdict.POLICY_ERROR
                report.close_error = traceback.format_exc(limit=-8)
        report.peak_rss_mb = _peak_rss_mb()


def _run_episode(policy, index: int, ep: EpisodeFixture, budgets: Budgets,
                 latencies_ms: list[float], *, api: PolicyApi) -> EpisodeResult:
    compute = 0.0
    steps_done = 0
    verdict: Verdict | None = None
    error: str | None = None
    probe = VerdictProbe(policy)

    # A reset that fails ends the episode before any step runs.
    try:
        smart_call(policy.reset, {"seed": ep.seed})
    except ContractViolation as exc:
        return _finish(probe, EpisodeResult(index=index, seed=ep.seed, steps_completed=0,
                                            verdict=exc.verdict, error=str(exc),
                                            compute_seconds=0.0))
    except (Exception, SystemExit):  # noqa: BLE001 - reset is participant code
        return _finish(probe, EpisodeResult(index=index, seed=ep.seed, steps_completed=0,
                                            verdict=Verdict.POLICY_ERROR,
                                            error=traceback.format_exc(limit=-8),
                                            compute_seconds=0.0))

    for step_idx, obs in enumerate(ep.steps):
        # Outside the participant-attributed region on purpose: a defective observation
        # is a fixture or harness fault and must not be scored against the policy.
        api.validate_observation(obs)

        t = time.perf_counter()
        try:
            action = policy.predict(obs)
        except ContractViolation as exc:
            verdict, error = exc.verdict, str(exc)
            break
        except (Exception, SystemExit):  # noqa: BLE001 - any other predict failure is the policy's
            verdict, error = Verdict.POLICY_ERROR, traceback.format_exc(limit=-8)
            break
        try:
            probe.poll(step_idx)  # verdict() is timed with predict; only a SystemExit comes out
        except SystemExit:
            # Already recorded as status "error"; it also ends the episode, and this step is
            # neither counted nor timed, the same as a predict() that raises.
            verdict, error = Verdict.POLICY_ERROR, traceback.format_exc(limit=-8)
            break
        dt = time.perf_counter() - t
        latencies_ms.append(dt * 1000.0)
        compute += dt

        deadline = (budgets.first_predict_seconds if step_idx == 0
                    else budgets.predict_seconds)
        if dt > deadline:
            verdict = Verdict.DEADLINE
            error = f"predict took {dt:.3f}s, deadline {deadline:.3f}s (step {step_idx})"
            break
        if compute > budgets.episode_compute_seconds:
            verdict = Verdict.BUDGET_EXCEEDED
            error = (f"episode compute {compute:.1f}s exceeds "
                     f"{budgets.episode_compute_seconds:.1f}s")
            break
        try:
            api.validate_action(action)
        except ContractViolation as exc:
            verdict, error = exc.verdict, str(exc)
            break
        except SystemExit:
            # The returned action is participant code while it is converted (__array__, __len__,
            # __getitem__): the same object from predict_chunk is caught inside predict. The
            # validators themselves never exit, so no fixture fault is blamed on the policy.
            # Only SystemExit: what an Exception from a validator does is unchanged.
            verdict, error = Verdict.POLICY_ERROR, traceback.format_exc(limit=-8)
            break
        steps_done += 1

    return _finish(probe, EpisodeResult(index=index, seed=ep.seed, steps_completed=steps_done,
                                        verdict=verdict, error=error, compute_seconds=compute))


def _finish(probe: VerdictProbe, result: EpisodeResult) -> EpisodeResult:
    """probe.finish(result), where a SystemExit from episode_report() is policy_error.

    An earlier verdict on the episode is kept: the exit only decides an episode that had none.
    """
    try:
        return probe.finish(result)
    except SystemExit:
        if result.verdict is None:
            result.verdict = Verdict.POLICY_ERROR
            result.error = traceback.format_exc(limit=-8)
        return result
