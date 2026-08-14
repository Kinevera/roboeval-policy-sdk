"""The local contract test: replay a fixture through a policy under budgets.

Mirrors the trusted evaluator's enforcement (same validators, same budget
semantics) so local results predict scored-run behavior.
"""
from __future__ import annotations

import contextlib
import resource
import time
import traceback
from collections.abc import Callable

from roboeval_policy_sdk.abi.openarm_v1 import validate_action, validate_observation
from roboeval_policy_sdk.contract.budgets import PROVISIONAL_BUDGETS, Budgets
from roboeval_policy_sdk.contract.report import ContractReport, EpisodeResult
from roboeval_policy_sdk.errors import ContractViolation, Verdict
from roboeval_policy_sdk.fixtures.format import Fixture
from roboeval_policy_sdk.injection import smart_call


def run_contract_test(policy_factory: Callable[[], object], fixture: Fixture,
                      budgets: Budgets = PROVISIONAL_BUDGETS) -> ContractReport:
    t0 = time.perf_counter()
    policy = policy_factory()
    load_seconds = time.perf_counter() - t0
    load_verdict = Verdict.LOAD_TIMEOUT if load_seconds > budgets.load_seconds else None
    report = ContractReport(load_seconds=load_seconds, load_verdict=load_verdict)
    if load_verdict is not None:
        return report

    for i, ep in enumerate(fixture.episodes):
        smart_call(policy.reset, {"seed": ep.seed})
        compute = 0.0
        steps_done = 0
        verdict: Verdict | None = None
        error: str | None = None
        for step_idx, obs in enumerate(ep.steps):
            try:
                validate_observation(obs)
                t = time.perf_counter()
                action = policy.predict(obs)
                dt = time.perf_counter() - t
                report.latencies_ms.append(dt * 1000.0)
                compute += dt
                deadline = (budgets.first_predict_seconds if step_idx == 0
                            else budgets.predict_seconds)
                if dt > deadline:
                    raise ContractViolation(
                        Verdict.DEADLINE,
                        f"predict took {dt:.3f}s, deadline {deadline:.3f}s (step {step_idx})")
                if compute > budgets.episode_compute_seconds:
                    raise ContractViolation(
                        Verdict.BUDGET_EXCEEDED,
                        f"episode compute {compute:.1f}s exceeds "
                        f"{budgets.episode_compute_seconds:.1f}s")
                validate_action(action)
                steps_done += 1
            except ContractViolation as exc:
                verdict, error = exc.verdict, str(exc)
                break
            # Deliberately blind: any participant exception is theirs, and it ends the
            # episode as POLICY_ERROR with a traceback rather than crashing the run.
            except Exception:  # noqa: BLE001
                verdict = Verdict.POLICY_ERROR
                error = traceback.format_exc(limit=8)
                break
        report.episodes.append(EpisodeResult(
            index=i, seed=ep.seed, steps_completed=steps_done,
            verdict=verdict, error=error, compute_seconds=compute))

    close = getattr(policy, "close", None)
    if callable(close):
        with contextlib.suppress(Exception):
            close()
    report.peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return report
