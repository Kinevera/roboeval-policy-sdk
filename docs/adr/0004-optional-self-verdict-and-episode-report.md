# ADR-0004: Optional self-verdict and episode report

Status: Accepted (2026-12-15)

Amended (2026-12-16, issue #15): a `SystemExit` raised by `verdict()` or `episode_report()` is
`error` and also ends the episode with `policy_error`; see the bullets below.

## Context

A policy often knows better than the harness whether it finished its task, and a participant
debugging a run wants a summary of the episode next to the typed verdict. The contract test had
no way to carry either. ADR-0002 noted that the optional `Policy` base class is a public surface,
and that duck typing, not the base class, is the contract.

Neither a policy's opinion of its own success nor its report is trustworthy evidence, so neither
may influence scoring.

## Decision

A policy may define two optional methods; both are **claims**. The evaluator never uses them for
success, and `PASS`/`FAIL` and the 11-member `Verdict` enum do not change. A bad self-verdict is a
status, never a `Verdict`.

- `verdict()` returns `None` until the policy has decided, then exactly
  `{"outcome": "done" | "failed", "reason": str}`.
- `episode_report()` returns a JSON object, or `None`.
- The optional `Policy` base gains no-op versions returning `None`; `ChunkedPolicy` inherits them.
- **Found by attribute.** The runner looks both methods up with `getattr` and `callable`, never
  `isinstance` against `Policy` (ADR-0002), so plain and chunked policies are treated alike. A
  property that raises is status `error`; a non-callable attribute is `absent`.
- **Polling follows the evaluator's rule.** `verdict()` is called after each `predict()` until it
  first returns something other than `None` or raises. That first value decides: `ok` (with the
  runner's 0-based step) or `malformed`; a raise is `error`. It is never called again in the
  episode. The issue text proposing this feature said "called after every `predict`" and "keeps
  the first well-formed verdict"; the owner ruled the evaluator's rule instead, so local results
  predict the scored run.
- **Timing.** `verdict()` runs inside the timed region of the step, so a slow `verdict()` counts
  toward the `predict` deadline, the latency list and the episode compute budget. A verdict
  returned in the step whose action then ends the episode is kept with that step. A raising
  `verdict()` never becomes a contract verdict. The one exception is a `SystemExit`: it is status
  `error` and also ends the episode at that step with `policy_error` (the step is not counted
  and not timed), because an exit request must not let a run pass.
- **Reason.** Characters in Unicode categories Cc, Cs, Zl and Zp are removed, then the reason is
  cut to 512 characters (code points). Cs (lone surrogates) cannot be encoded as UTF-8 and crash a
  UTF-8 terminal; Zl and Zp are line breaks, so the CLI prints one line per episode. The stored
  strings are exact `str` copies, so a participant's `str` subclass never reaches the record; its
  methods may still run on dict keys during the check (a key's `__eq__` does), and any exception
  there becomes `malformed`.
- **Report.** Requested once per episode, untimed, after the step loop, after an episode verdict
  and after a failed `reset()`, but not after a fixture or harness fault (which propagates). The
  bound is 1 048 576 bytes inclusive, measured as
  `len(json.dumps(report, allow_nan=False).encode("utf-8"))` with the default
  `ensure_ascii=True`, so non-ASCII text costs 6 bytes per BMP character and 12 per astral one.
  Statuses: `ok`, `absent` (no method, non-callable, or `None`), `error` (raised), `not_json`
  (not a `dict`, or it does not serialise: NaN, `numpy.float32`, cycles, nesting deeper than the
  interpreter's JSON encoder accepts) and `too_large`. A `SystemExit` from the call, or from
  participant code run while measuring the report, is `error` and also `policy_error` on an
  episode that had no verdict yet; an earlier verdict is kept.
- **Fields.** `EpisodeResult` gains `policy_verdict`, `policy_verdict_step`,
  `policy_verdict_status`, `policy_report_status` and `policy_report_bytes`, with defaults that
  keep existing constructions valid.
- **Both Policy APIs, no version change.** The methods are optional, additive and never scored,
  and `abi/openarm_v1.py`, `Observation` and `Verdict` are untouched.
- **CLI.** `roboeval-sdk test` prints `  self-verdict: <outcome> at step <k>: <reason>` after each
  episode, or `  self-verdict: absent|malformed|error`, and a `  report: <status>` line only when
  the report was refused.
- **Public helpers.** `sanitize_reason`, `normalize_verdict`, `measure_report`,
  `REPORT_LIMIT_BYTES` and `REASON_LIMIT_CHARS` are public in
  `roboeval_policy_sdk.contract.self_verdict`, so the evaluator can import the one implementation
  instead of re-implementing it. They are not re-exported from the package root.

## Consequences

- The status strings and field names are now public, read by the evaluator and by participant
  tooling; changing them is a participant-visible change.
- A 0.1.0 policy with an unrelated attribute named `verdict` or `episode_report` is now called by
  the runner. The result is recorded as `malformed`, `error` or `not_json` and never decides
  `PASS`/`FAIL` by its return value. Its time counts like any other time the policy spends in the
  step, so a slow one can end the episode with a deadline failure.
- `PASS`/`FAIL` is the same with and without the methods for cheap methods, whatever they return
  or raise. The intended exceptions are a slow `verdict()`, which counts toward the `predict`
  deadline, and a `SystemExit` from either method, which fails the run as `policy_error`. A
  `SystemExit` is treated like an `Exception` at the places where the tool runs policy code and
  guards it: import and the entrypoint look-up (`bad_entrypoint`); the factory, `reset()`,
  `predict()` / `predict_chunk()` and the conversion and validation of the returned action
  (`policy_error`, the same for plain and chunked policies); and from `close()`, including the
  look-up of the attribute, it sets the report's `close_verdict` and `close_error` (an `Exception`
  from `close()` is still ignored). `KeyboardInterrupt` and every other `BaseException` still
  propagate.
  Limits, stated so that nobody reads more into this than the code keeps: an exit raised again
  while the tool formats the first one (a `SystemExit` whose `__repr__` or `__notes__` exits) is
  not caught; a Python caller of `run_contract_test` that skips the loader runs the shape check of
  the policy object (`reset`, `predict`, `__class__` look-ups) outside the guard; and a
  `sys.exit` in `__del__`, in a thread or in an `atexit` handler, and `os._exit`, are invisible to
  the tool. A script should require the `PASS` line, not only exit `0`. This repository cannot
  show what the evaluator itself does with a `SystemExit`; this behaviour is a decision of the
  local contract test and must be confirmed against the evaluator.
- `verdict()` and `episode_report()` run in process with no time limit and no JSON depth limit
  locally: a hanging method blocks the local run, as a hanging `predict()` does. The evaluator may
  add limits of its own (a time ceiling for the report, a depth limit, error-message fields); the
  contract test does not mirror them.
- Non-ASCII report text counts for more than its UTF-8 length; participants near the bound must
  count in `json.dumps` bytes.

## Alternatives considered

- **A `Verdict` member for a bad self-verdict.** Rejected: it would turn a claim into a contract
  failure and change the frozen 11 members.
- **Poll after every `predict` and keep the first well-formed verdict.** Rejected: it differs from
  the evaluator, so a policy could look fine locally and be recorded differently when scored, and
  it charges `verdict()` time on every step.
- **A UTF-8 (`ensure_ascii=False`) measure.** Not chosen: the default `json.dumps` measure is the
  larger of the two, so it is never looser than a bound meant to cover both.
- **Stripping only control characters (Cc).** Rejected: a lone surrogate crashes `click.echo`, and
  U+2028 and U+2029 break the one-line-per-episode output.
