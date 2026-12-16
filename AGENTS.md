# roboeval-policy-sdk — agent rules

This is the public participant SDK for RoboEval competitions: the Policy API
(`openarm-v1`), the submission format, local contract testing, fixture
tooling, and runtime-profile manifests. It is governed by decisions recorded
in the RoboEval monorepo (ADRs 0002–0005 and the policy-sdk spec); this file
carries the rules that must hold inside this repo.

## Boundaries

- This repo is destined to be public. Nothing private ever lands here: no
  imports from RoboEval's private `app` package, no hidden benchmark data,
  no evaluator internals, no secrets or tokens, no machine-specific absolute
  paths in tracked files.
- `src/roboeval_policy_sdk/abi/openarm_v1.py` holds **frozen contract
  values**, and the `Verdict` taxonomy in `src/roboeval_policy_sdk/errors.py`
  is frozen with it. From 0.2.0 on,
  `src/roboeval_policy_sdk/abi/openarm_code_v1.py` is frozen too (a byte pin
  in `tests/test_frozen_contract.py`; `errors.py` has no byte pin, its 11
  `Verdict` members are pinned). Any of them changes only with a Policy API
  version decision recorded by the user — never as a drive-by edit, never to
  make a test pass.
- Validators never coerce silently. Every contract failure raises
  `ContractViolation` with a typed `Verdict`. Chunked and non-chunked
  policies must receive identical treatment (same verdicts for the same
  defects) — parity is a contract property, not an implementation detail.
- The SDK stays importable with stdlib + numpy + pydantic + click + PyYAML
  only. torch is optional (guarded import). No simulator dependency, ever.
  The evaluator↔policy IPC is not this repo's concern.

## Naming

- PyPI dist `roboeval-policy-sdk`, import `roboeval_policy_sdk`, console
  command `roboeval-sdk`. **Never the bare name `roboeval`** — that PyPI
  dist and console script belong to an unrelated third-party project.

## Workflow

- `main` is the branch. The repo is **local-only until the user explicitly
  approves** creating a remote or pushing. Never publish to PyPI or any
  registry without the user's explicit word.
- pip + `pyproject.toml` (hatchling), src layout. Tests: pytest. Lint:
  `ruff check .` must be clean repo-wide before any commit.
- TDD for behavior changes: failing test first, then the implementation.
- Commit messages: conventional prefix (`feat:`, `fix:`, `style:`, `docs:`,
  `test:` for red test commits, `chore:` for version bumps).
- Action pins in `.github/workflows` are updated by Dependabot pull requests
  (`.github/dependabot.yml`), which must pass the same 7 checks as any change.

## Review protocol

- Reviews run through the **`audit-flow` skill**: an isolated read-only
  primary reviewer plus independent verification, with findings human-gated
  before any fix, commit, push, or PR. Reviewer agents never edit
  application code; fixes happen in a separate pass scoped to accepted
  findings only, and the audit receipt records reviewers, verdicts, and the
  validation run.
- Seat policy (current): implementers and initial reviews run on Sonnet;
  adversarial finding-verification, fix re-reviews, and final whole-branch
  reviews run on Opus. Implementation and the **initial task review run on
  separate agents**; the initial review verdicts spec compliance and code
  quality.
- An initial review's Critical/Important findings are **never acted on
  single-verified**: an independent **adversarial verification pass**
  (secondary seat, refute-first) tries to refute each finding. Only
  confirmed findings enter a fix round; refuted findings are parked with
  the refutation recorded.
- Every fix round ends with a **scoped re-review** (secondary seat) that
  verdicts each finding ADDRESSED/NOT ADDRESSED and checks the fix diff for
  new breakage.
- A final whole-branch review (secondary seat) gates completion and triages
  deferred minors.

## Decisions

- Do not silently decide contract, ABI, packaging, versioning, or
  publication questions. Ask the user one question at a time with a
  recommended answer; record confirmed decisions in `CONTEXT.md` here and,
  for hard-to-reverse trade-offs, an ADR. SDK-owned contract decisions get
  their ADR in this repo's `docs/adr/`, its own sequence from 0001; the
  founding Policy API decisions (RoboEval monorepo ADRs 0002–0005) still
  live in the monorepo until they are mirrored here (deferred).
- Provisional values (budget numbers, unfrozen profile pins, absent joint
  limits) are labeled provisional in code comments. Freezing them is a
  user-gated decision, not an implementation detail.
