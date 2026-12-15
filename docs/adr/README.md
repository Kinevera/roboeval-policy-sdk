# Architecture decision records

Decisions this SDK owns — the participant contract, its loading rules, and the shape of what
participants write against. Each record states the context, the decision, and what it costs.

The numbering is this repo's own sequence, starting at 0001. It does not continue the RoboEval
monorepo's sequence, and the two overlap: the founding Policy API decisions (RoboEval monorepo
ADRs 0002–0005) still live in the monorepo and are not mirrored here yet. Always name a monorepo
record as "RoboEval monorepo ADR-000N" to keep the two sequences apart.

Each record's own Status line carries the date it was accepted.

| ADR | Title | Status |
| --- | --- | --- |
| [0001](0001-factory-function-entrypoints.md) | Factory-function entrypoints | Accepted |
| [0002](0002-optional-policy-base-class.md) | Optional `Policy` base class | Accepted |
| [0003](0003-policy-api-openarm-code-v1.md) | A second Policy API, `openarm-code-v1` | Accepted |
| [0004](0004-optional-self-verdict-and-episode-report.md) | Optional self-verdict and episode report | Accepted |
