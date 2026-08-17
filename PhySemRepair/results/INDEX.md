# Selected Failure-15 Development Results

`failure15_selected_development` is a selected-attempt development artifact, not
a clean end-to-end run. It aggregates the machine-selected result available for
each of the 15 tasks after gate development. The aggregate records 14 released
plans and one attempt without a published plan, with 26 extra VLM calls.

These numbers describe gate release and certificate outcomes. They do not
measure physical robot execution success.

The 2026-07-28 human audit found that the released plans for Combination-18,
Combination-38, and Combination-39 are incorrect. It also recovered a
hash-bound, human-correct Week10 candidate for Desktop-20. The structured
corrections and packaged historical alternatives are in
[`failure15_human_adjudication_20260728/`](failure15_human_adjudication_20260728/).
Those alternatives come from different protocols and are not a clean-run
accuracy result.

The machine-readable aggregate is
[`selected_results.json`](failure15_selected_development/selected_results.json).
The immutable historical evidence is stored under
`failure15_selected_development/raw_evidence/`. Task directories retain the
original attempt names and internal evidence file names so that provenance
references remain interpretable.

## Authoritative attempts

| Task | Attempt | Released | Repair route | Extra VLM calls | Disposition |
|---|---:|:---:|---|---:|---|
| Desktop-16 | `attempt_001` | Yes | `replan_only` | 0 | `verified_guarded_replan` |
| Desktop-17 | `attempt_001` | Yes | `replan_only` | 0 | `verified_guarded_replan` |
| Desktop-18 | `attempt_001` | Yes | `replan_only` | 0 | `verified_guarded_replan` |
| Desktop-19 | `attempt_001` | Yes | `replan_only` | 0 | `verified_guarded_replan` |
| Desktop-20 | `attempt_001` | No | `targeted_joint_review` | 3 | `goal_review_abstained_after_three_attempts` |
| Kitchen-12 | `attempt_001` | Yes | `targeted_physical_review` | 5 | `verified_guarded_replan` |
| Kitchen-13 | `attempt_001` | Yes | `passthrough` | 0 | `verified_exact_passthrough` |
| Combination-8 | `attempt_001` | Yes | `passthrough` | 0 | `verified_exact_passthrough` |
| Combination-16 | `attempt_001` | Yes | `targeted_physical_review` | 3 | `verified_guarded_replan` |
| Combination-18 | `attempt_001` | Yes | `targeted_physical_review` | 4 | `verified_guarded_replan` |
| Combination-19 | `attempt_001` | Yes | `targeted_physical_review` | 3 | `verified_guarded_replan` |
| Combination-36 | `attempt_001` | Yes | `targeted_physical_review` | 2 | `verified_guarded_replan` |
| Combination-38 | `attempt_003` | Yes | `targeted_physical_review` | 2 | `verified_guarded_replan` |
| Combination-39 | `attempt_001` | Yes | `targeted_physical_review` | 2 | `verified_guarded_replan` |
| Combination-40 | `attempt_001` | Yes | `replan_only` | 2 | `verified_guarded_replan` |

`Combination-38/attempt_003` is the selected post-fix development result.
Earlier attempts 001 and 002 are intentionally absent. `Desktop-20` is retained
as the selected gate-v2 no-plan attempt: it has an error result and goal-review
failure evidence, but no published solution. This does not erase the separate
human-correct Week10 candidate recorded by the adjudication package.

## Included evidence

Each authoritative task directory under `raw_evidence/` contains its structured
JSON and text artifacts. These files are immutable historical run evidence.
Their internal `gate/` directory names, legacy week-oriented schema identifiers,
and original relative provenance paths are intentionally preserved for audit
integrity. They are not names used by the new project's API or by its future
output layout.

Runtime logs, machine-local tracebacks, generated PNG visualizations,
duplicated planner working directories, and per-attempt copies of the shared
meta-domain are intentionally excluded. Frozen benchmark inputs and canonical
images are under [`../benchmarks/failure15`](../benchmarks/failure15/).
