# Runtime-Governed Autonomous Cyber Defence

`runtime_governed_acd` is a research framework for studying a simple but important
separation: an autonomous defender proposes an action, and a runtime governor decides
whether that action is legal, timely, affordable, and safe enough to execute. The
repository pairs that architecture with deterministic traces, metric reconciliation,
pre-registered experiments, and explicit claim boundaries.

It is not a production IDS, a real cyber range, an offensive-security tool, or a new RL
algorithm. The base simulator uses synthetic local attack dynamics only: no network
scanning, exploitation, credential access, malware, persistence, or third-party traffic
is implemented.

> The paper MVP is frozen. Post-MVP work—CAGE, replay controls, hardware observability,
> and any future integrations—lives in separate evidence packages and must not be folded
> into the frozen paper without an explicit publication decision.

## Start Here

Repository artefacts, not this overview or prior chat, are authoritative. Read in this
order before planning or running research work:

1. [Migration handoff](docs/SESSION_MIGRATION_HANDOFF_20260623.md) — mandatory reading
   order, runtime, active contracts, and exact current gate.
2. [Agent entry point](docs/START_HERE_FOR_AGENTS.md) — concise project orientation.
3. [Project state](docs/PROJECT_STATE.md) — portfolio-level current status.
4. [Evidence register](docs/EVIDENCE_REGISTER.md) — supported facts, scope, limitations,
   and next validations.
5. [Forward roadmap](docs/POST_MVP_FORWARD_ROADMAP.md) — canonical ordering of future
   research branches.

## Portfolio Status — 2026-06-24

| Branch | Status | Evidence / boundary |
| --- | --- | --- |
| Frozen paper MVP | Frozen | Release-ready bounded simulation-first paper; no post-MVP result is a paper claim. |
| Post-MVP guard v2 programme | Complete, bounded | Stronger deterministic software evidence and explicit limits; see the [extension narrative](docs/POST_MVP_EXTENSION_NARRATIVE.md). |
| Order 5 public-observation attacker | Complete screening | The original public-versus-blind comparison had a schedule-intensity confound. |
| Order 5b schedule-matched replay | Complete, heterogeneous | 720 deterministic 60-step episodes; exact schedules/replay integrity pass; 2/12 strata support the adverse threshold in both partitions, 7 are mixed, 3 show no support. No global public-feedback advantage is claimed. |
| Order 7 CAGE-2 transfer | Parked | The reviewed Restore-to-Remove governor was mechanically viable but harmful in both fixed Scenario1b/Scenario2 partitions; no tuning, substitution, or transfer claim. |
| Order 8 CAGE4 Enterprise | Parked | Official Python 3.13 declared-dependency preflight excluded it; do not downgrade Python, repair dependencies, or substitute an environment. |
| Order 9 external-environment screen | Complete, no selection | Candidates failed the Python 3.13/native-Windows or direct-interface evidence gate. |

**One overall current gate:** select and hostile-review a genuinely distinct external
environment or research question. The Order 7 and Order 8 stops are evidence, not
obstacles to work around; Order 5b is complete and not a tuning surface.

## What the Framework Does

```mermaid
flowchart LR
  A[Defender proposes action] --> B[Runtime shield / governor]
  B --> C{Legality, lifecycle, budget,<br/>cooldown, evidence gates}
  C -->|allow| D[Execute in synthetic environment]
  C -->|redirect / block / defer| D
  D --> E[JSONL action-lifecycle trace]
  E --> F[Metrics, reconciliation,<br/>trace validation, manifests]
  F --> G[Bounded research claim or<br/>recorded negative result]
```

Core capabilities include:

- A deterministic cyber-defence simulator with six bounded defensive actions, synthetic
  attacker pressure, benign load, and fixed episode horizons.
- A degraded-simulation wrapper for delayed/noisy observations, delayed actions, action
  failures, and latency metadata.
- Defender baselines: no defence, static rules, heuristic defender, risky autonomous
  stub, and separately scoped PPO evaluation agents.
- A runtime shield that can apply legality checks, cooldowns, action-class budgets,
  anti-oscillation rules, lifecycle-aware safe-mode handling, evidence gates, and
  explicitly opt-in witness or human-escalation paths.
- JSONL traces with proposal, shield decision, execution, delayed-action, effect, and
  metric events; metrics are reconciled against trace/state evidence where a study
  requires it.
- Hardware-adjacent, safety-bounded components for dry-run/HIL lifecycle logging,
  Raspberry Pi/Pico shadow observability, and calibration groundwork. These do not imply
  control authority or real HIL deployment.

## Evidence at a Glance

### Frozen MVP

The frozen MVP supports a bounded deterministic/PPO-simulation case that runtime shield
structure matters. Its candidate reduced attack success while increasing contested
uncontained exposure; action-class budgets are the dominant mechanism and delayed
high-regret effects are common lifecycle pressure. This is not universal superiority,
deployment validity, hardware proof, or formal safety proof.

### Post-MVP guard programme

The post-MVP work developed an opt-in coverage-continuity guard and then a v2 decoupled
refresh variant. The result is bounded software evidence with confirmation, scenario
variation, attacker-variation, PPO reuse, and explicit failure regimes. The current
source of truth is the [extension narrative](docs/POST_MVP_EXTENSION_NARRATIVE.md), not
this summary.

### Order 5b: schedule-matched attacker replay

Order 5b isolates a narrower question than the initial transparent-attacker screen:
does current public observation matter after the attacker’s realised scale sequence is
held fixed? Every public source schedule was replayed on a different fixed seed under a
neutral observation contract.

- Comparator: public-belief arm minus seed-permuted replay.
- Horizon and partitions: 60 steps; 15 reference and 15 held-out source/replay pairs
  per defender/tier/variant stratum.
- Primary metric: attacker-success rate. Secondary metric: post-step defender exposure
  duration (lower is better for the defender). Context metric: delayed high-regret
  effects.
- Integrity: 360 stored source schedules, 360 exact replay audits, 0/720 exposed-step
  reconciliation mismatches, and 0 trace failures/warnings (127 informational
  provenance records remain visible).
- Result: two of twelve strata meet the pre-registered adverse threshold in both
  partitions; seven are mixed and three have no supported advantage. This is a
  heterogeneous, stratum-local deterministic result—not a global feedback,
  learning-attacker, or real-adversary claim.

Read the [Order 5b output review](docs/POST_MVP_ORDER5B_SCHEDULE_MATCHED_REPLAY_OUTPUT_REVIEW.md)
before extending that line of work.

### External-transfer limits are retained honestly

Order 7’s CAGE-2 adapter path was mechanically feasible, but the tested governor was
harmful in its two fixed CAGE scenarios: relative to candidate passthrough, its primary
unavailable-service / retention privileged-Red durations increased from `43.8 / 44.6`
to `78.8 / 79.8` post-round timesteps per 100-round reference episode, and from
`42.1 / 42.95` to `75.0 / 76.0` in the held-out partition (lower is better). This is a
bounded negative transfer result, not a general transfer failure. See the
[Order 7 output review](docs/POST_MVP_ORDER7_CAGE2_SCENARIO_REGIME_MATRIX_OUTPUT_REVIEW.md).

Order 8 CAGE4 is an equally important negative acquisition result: its unmodified
declared Python 3.13 dependency path could not resolve. The branch is parked, not
repaired. See the [Order 8 preflight output review](docs/POST_MVP_ORDER8_CAGE4_ENTERPRISE_PREFLIGHT_OUTPUT_REVIEW.md).

## Repository Layout

| Path | Contents |
| --- | --- |
| `src/rgacd/agents/` | Defender agents, PPO evaluation wrappers, and baseline policies. |
| `src/rgacd/envs/` | Synthetic environment, action semantics, degradation wrapper, rewards, and opt-in attacker modes. |
| `src/rgacd/shield/` | Runtime-shield configuration and decision logic. |
| `src/rgacd/experiments/` | Config loading, deterministic seeding, environment/agent/shield builders, and generic runner. |
| `src/rgacd/analysis/` | Metrics, trace validation, reconciliation, result analyses, and branch-specific contracts. |
| `src/rgacd/hil/`, `src/rgacd/hardware/` | Dry-run, shadow-observability, readiness, and local sandbox abstractions. |
| `configs/` | Versioned experimental and research-contract YAML files. |
| `scripts/` | Explicit runners, analyses, preflight checks, and report builders. |
| `tests/` | Regression tests for simulator, governor, trace, result, and documentation contracts. |
| `results/` | Committed evidence packages, manifests, logs, summaries, and reviews. |
| `docs/` | Scope, designs, preregistrations, hostile reviews, output reviews, and canonical handoffs. |

## Local Setup

The currently verified runtime is `C:\Users\Lucas\miniconda3\python.exe` (Python
3.13.9). On another machine, use an explicitly selected Python 3.13 interpreter and do
not assume that an unqualified `python` resolves to the correct environment.

```powershell
$py = 'C:\Users\Lucas\miniconda3\python.exe'
& $py --version
& $py -m pip install -e '.[dev]'
```

Run from the repository root. The project uses a `src/` layout; editable installation
is the preferred approach. For a one-off module command without installation:

```powershell
$env:PYTHONPATH = 'src'
& $py -m rgacd.experiments.runner configs/experiment_mvp_matrix.yaml
```

## Verification

```powershell
$py = 'C:\Users\Lucas\miniconda3\python.exe'
& $py -m compileall -q src scripts tests
& $py -m pytest -q
```

The latest full run completed cleanly: **721 passed** under Python 3.13.9 after the
Order 5b branch and README refresh.
For a quicker current-branch check:

```powershell
& $py -m pytest -q `
  tests/test_order5b_schedule_matched_replay_execution.py `
  tests/test_order5b_schedule_matched_replay_plan.py `
  tests/test_order9_selection_and_order5b_readiness_reviews.py `
  tests/test_thesis_documentation_hierarchy.py `
  tests/test_release_integrity.py
```

Do not rerun a committed research matrix merely as a verification step. Result packages
have their own output directories, manifests, trace checks, and no-overwrite contracts.

## Safe Demonstration Run

The baseline MVP matrix is a synthetic local simulation:

```powershell
$env:PYTHONPATH = 'src'
& $py -m rgacd.experiments.runner configs/experiment_mvp_matrix.yaml `
  --output-dir results/mvp_matrix_demo
```

It evaluates the baseline defender set across clean and degraded tiers and writes JSONL
logs, `metrics.csv`, and plots to the chosen output directory. Treat any new output as
a local demonstration—not as evidence replacing the committed result packages.

## Research Workflow and Non-Negotiable Gates

Every research branch follows this sequence:

1. State a bounded question and identify its gate: planning, review, implementation,
   feasibility, matrix execution, output review, or publication.
2. Freeze the scope before outcome execution: candidate interfaces, cells, variants,
   seeds, metrics, thresholds, stop rules, exclusions, and interpretation routes.
3. Hostile-review the plan. An unavailable dependency, interface, or strategy is
   recorded as excluded; it is never silently substituted.
4. Implement only the reviewed contract, with regression tests and provenance.
5. Execute only when explicitly authorized; preserve raw/trace evidence, manifests,
   parity/reconciliation checks, and no-overwrite behavior.
6. Hostile-review the output, preserve negative and mixed results, update the canonical
   documentation, and keep the frozen paper separate.

The [session migration handoff](docs/SESSION_MIGRATION_HANDOFF_20260623.md) defines the
mandatory reading order and active machine contracts in detail.

## Integration Roadmap

These are integration directions, not a permission slip to implement them together.
Each row requires its own selection, preregistration, hostile review, and explicit
execution authorization.

```mermaid
flowchart TD
  G[Current gate:<br/>select a distinct environment or question] --> E[External environment / question selection]
  E -->|passes Python 3.13, provenance,<br/>interface, metric and semantic gates| P[Preflight and semantic audit]
  P --> F[No-op parity + mechanical feasibility]
  F --> M[Reviewed transfer matrix]
  E -->|fails a gate| X[Record exclusion; do not substitute]

  G --> H[Hardware and systems integration]
  H --> HS[Pico shadow reliability / observability]
  H --> HP[Pi timing and calibration groundwork]
  HP --> HR[Real HIL only with separate approval,<br/>design, and readiness]

  G --> R[Software research question]
  R --> PP[PPO reuse or retraining study]
  R --> Q[Quorum / HiTL authority design]
  R --> J[Jetson or edge-inference evaluation]
```

| Integration | Why it is useful | Required gate before any execution | Current boundary |
| --- | --- | --- | --- |
| **New external environment** | Tests whether the separable-governor method survives genuinely different action semantics. | Review-only screen of 2–3 candidates: Python 3.13 viability, pinned source, direct observable legality, native lifecycle metric, nontrivial candidate policy, and non-doomed action relationship. Then hostile semantic review. | No candidate currently selected. Do not repair CAGE4, downgrade Python, substitute Meander, or retune CAGE-2. |
| **External-environment transfer matrix** | Produces comparative evidence only after a semantically worthwhile environment passes preflight. | Reviewed preflight → no-op parity → mechanical feasibility → frozen matrix plan/review. | Parked until an eligible environment exists. |
| **Pico shadow reliability** | Extends witness observability: identity, timing, fault accounting, and zero action drift. | New bounded design for the exact reliability question and a no-control/noninterference review. | Shadow observation can continue; it does not grant quorum or action authority. |
| **Pi timing / digital-twin calibration** | Connects lifecycle timing evidence to simulator assumptions without treating a lab fixture as deployment. | Fixed fixture, measured-timing provenance, transfer-error thresholds, and calibration review. | Calibration is groundwork; do not claim a calibrated operational twin without its own accepted evidence. |
| **Real HIL** | Tests bounded lifecycle behavior in a controlled target environment. | Human approval file, approved target, safety design, readiness pass, and separately reviewed execution plan. | No real-HIL or production/OT authority follows from dry-run or shadow results. |
| **PPO extensions** | Tests policy/governor interaction beyond fixed baselines. | Reuse-evaluation first; any retraining requires frozen checkpoints/configs, seed protocol, and a hostile plan review. | Simulation only; retain v0 comparator and do not tune shields from a single PPO result. |
| **Witness quorum / human-in-the-loop** | Examines explicit authority, latency, failure policy, and auditability. | Separate control-authority design fixing fail-open/closed policy, quorum threshold, timeout behavior, and trace contracts. | Shadow votes are observation only; they do not currently govern actions. |
| **Jetson / edge inference** | Evaluates resource and timing constraints at the edge. | Hardware-specific safety and measurement plan that keeps action authority bounded. | Parked; not a frozen-paper or deployment feature. |

## Safety and Claim Boundaries

- Keep the frozen paper separate from post-MVP evidence.
- Do not invent results, citations, environment support, or a successful integration.
- Do not silently substitute an unavailable strategy, interface, dependency, environment,
  or metric.
- Do not claim real HIL, production/OT validity, deployment readiness, universal
  superiority, external transfer, formal safety, or statistical population inference
  unless a reviewed evidence package directly supports that exact claim.
- Hardware-facing code is dry-run or shadow by default. A local sandbox lifecycle is not
  a licence to touch services, networks, firewall rules, GPIO, or unowned processes.
- Preserve negative and mixed findings. They are part of the research record.

## Further Documentation

- [Frozen paper](docs/PAPER_FULL_DRAFT.md)
- [Metrics and scope](docs/METRICS.md)
- [Delayed action semantics](docs/DELAYED_ACTIONS.md)
- [Artifact index](docs/ARTIFACT_INDEX.md)
- [Future session handoff](docs/FUTURE_SESSION_HANDOFF.md)
- [Change log](CHANGED.md), [progress log](PROGRESS.md), and [session record](SESSION.md)

For a new research task, begin with the mandatory reading order—not with a runner.
