# autonomy-budget

Reference implementation and simulation study for **["Error Budgets for Autonomy:
SLO-Driven Authority Management for Autonomous AI Operators"](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7765740)** (Ajin Baby, 2026).

AI operators are being granted standing authority over production
infrastructure. This library transplants SRE error-budget semantics onto that
authority:

- **`AutonomyBudget`** — a blast-radius-weighted error budget: wrong actions
  burn budget in proportion to realized severity over a rolling window, with
  fast-burn alerting and evidence-invalidating events (model/prompt updates)
  that reset the health streak.
- **`AuthorityLadder`** — the asymmetric fast-down/slow-up authority state
  machine (autonomous → supervised → advisory → disabled): demotion is
  immediate and mechanical on budget exhaustion or fast-burn; promotion
  requires a full healthy window, a dwell time, and affirmative concordance
  evidence; an optional hold-off (`demotion_holdoff`) stops verdicts still in
  the adjudication pipeline from demoting the operator twice.
- **`sim`** — the paper's simulation study: governance regimes (static tiers,
  per-action gating, AEB + ladder, baseline governors, full-knowledge oracle)
  over operator populations with step degradations (silent model updates) and
  gradual drifts (context rot), with optional adjudication lag.

## Paper

This repository is the companion code for the preprint **[Error Budgets for Autonomy: SLO-Driven Authority Management for Autonomous AI Operators](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7765740)**
(Ajin Baby, v1.0 on SSRN, DOI [10.2139/ssrn.7765740](https://doi.org/10.2139/ssrn.7765740), not peer reviewed).

v1.0 re-runs every experiment on the corrected semantics below (50 paired seeds
per cell, baseline governors, ablations). Every number in its tables comes from
`examples/extended_study.py` (`results/extended_study.json`) at release
[v0.2.0](https://github.com/ajinb/autonomy-budget/releases/tag/v0.2.0).

The earlier v0.3.1 (September 2026, with a correction dated 28 November 2026)
stays on [cloudandsre.com](https://cloudandsre.com/research/error-budgets-for-autonomy/)
([PDF](https://ajinb.github.io/research/error-budgets-for-autonomy/error-budgets-for-autonomy.pdf));
its numbers are superseded by v1.0.

```bibtex
@article{baby2026error,
  title   = {Error Budgets for Autonomy: SLO-Driven Authority Management for Autonomous AI Operators},
  author  = {Ajin Baby},
  journal = {SSRN Electronic Journal},
  year    = {2026},
  doi     = {10.2139/ssrn.7765740},
  url     = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7765740},
  note    = {Preprint, v1.0; not peer reviewed}
}
```

## Semantics corrected since v0.3 (defaults changed; v0.3 behaviour kept behind flags)

| Change | v0.3 behaviour | Now | Flag for v0.3 |
|---|---|---|---|
| Allowance denomination | over all actions, incl. those the per-action gate routes to review (1.64x looser than the SLO) | over governed (autonomously executed) actions only | `denominate_governed=False` |
| Lag-0 verdict delivery | applied after the tick's rung decision, while lagged verdicts land before it | every verdict lands at the top of its delivery tick (lag 0 = next tick); a constant lag L delays detection by exactly L − 1 h | `inline_lag0=True` |

## Extended study (50 paired seeds): baselines, ablations, admissibility

`examples/extended_study.py` regenerates every table of the extended study into
`results/extended_study.json` (a few minutes on a laptop; needs NumPy and
SciPy); `examples/extended_figures.py` draws the figures. It adds:

- **baseline governors** — a memoryless map `a = g(B)` from remaining budget, a
  severity-blind count budget, and a CUSUM demotion detector — next to static
  tiers, per-action gating, and the oracle;
- **single-rule ablations** — every design rule, switched off, produces a
  significant, measured failure (e.g. without the attribution rule cost rises
  from 1.05x to 8.9x the oracle's; without the asymmetry, 1.3 authority
  transitions become 27);
- **`admissibility(params, p_ok)`** — three design-time conditions (exhaustion
  granularity, fast-burn granularity, headroom z-score) that classify all 15
  configurations of the sensitivity sweep correctly;
- **dead-time overshoot** — under a lagged adjudication pipeline, in-flight
  verdicts drive the ladder below supervised in 70–100% of runs unless
  demotions are held off (`demotion_holdoff`) for the lag's 95th percentile.

## Errata (paper v0.3.1)

`examples/errata_v0_3_1.py` reproduces every number in the paper's v0.3.1
correction against the v0.3 semantics, which the simulator keeps behind the
flags above (about two minutes):

1. The E4 jitter effects on median, p90 and spread are not distinguishable
   from zero at 400 seeds.
2. `derived_allowance()` denominated the allowance over all actions, including
   the major class the per-action gate routes to review, so the budget was
   1.64x looser than its SLO. E1–E3 still confirm H1–H3 with the governed
   denomination; detection is about 2x faster than v0.3 reported.
3. A lag-0 verdict was applied after the tick's rung decision, a lagged one
   before it. Against a 1 h pipeline, constant lag L shifts detection by
   exactly L − 1 h in 400/400 seeds.
4. With 24–168 h of lag, in-flight verdicts push the ladder below supervised
   after the step in 42–98% of runs, at 3.5–6.6x the lag-0 cost (v0.3
   semantics; the corrected semantics give 70–100% and 5.4–7.0x).

## Run the study

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]" numpy scipy matplotlib
.venv/bin/python -m pytest                      # 44 tests
.venv/bin/python examples/extended_study.py     # every table of paper v1.0
.venv/bin/python examples/extended_figures.py   # figures
.venv/bin/python examples/errata_v0_3_1.py      # the v0.3.1 correction
```

`examples/paper_study.py` and `examples/adjudication_study.py` keep the 20-seed
design of v0.3; under the corrected defaults they no longer reproduce the v0.3
numbers (set the v0.3 flags for that).

## Headline results (corrected semantics; 50 paired seeds per cell)

- **Static tiers are U-shaped; the budget tracks the oracle.** Static-autonomous
  costs 4.5x the budget-governed regime under a silent step degradation;
  static-supervised costs 3.9x it for a reliable operator. AEB governance stays
  within about 5% of the full-knowledge rung oracle on degrading operators.
- **Burn-rate demotion detects silent degradation 5.1–12.4x sooner than monthly
  track-record review** (at 0.1 incidents/h, 10 of 50 runs are demoted before
  the step: the allowance, 0.84, is smaller than one moderate error).
- **The asymmetry is load-bearing:** under 2% adjudication noise a symmetric
  ladder makes 19.4 transitions to the ladder's 1.3 and a memoryless `g(B)` map
  29.6, with about twice the realized harm.
- **Adjudication lag:** a constant lag delays detection by exactly the added
  delay; lag variance widens the spread (sd +16–43%) without raising the mean;
  without a hold-off, in-flight verdicts push the ladder below supervised in
  35–50 of 50 runs at 5–7x the cost, and a hold-off at the lag's p95 removes it.

Design rules the simulation surfaced, each measured by ablation:

1. **Denominate the allowance in expected volume of autonomously executed
   actions** (`(1 − SLO) × governed volume × expected severity`). A fixed
   allowance exhausts N× faster at N× traffic; counting gate-reviewed actions
   makes the budget 1.6x looser than its SLO.
2. **Supervised-mode wrongness enters the evidence stream, not the budget.**
   The executing authority for an approved action is the human; burning
   human-approved executions creates a demotion spiral (8.8–8.9x the oracle's
   cost).
3. **Hold off demotions for the adjudication pipeline's tail latency.**

[Apache-2.0](LICENSE).
