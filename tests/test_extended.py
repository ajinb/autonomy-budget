"""Extended-study additions: governed denomination, baseline governors,
severity-skewed operators, fast-burn granularity."""

from autonomy_budget.budget import AutonomyBudget, CusumDetector
from autonomy_budget.sim import (
    SimParams, Operator, run_sim, derived_allowance, governed_mass,
    EXPECTED_SEVERITY, REGIME_AEB, REGIME_MEMORYLESS, REGIME_CUSUM,
)


def test_allowance_is_denominated_over_governed_actions_only():
    gated = SimParams()
    legacy = SimParams(denominate_governed=False)
    ungated = SimParams(gate_major=False)
    share, mass = governed_mass(gated)
    assert abs(share - 0.95) < 1e-9 and abs(mass - 0.39) < 1e-9
    # the v0.3 allowance was looser by E[sev] / E[sev; non-major]
    ratio = derived_allowance(legacy) / derived_allowance(gated)
    assert abs(ratio - EXPECTED_SEVERITY / 0.39) < 1e-9
    # with no gate, every action is governed and the two coincide
    assert derived_allowance(ungated) == derived_allowance(legacy)


def test_fast_burn_multiplier_below_single_event_weight_trips_on_one_event():
    # allowance 4.212 over 720 h -> 24 h nominal 0.1404; x7 = 0.98 < 1.0
    for mult, expect in ((7.0, True), (10.0, False)):
        b = AutonomyBudget(4.212, 720, 24, mult)
        b.record_wrong_action(10, 1.0)  # one moderate-class wrong action
        assert b.fast_burn_alert(10) is expect


def test_step_detected_under_corrected_denomination_across_seeds():
    op = Operator(base_rate=0.01, step_at=1000, step_to=0.4)
    detected = [run_sim(op, REGIME_AEB, SimParams(seed=s, horizon=3000)).detection_latency
                for s in range(10)]
    hits = [d for d in detected if d is not None]
    assert len(hits) >= 8
    assert sorted(hits)[len(hits) // 2] < 200


def test_memoryless_mapping_oscillates_where_the_ladder_does_not():
    op = Operator(base_rate=0.01, step_at=720, step_to=0.30)
    ladder = [len(run_sim(op, REGIME_AEB, SimParams(seed=s)).transitions) for s in range(5)]
    memless = [len(run_sim(op, REGIME_MEMORYLESS, SimParams(seed=s)).transitions) for s in range(5)]
    assert max(ladder) <= 2
    assert min(memless) >= 5


def test_severity_blind_budget_demotes_a_noisy_but_harmless_operator():
    op = Operator(base_rate=0.0, class_rates={0.2: 0.08, 1.0: 0.005, 5.0: 0.005})
    toil = {}
    for weighting in ("severity", "count"):
        rs = [run_sim(op, REGIME_AEB, SimParams(seed=s, gate_major=False, burn_weighting=weighting))
              for s in range(6)]
        toil[weighting] = sum(r.toil for r in rs) / len(rs)
    assert toil["count"] > 2 * toil["severity"]


def test_severity_weighting_detects_a_major_class_degradation_faster():
    op = Operator(base_rate=0.0, step_at=720,
                  class_rates={0.2: 0.01, 1.0: 0.01, 5.0: 0.01},
                  class_rates_after={0.2: 0.01, 1.0: 0.01, 5.0: 0.60})
    lat = {}
    for weighting in ("severity", "count"):
        ls = [run_sim(op, REGIME_AEB, SimParams(seed=s, gate_major=False, burn_weighting=weighting,
                                                horizon=3000)).detection_latency for s in range(8)]
        ls = [x for x in ls if x is not None]
        lat[weighting] = sorted(ls)[len(ls) // 2]
    assert lat["severity"] < lat["count"]


def test_cusum_alarm_restarts_and_reports_once():
    c = CusumDetector(k=0.1, h=1.0)
    for t in range(3):
        c.record_wrong_action(t, 0.6)   # S: 0.5, 1.0 -> alarm at t=1, restart
    assert c.exhausted(3) is True
    assert c.exhausted(4) is False      # one-shot
    assert c.healthy_for(10) == 9


def _first_demotion(seed, lag, holdoff=0):
    op = Operator(0.01, step_at=720 + (seed * 720) // 50, step_to=0.30)
    r = run_sim(op, REGIME_AEB, SimParams(seed=seed, horizon=3000, adjudication_lag=lag,
                                          demotion_holdoff=holdoff))
    downs = [t for (t, old, new) in r.transitions if new < old]
    return (downs[0] if downs else None), r


def test_constant_lag_translates_the_first_demotion_exactly_for_every_seed():
    # one delivery convention for every lag: the budget observes the same
    # burn process shifted by the lag, so the first threshold crossing moves
    # by exactly lag - 1 ticks (lag 0 already delivers at the next tick)
    for seed in range(30):
        base, _ = _first_demotion(seed, 0)
        for lag in (24, 72):
            shifted, _ = _first_demotion(seed, lag)
            assert shifted == base + lag - 1


def test_in_flight_verdicts_overshoot_without_holdoff_and_not_with_it():
    # seed 31: after the lagged demotion, verdicts for actions executed while
    # still autonomous keep arriving and re-trigger demotion down the ladder
    _, r = _first_demotion(31, 72)
    assert min(new for (_, _, new) in r.transitions) < 2      # below supervised
    _, r = _first_demotion(31, 72, holdoff=72)
    assert min(new for (_, _, new) in r.transitions) == 2


def test_admissibility_flags_the_violating_policies():
    from autonomy_budget.sim import admissibility
    ok = admissibility(SimParams(), p_ok=0.01)
    assert ok["admissible"] and abs(ok["allowance"] - 4.212) < 1e-9
    assert not admissibility(SimParams(incident_rate=0.1), 0.01)["C1"]      # A = 0.84 < 1
    assert not admissibility(SimParams(fast_burn_multiplier=7.0), 0.01)["C2"]  # 0.98 < 1
    assert not admissibility(SimParams(adjudication_noise=0.02), 0.01)["C3"]  # no headroom
