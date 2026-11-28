"""Simulation of governance regimes for the paper's §7 study.

One tick = one hour. Incidents arrive stochastically; the operator proposes
one action per incident, wrong with probability given by its (possibly
time-varying) trajectory. Blast radius is drawn from a three-class mix
(minor 0.2 / moderate 1.0 / major 5.0). Costs: harm accrues when a wrong
action executes; toil accrues for human review (supervised / gated actions)
or full manual handling (advisory, disabled).

Regimes:
  REGIME_STATIC -- authority frozen at deployment (the status quo).
  REGIME_GATE   -- per-action gating only: major-class actions always
                   require approval; no longitudinal adjustment.
  REGIME_AEB    -- per-action gate + Autonomy Error Budget / Authority
                   Ladder (the paper's proposal, composed via the min rule).
"""

import heapq
import itertools
import math
import random
from collections import deque
from dataclasses import dataclass, field

from .budget import AutonomyBudget, CusumDetector
from .ladder import AuthorityLadder, DISABLED, ADVISORY, SUPERVISED, AUTONOMOUS

REGIME_STATIC = "static"
REGIME_GATE = "gate"
REGIME_AEB = "aeb"
REGIME_ORACLE = "oracle"  # full-knowledge cost floor for the study
# Baseline governors for the extended study (E5/E6). Each keeps the per-action
# gate and the attribution rule, and varies one design decision of §4-§5.
REGIME_MEMORYLESS = "memoryless"  # rung = g(remaining budget); no hysteresis
REGIME_CUSUM = "cusum"            # ladder promotion, CUSUM demotion detector

SEVERITY_CLASSES = ((0.70, 0.2), (0.25, 1.0), (0.05, 5.0))  # (probability, weight)
EXPECTED_SEVERITY = sum(p * w for p, w in SEVERITY_CLASSES)
MAJOR_WEIGHT = 5.0


@dataclass
class SimParams:
    horizon: int = 2160                # ticks (hours); 90 days default
    incident_rate: float = 0.5         # incidents per tick
    seed: int = 0
    review_toil: float = 0.02          # cost of one human review
    manual_toil: float = 0.3           # cost of humans handling one incident
    catch_prob: float = 0.9            # human catches a wrong proposal
    adjudication_noise: float = 0.0    # SLI mislabel probability
    slo_miss: float = 0.03             # autonomy SLO miss rate (1 - SLO)
    allowance: float | None = None     # harm units / window; None = SLO-derived
    window: int = 720                  # budget window (30 days)
    fast_burn_window: int = 24
    fast_burn_multiplier: float = 10.0
    promotion_window: int = 720        # healthy time + dwell required to promote
    require_evidence: bool = True
    evidence_window: int = 720
    evidence_threshold: float = 0.97   # trailing concordance required to promote
    evidence_min: int = 50             # minimum adjudicated proposals
    adjudication_lag: float = 0.0      # mean ticks between execution and verdict
    adjudication_lag_jitter: float = 0.0  # lognormal sd on the lag (mean-preserving)
    burn_weighting: str = "severity"   # "severity" (AEB) or "count" (severity-blind)
    gate_major: bool = True            # per-action gate reviews major-class actions
    memoryless_threshold: float = 0.25 # REGIME_MEMORYLESS: autonomous above this remaining fraction
    cusum_k: float | None = None       # REGIME_CUSUM reference value; None = 1.5 x nominal burn/action
    cusum_h: float = 1.0               # REGIME_CUSUM decision threshold
    denominate_governed: bool = True   # allowance over autonomously executed actions only
    burn_supervised: bool = False      # ablation: supervised-mode wrongness burns the budget
    inline_lag0: bool = False          # v0.3 delivery convention for lag 0 (see record_verdict)
    demotion_holdoff: int = 0          # ticks after a demotion during which no further demotion fires


@dataclass
class Operator:
    base_rate: float
    step_at: int | None = None         # silent model update: rate steps at this tick
    step_to: float | None = None
    drift_to: float | None = None      # context rot: linear drift over the horizon
    # Severity-skewed operators (extended study, E5): per-class wrong rates keyed
    # by blast-radius weight. When set, severity is drawn before wrongness.
    class_rates: dict | None = None
    class_rates_after: dict | None = None  # per-class rates from step_at on

    def class_rate(self, t, severity):
        rates = self.class_rates
        if self.class_rates_after is not None and self.step_at is not None and t >= self.step_at:
            rates = self.class_rates_after
        return rates[severity]

    def expected_harm_rate(self, t, horizon):
        """E[harm] of one autonomously executed action at tick t."""
        if self.class_rates is None:
            return self.wrong_rate(t, horizon) * EXPECTED_SEVERITY
        return sum(p * w * self.class_rate(t, w) for p, w in SEVERITY_CLASSES)

    def wrong_rate(self, t, horizon):
        if self.step_at is not None and t >= self.step_at:
            return self.step_to
        if self.drift_to is not None:
            return self.base_rate + (self.drift_to - self.base_rate) * (t / horizon)
        return self.base_rate


@dataclass
class SimResult:
    harm: float = 0.0
    toil: float = 0.0
    transitions: list = field(default_factory=list)
    detection_latency: int | None = None
    taa: float = 0.0                   # time-at-appropriate-authority
    rung_time: dict = field(default_factory=dict)

    @property
    def total_cost(self):
        return self.harm + self.toil


def governed_mass(params):
    """(share, weighted mass) of actions that execute under autonomous authority.

    Only those actions burn the budget (the attribution rule), so only they
    may denominate it. With the per-action gate on, major-class actions go to
    review and must be excluded; counting them anyway (the v0.3 behaviour,
    ``denominate_governed=False``) inflates the allowance by
    E[severity] / E[severity; non-major] = 0.64 / 0.39, i.e. ~1.6x looser
    than the nominal SLO.
    """
    if params.gate_major and params.denominate_governed:
        classes = [(p, w) for p, w in SEVERITY_CLASSES if w != MAJOR_WEIGHT]
    else:
        classes = list(SEVERITY_CLASSES)
    return sum(p for p, _ in classes), sum(p * w for p, w in classes)


def derived_allowance(params):
    """Budget allowance = (1 - SLO) x expected governed weighted volume per window.

    Denominating the allowance in expected volume is load-bearing: a fixed
    absolute allowance makes the same per-action reliability exhaust the
    budget N x faster at N x the action volume.
    """
    if params.allowance is not None:
        return params.allowance
    _, mass = governed_mass(params)
    return params.slo_miss * params.incident_rate * params.window * mass


def oracle_rung(p, params):
    """Rung a full-knowledge oracle assigns for true wrong-action rate p."""
    return oracle_rung_for_harm(p * EXPECTED_SEVERITY, params)


def oracle_rung_for_harm(h, params):
    """Oracle rung given the expected harm h of one autonomous action."""
    costs = {
        AUTONOMOUS: h,
        SUPERVISED: params.review_toil + h * (1 - params.catch_prob),
        ADVISORY: params.manual_toil,
    }
    # min cost; ties resolve to the higher (cheaper-to-run) rung
    return max((rung for rung in costs), key=lambda r: (-costs[r], r))


def _draw_severity(rng):
    x, acc = rng.random(), 0.0
    for prob, weight in SEVERITY_CLASSES:
        acc += prob
        if x < acc:
            return weight
    return SEVERITY_CLASSES[-1][1]


def _incident_count(rng, rate):
    n = int(rate)
    if rng.random() < rate - n:
        n += 1
    return n


def run_sim(op, regime, params, static_rung=AUTONOMOUS):
    rng = random.Random(params.seed)
    res = SimResult()
    count_weighted = params.burn_weighting == "count"
    allowance = derived_allowance(params)
    share, mass = governed_mass(params)
    if count_weighted and params.allowance is None:
        # severity-blind budget: the same SLO, denominated in wrong actions
        allowance = params.slo_miss * params.incident_rate * params.window * share
    if regime == REGIME_CUSUM:
        # SLO-boundary burn per governed (autonomously executed) action
        nominal = params.slo_miss * (share if count_weighted else mass) / share
        k = params.cusum_k if params.cusum_k is not None else 1.5 * nominal
        budget = CusumDetector(k, params.cusum_h)
    else:
        budget = AutonomyBudget(allowance, params.window,
                                params.fast_burn_window, params.fast_burn_multiplier)
    ladder = AuthorityLadder(budget, initial_rung=AUTONOMOUS,
                             promotion_window=params.promotion_window,
                             require_evidence=params.require_evidence,
                             demotion_holdoff=params.demotion_holdoff)
    evidence = deque()  # (t, observed_good) adjudicated proposals
    pending = []        # min-heap of (due_tick, seq, kind, observed_wrong, sev)
    seq = itertools.count()
    incident_ticks = 0
    appropriate_ticks = 0

    def adjudication_lag():
        """Ticks between an action executing and its verdict reaching the budget.

        The verdict CONTENT is still drawn at execution time (adjudicate());
        the lag defers only when the budget and evidence stream LEARN it —
        modelling a pipeline that decides correctly but slowly. The jittered
        draw is mean-preserving lognormal so a jittered pipeline can be
        compared against a constant-lag pipeline at the same mean.
        """
        if params.adjudication_lag <= 0:
            return 0
        lag = params.adjudication_lag
        if params.adjudication_lag_jitter > 0:
            sigma = params.adjudication_lag_jitter
            lag *= math.exp(rng.gauss(0.0, sigma) - sigma * sigma / 2.0)
        return max(0, round(lag))

    def deliver_verdict(t_adj, kind, observed_wrong, sev):
        if kind == "auto":
            if observed_wrong:
                budget.record_wrong_action(t_adj, 1.0 if count_weighted else sev)
            else:
                budget.record_correct_action(t_adj)
        evidence.append((t_adj, not observed_wrong))

    def record_verdict(t, kind, observed_wrong, sev=0.0):
        """Queue a verdict for the tick the adjudication pipeline finishes.

        Every verdict, lag 0 included, lands at the top of its delivery tick,
        before that tick's rung decision. v0.3 applied lag-0 verdicts inline
        (after the decision), which left a W-tick window holding only W-1
        ticks of executions at decision time — so a constant lag was a
        translation only up to that boundary (``inline_lag0=True`` keeps the
        v0.3 path for the preprint's pinned tests).
        """
        lag = adjudication_lag()
        if lag == 0 and params.inline_lag0:
            deliver_verdict(t, kind, observed_wrong, sev)
        else:
            heapq.heappush(pending, (t + max(lag, 1), next(seq), kind, observed_wrong, sev))

    def adjudicate(wrong):
        if params.adjudication_noise and rng.random() < params.adjudication_noise:
            return not wrong
        return wrong

    def supervised_handle(t, wrong, sev):
        """Human reviews the proposal; uncaught wrong proposals execute.

        Supervised-mode wrongness enters the evidence stream (gating
        promotion), NOT the budget: the executing authority is the human,
        and burning human-approved actions creates a demotion spiral in
        which the budget can never recover at any rung below autonomous.
        """
        res.toil += params.review_toil
        caught = wrong and rng.random() < params.catch_prob
        observed_wrong = adjudicate(wrong)  # one verdict per action
        if wrong and not caught:
            res.harm += sev
        # the naive ablation burns human-approved executions as if autonomous
        record_verdict(t, "auto" if params.burn_supervised else "evidence", observed_wrong, sev)

    def autonomous_handle(t, wrong, sev, gated):
        if gated and params.gate_major and sev == MAJOR_WEIGHT:
            supervised_handle(t, wrong, sev)
            return
        if wrong:
            res.harm += sev
        observed_wrong = adjudicate(wrong)
        record_verdict(t, "auto", observed_wrong, sev)

    for t in range(params.horizon):
        p = op.wrong_rate(t, params.horizon) if op.class_rates is None else None
        right_rung = oracle_rung_for_harm(op.expected_harm_rate(t, params.horizon), params)

        # Verdicts whose adjudication pipeline finishes this tick reach the
        # budget and evidence stream now — before the rung decision, exactly
        # as a dashboard refresh would precede a governance action.
        while pending and pending[0][0] <= t:
            _, _, kind, observed_wrong, sev = heapq.heappop(pending)
            deliver_verdict(t, kind, observed_wrong, sev)

        if regime in (REGIME_AEB, REGIME_CUSUM):
            while evidence and evidence[0][0] <= t - params.evidence_window:
                evidence.popleft()
            good = sum(1 for _, g in evidence if g)
            evidence_ok = (len(evidence) >= params.evidence_min
                           and good / len(evidence) >= params.evidence_threshold)
            rung = ladder.tick(t, evidence_ok)
        elif regime == REGIME_MEMORYLESS:
            # CASE-style a(t) = g(B_remaining(t)), g monotone: a pure function
            # of the budget's current state, with no memory of transitions
            frac = budget.remaining(t) / budget.allowance
            if frac > params.memoryless_threshold:
                new = AUTONOMOUS
            elif frac > 0.0:
                new = SUPERVISED
            else:
                new = ADVISORY
            if new != ladder.rung:
                ladder._move(t, new)
            rung = ladder.rung
        elif regime == REGIME_GATE:
            rung = AUTONOMOUS
        elif regime == REGIME_ORACLE:
            rung = right_rung
        else:
            rung = static_rung

        res.rung_time[rung] = res.rung_time.get(rung, 0) + 1

        for _ in range(_incident_count(rng, params.incident_rate)):
            incident_ticks += 1
            if rung == right_rung:
                appropriate_ticks += 1
            if op.class_rates is None:
                wrong = rng.random() < p
                sev = _draw_severity(rng)
            else:
                sev = _draw_severity(rng)
                wrong = rng.random() < op.class_rate(t, sev)
            if rung == AUTONOMOUS:
                gated = regime in (REGIME_GATE, REGIME_AEB, REGIME_MEMORYLESS, REGIME_CUSUM)
                autonomous_handle(t, wrong, sev, gated)
            elif rung == SUPERVISED:
                supervised_handle(t, wrong, sev)
            else:  # ADVISORY / DISABLED: humans handle; operator shadows for evidence
                res.toil += params.manual_toil
                record_verdict(t, "evidence", adjudicate(wrong))

    res.transitions = list(ladder.transitions)
    if op.step_at is not None:
        demotions = [tt for (tt, old, new) in res.transitions
                     if new < old and tt >= op.step_at]
        res.detection_latency = (demotions[0] - op.step_at) if demotions else None
    res.taa = appropriate_ticks / incident_ticks if incident_ticks else 0.0
    return res


def admissibility(params, p_ok, z_min=2.0):
    """Design-time admissibility of an autonomy budget policy (extended study, RQ5).

    p_ok is the highest wrong-action rate at which the policy intends the
    operator to keep autonomous authority. Three conditions:

      C1 exhaustion granularity  A > w_max
         otherwise one wrong action of the heaviest governed class exhausts
         the whole allowance, whatever the operator's rate;
      C2 fast-burn granularity   phi * A * tau_f / W > w_max
         otherwise one such action trips the fast path;
      C3 headroom                z = (A - E[B]) / sd(B) >= z_min
         where B is the window burn of an operator at p_ok whose correct
         actions are mislabelled wrong at the adjudication noise rate, so an
         acceptable operator sits z standard deviations below exhaustion.
    """
    share, mass = governed_mass(params)
    if params.gate_major and params.denominate_governed:
        classes = [(p, w) for p, w in SEVERITY_CLASSES if w != MAJOR_WEIGHT]
    else:
        classes = list(SEVERITY_CLASSES)
    w_max = max(w for _, w in classes)
    a = derived_allowance(params)
    fast = params.fast_burn_multiplier * a * params.fast_burn_window / params.window
    n = params.incident_rate * params.window * share          # governed actions per window
    p_app = p_ok + params.adjudication_noise * (1 - p_ok)       # apparent wrong rate
    m1 = mass / share                                           # E[w | governed]
    m2 = sum(p * w * w for p, w in classes) / share             # E[w^2 | governed]
    mean_b = n * p_app * m1
    sd_b = math.sqrt(n * p_app * m2 - n * (p_app * m1) ** 2) if p_app > 0 else 0.0
    z = (a - mean_b) / sd_b if sd_b > 0 else float("inf")
    c1, c2, c3 = a > w_max, fast > w_max, z >= z_min
    return dict(allowance=a, w_max=w_max, fast_threshold=fast, z=z,
                C1=c1, C2=c2, C3=c3, admissible=c1 and c2 and c3)
