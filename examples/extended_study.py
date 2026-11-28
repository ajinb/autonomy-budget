"""Extended study: baselines, ablations, statistics.

Every cell runs 50 paired seeds (seed s drives the same incident stream under
every governor). Reported: mean with a 95% percentile-bootstrap CI, and, for
comparisons against the AEB + Authority Ladder, a two-sided Wilcoxon
signed-rank test on the paired seeds with the Vargha-Delaney A12 effect size
(A12 < 0.5 means the AEB value tends to be lower).

S1  Governors x operator archetypes: total cost, harm, transitions
    (AEB vs static tiers, per-action gate, memoryless g(B), severity-blind
    count budget, CUSUM detector, oracle).
S2  Severity-skewed operators: does blast-radius weighting matter?
S3  Detector trade-off: false demotions of an in-SLO operator vs detection
    latency of a degradation, sweeping each detector's threshold.
S4  One-at-a-time sensitivity of AEB/oracle cost ratio to model parameters.
S5  Detection latency vs monthly review and vs adjudication lag; S5b lag
    variance at a fixed mean (400 seeds).
S6  Single-rule ablations.
S7  Dead-time overshoot vs lag, with/without a demotion hold-off; S7b hold-off
    sizing under a jittered pipeline.
S8  Design-time admissibility (C1-C3) against S4's measured false demotions.

Run:  python examples/extended_study.py            (writes results/extended_study.json)
"""

import json
import math
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy.stats import levene, wilcoxon

from autonomy_budget.ladder import AUTONOMOUS, SUPERVISED
from autonomy_budget.sim import (
    SimParams, Operator, run_sim, admissibility,
    REGIME_STATIC, REGIME_GATE, REGIME_AEB, REGIME_ORACLE,
    REGIME_MEMORYLESS, REGIME_CUSUM,
)

SEEDS = list(range(50))
BOOT = 10_000
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "extended_study.json")

# ---------------------------------------------------------------- operators

ARCHETYPES = {
    "reliable":   dict(base_rate=0.01),
    "borderline": dict(base_rate=0.05),
    "drifting":   dict(base_rate=0.01, drift_to=0.15),
    "step":       dict(base_rate=0.01, step_at=720, step_to=0.30),
    "unreliable": dict(base_rate=0.20),
}

# S2: per-class wrong rates keyed by blast-radius weight (minor, moderate, major)
SKEWED = {
    # frequent harmless errors: count rate 5.8% > SLO miss, weighted burn below it
    "noisy-harmless": dict(base_rate=0.0, class_rates={0.2: 0.08, 1.0: 0.005, 5.0: 0.005}),
    # silent degradation confined to the major class (no per-action gate there)
    "rare-severe":    dict(base_rate=0.0, step_at=720,
                           class_rates={0.2: 0.01, 1.0: 0.01, 5.0: 0.01},
                           class_rates_after={0.2: 0.01, 1.0: 0.01, 5.0: 0.60}),
}

GOVERNORS = {
    "static-autonomous": (REGIME_STATIC, dict(static_rung=AUTONOMOUS), {}),
    "static-supervised": (REGIME_STATIC, dict(static_rung=SUPERVISED), {}),
    "per-action gate":   (REGIME_GATE, {}, {}),
    "memoryless g(B)":   (REGIME_MEMORYLESS, {}, {}),
    "count budget":      (REGIME_AEB, {}, dict(burn_weighting="count")),
    "CUSUM":             (REGIME_CUSUM, {}, dict(cusum_h=1.0)),
    "AEB + ladder":      (REGIME_AEB, {}, {}),
    "oracle":            (REGIME_ORACLE, {}, {}),
}


def _run(job):
    op_kw, regime, run_kw, param_kw, seed = job
    r = run_sim(Operator(**op_kw), regime, SimParams(seed=seed, **param_kw), **run_kw)
    demotions = sum(1 for (_, old, new) in r.transitions if new < old)
    return dict(cost=r.total_cost, harm=r.harm, toil=r.toil,
                transitions=len(r.transitions), demotions=demotions,
                latency=r.detection_latency, taa=r.taa)


def run_cells(pool, specs):
    """specs: {key: (op_kw, regime, run_kw, param_kw)} -> {key: [result per seed]}"""
    jobs, keys = [], []
    for key, (op_kw, regime, run_kw, param_kw) in specs.items():
        for s in SEEDS:
            jobs.append((op_kw, regime, run_kw, param_kw, s))
            keys.append(key)
    out = {k: [] for k in specs}
    for k, res in zip(keys, pool.map(_run, jobs, chunksize=8)):
        out[k].append(res)
    return out


# ---------------------------------------------------------------- statistics

_rng = np.random.default_rng(20261023)


def summary(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return dict(n=0)
    boots = _rng.choice(v, size=(BOOT, len(v)), replace=True).mean(axis=1)
    return dict(n=int(len(v)), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                median=float(np.median(v)), p90=float(np.percentile(v, 90)),
                ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))])


def a12(x, y):
    """Vargha-Delaney A12: P(X > Y) + 0.5 P(X = Y)."""
    gt = sum(1 for a in x for b in y if a > b)
    eq = sum(1 for a in x for b in y if a == b)
    return (gt + 0.5 * eq) / (len(x) * len(y))


def compare(aeb, other):
    """Paired two-sided Wilcoxon on seeds, plus A12(AEB, other)."""
    pairs = [(a, b) for a, b in zip(aeb, other) if a is not None and b is not None]
    x = [a for a, _ in pairs]
    y = [b for _, b in pairs]
    if len(pairs) < 5 or all(a == b for a, b in pairs):
        p = 1.0
    else:
        p = float(wilcoxon(x, y, zero_method="zsplit").pvalue)
    return dict(p=p, a12=a12(x, y))


def fmt(s):
    if s.get("n", 0) == 0:
        return "   n/a"
    return f"{s['mean']:7.1f} [{s['ci'][0]:6.1f},{s['ci'][1]:6.1f}]"


# ---------------------------------------------------------------- studies

def s1(pool, results):
    print("=" * 100)
    print("S1  governors x archetypes — total cost, mean [95% CI], 90 d, 0.5 incidents/h, 50 seeds")
    print("=" * 100)
    specs = {}
    for a, op_kw in ARCHETYPES.items():
        for g, (regime, run_kw, param_kw) in GOVERNORS.items():
            specs[(a, g)] = (op_kw, regime, run_kw, param_kw)
    cells = run_cells(pool, specs)
    table = {}
    for a in ARCHETYPES:
        print(f"\n{a}")
        base = [c["cost"] for c in cells[(a, 'AEB + ladder')]]
        table[a] = {}
        for g in GOVERNORS:
            c = cells[(a, g)]
            row = {m: summary([x[m] for x in c]) for m in ("cost", "harm", "toil", "transitions", "demotions", "taa")}
            if g != "AEB + ladder":
                row["vs_aeb_cost"] = compare(base, [x["cost"] for x in c])
            table[a][g] = row
            cmp = row.get("vs_aeb_cost")
            cmps = f"  p={cmp['p']:.1e} A12={cmp['a12']:.2f}" if cmp else ""
            print(f"  {g:<18} cost {fmt(row['cost'])}  harm {row['harm']['mean']:6.1f}"
                  f"  trans {row['transitions']['mean']:5.1f}  TAA {row['taa']['mean']:.2f}{cmps}")
    results["S1"] = table


def s1_oscillation(pool, results):
    print("\n" + "=" * 100)
    print("S1b  oscillation under 2% adjudication noise, 180 d: borderline p=0.045 and step at t=1440")
    print("=" * 100)
    ops = {"borderline-0.045": dict(base_rate=0.045),
           "step-1440": dict(base_rate=0.01, step_at=1440, step_to=0.30)}
    govs = {
        "AEB + ladder": (REGIME_AEB, {}, {}),
        "symmetric ladder": (REGIME_AEB, {}, dict(promotion_window=72, require_evidence=False)),
        "memoryless g(B)": (REGIME_MEMORYLESS, {}, {}),
        "count budget": (REGIME_AEB, {}, dict(burn_weighting="count")),
        "CUSUM": (REGIME_CUSUM, {}, dict(cusum_h=1.0)),
        "oracle": (REGIME_ORACLE, {}, {}),
    }
    specs = {(o, g): (okw, r, rk, dict(pk, horizon=4320, adjudication_noise=0.02))
             for o, okw in ops.items() for g, (r, rk, pk) in govs.items()}
    cells = run_cells(pool, specs)
    table = {}
    for o in ops:
        print(f"\n{o}")
        base = cells[(o, "AEB + ladder")]
        table[o] = {}
        for g in govs:
            c = cells[(o, g)]
            row = {m: summary([x[m] for x in c]) for m in ("cost", "harm", "transitions")}
            if g != "AEB + ladder":
                row["vs_aeb_harm"] = compare([x["harm"] for x in base], [x["harm"] for x in c])
                row["vs_aeb_transitions"] = compare([x["transitions"] for x in base],
                                                    [x["transitions"] for x in c])
            table[o][g] = row
            print(f"  {g:<18} transitions {row['transitions']['mean']:5.1f}  harm {fmt(row['harm'])}"
                  f"  cost {fmt(row['cost'])}")
    results["S1b"] = table


def s2(pool, results):
    print("\n" + "=" * 100)
    print("S2  severity-skewed operators (no per-action gate on the major class), 90 d, 50 seeds")
    print("=" * 100)
    govs = {
        "AEB + ladder": (REGIME_AEB, {}, {}),
        "count budget": (REGIME_AEB, {}, dict(burn_weighting="count")),
        "static-autonomous": (REGIME_STATIC, dict(static_rung=AUTONOMOUS), {}),
        "oracle": (REGIME_ORACLE, {}, {}),
    }
    specs = {(o, g): (okw, r, rk, dict(pk, gate_major=False))
             for o, okw in SKEWED.items() for g, (r, rk, pk) in govs.items()}
    cells = run_cells(pool, specs)
    table = {}
    for o in SKEWED:
        print(f"\n{o}")
        base = cells[(o, "AEB + ladder")]
        table[o] = {}
        for g in govs:
            c = cells[(o, g)]
            row = {m: summary([x[m] for x in c]) for m in ("cost", "harm", "toil", "demotions", "latency", "taa")}
            row["detected"] = sum(1 for x in c if x["latency"] is not None)
            if g != "AEB + ladder":
                row["vs_aeb_cost"] = compare([x["cost"] for x in base], [x["cost"] for x in c])
            table[o][g] = row
            lat = f"  latency {row['latency']['mean']:6.0f} h ({row['detected']}/50)" if row["latency"].get("n") else ""
            print(f"  {g:<18} cost {fmt(row['cost'])}  harm {row['harm']['mean']:6.1f}  toil {row['toil']['mean']:5.1f}"
                  f"  demotions {row['demotions']['mean']:4.2f}  TAA {row['taa']['mean']:.2f}{lat}")
    results["S2"] = table


def s3(pool, results):
    print("\n" + "=" * 100)
    print("S3  detector trade-off: false demotions (in-SLO p=0.02, 180 d) vs detection latency")
    print("    (step 0.01 -> 0.30 and 0.01 -> 0.08 at t=720), sweeping each detector's threshold")
    print("=" * 100)
    detectors = []
    for m in (3, 5, 7, 10, 15, 20, 1e9):
        detectors.append((f"AEB fb={m:g}", REGIME_AEB, dict(fast_burn_multiplier=m)))
    for m in (3, 5, 10, 20, 1e9):
        detectors.append((f"count fb={m:g}", REGIME_AEB, dict(fast_burn_multiplier=m, burn_weighting="count")))
    for h in (0.5, 1, 2, 3, 5, 8):
        detectors.append((f"CUSUM h={h:g}", REGIME_CUSUM, dict(cusum_h=h)))
    ops = {
        "in-SLO": dict(base_rate=0.02),
        "step-0.30": dict(base_rate=0.01, step_at=720, step_to=0.30),
        "step-0.08": dict(base_rate=0.01, step_at=720, step_to=0.08),
    }
    specs = {(o, d): (okw, r, {}, dict(pk, horizon=4320))
             for o, okw in ops.items() for d, r, pk in detectors}
    cells = run_cells(pool, specs)
    table = {}
    print(f"{'detector':<16}{'false demotions/180d':>22}{'latency 0.30 (h)':>20}{'latency 0.08 (h)':>20}{'det 0.08':>10}")
    for d, _, _ in detectors:
        fd = summary([x["demotions"] for x in cells[("in-SLO", d)]])
        l30 = summary([x["latency"] for x in cells[("step-0.30", d)]])
        l08 = summary([x["latency"] for x in cells[("step-0.08", d)]])
        det08 = sum(1 for x in cells[("step-0.08", d)] if x["latency"] is not None)
        table[d] = dict(false_demotions=fd, latency_030=l30, latency_008=l08, detected_008=det08)
        l08s = f"{l08['mean']:>14.0f}" if l08.get("n") else f"{'n/a':>14}"
        print(f"{d:<16}{fd['mean']:>16.2f}      {l30.get('mean', float('nan')):>14.0f}      {l08s}      {det08:>4}/50")
    results["S3"] = table


def s4(pool, results):
    print("\n" + "=" * 100)
    print("S4  one-at-a-time sensitivity: AEB cost / oracle cost (90 d, 50 seeds)")
    print("=" * 100)
    sweeps = {
        "slo_miss": [0.01, 0.03, 0.05],
        "window": [168, 720, 2160],
        "fast_burn_multiplier": [5.0, 10.0, 20.0],
        "catch_prob": [0.6, 0.9, 0.99],
        "review_toil": [0.01, 0.02, 0.05],
        "incident_rate": [0.1, 0.5, 2.0],
        "adjudication_noise": [0.0, 0.02, 0.05],
    }
    ops = {k: ARCHETYPES[k] for k in ("reliable", "step", "unreliable")}
    specs = {}
    for param, values in sweeps.items():
        for v in values:
            pk = {param: v}
            if param == "window":
                pk["promotion_window"] = v
                pk["evidence_window"] = v
            for o, okw in ops.items():
                specs[(param, v, o, "aeb")] = (okw, REGIME_AEB, {}, pk)
                specs[(param, v, o, "oracle")] = (okw, REGIME_ORACLE, {}, pk)
    cells = run_cells(pool, specs)
    table = {}
    print(f"{'parameter':<22}{'value':>8}" + "".join(f"{o:>14}" for o in ops) + f"{'false dem. (rel)':>18}")
    for param, values in sweeps.items():
        for v in values:
            ratios, row = [], {}
            for o in ops:
                a = statistics.mean(x["cost"] for x in cells[(param, v, o, "aeb")])
                b = statistics.mean(x["cost"] for x in cells[(param, v, o, "oracle")])
                row[o] = a / b
            fdem = statistics.mean(x["demotions"] for x in cells[(param, v, "reliable", "aeb")])
            row["reliable_demotions"] = fdem
            table[f"{param}={v:g}"] = row
            print(f"{param:<22}{v:>8g}" + "".join(f"{row[o]:>14.2f}" for o in ops) + f"{fdem:>18.2f}")
    results["S4"] = table


def s5(pool, results):
    print("\n" + "=" * 100)
    print("S5  detection latency: AEB vs monthly review across volume; adjudication lag (50 seeds,")
    print("    step 0.01 -> 0.30 at a phase spread uniformly over one 720 h review period)")
    print("=" * 100)
    def step_op(s):
        return dict(base_rate=0.01, step_at=720 + (s * 720) // len(SEEDS), step_to=0.30)
    jobs, keys = [], []
    for rate in (0.1, 0.5, 2.0):
        for s in SEEDS:
            jobs.append((step_op(s), REGIME_AEB, {}, dict(horizon=4400, incident_rate=rate), s))
            keys.append(("volume", rate))
    lag_rows = [(0, 0), (24, 0), (72, 0), (168, 0), (72, 0.35), (72, 0.8)]
    for lag, jit in lag_rows:
        for fb in (10.0, 1e9):
            for s in SEEDS:
                jobs.append((step_op(s), REGIME_AEB, {},
                             dict(horizon=4400, adjudication_lag=lag, adjudication_lag_jitter=jit,
                                  fast_burn_multiplier=fb), s))
                keys.append(("lag", lag, jit, fb))
    out = {}
    for k, r in zip(keys, pool.map(_run, jobs, chunksize=8)):
        out.setdefault(k, []).append(r["latency"])
    review = [720 - ((s * 720) // len(SEEDS)) for s in SEEDS]  # first review after the step
    rv = summary(review)
    table = {"review": rv, "volume": {}, "lag": {}}
    print(f"monthly review latency: mean {rv['mean']:.0f} h")
    for rate in (0.1, 0.5, 2.0):
        v = out[("volume", rate)]
        sm = summary(v)
        det = sum(1 for x in v if x is not None)
        table["volume"][str(rate)] = dict(sm, detected=det, speedup=rv["mean"] / sm["mean"])
        print(f"  {rate:>4}/h  AEB {fmt(sm)}  detected {det}/50  speedup {rv['mean']/sm['mean']:.1f}x")
    base = out[("lag", 0, 0, 10.0)]
    for lag, jit in lag_rows:
        full, exh = out[("lag", lag, jit, 10.0)], out[("lag", lag, jit, 1e9)]
        shifts = [f - b for f, b in zip(full, base) if f is not None and b is not None]
        exact = sum(1 for d in shifts if d == max(lag - 1, 0)) if jit == 0 else None
        row = dict(full=summary(full), exhaustion_only=summary(exh), exact_shift=exact,
                   fast_path_advantage=summary([e - f for e, f in zip(exh, full)
                                                if e is not None and f is not None]))
        if (lag, jit) != (0, 0):
            row["vs_zero_lag"] = compare(base, full)
        if jit:
            row["vs_constant_same_mean"] = compare(out[("lag", lag, 0, 10.0)], full)
        table["lag"][f"{lag}/{jit}"] = row
        ex = f"  exact shift {exact}/50" if exact is not None else ""
        print(f"  lag {lag:>3} jit {jit:<4}  full {fmt(row['full'])}  p50 {row['full']['median']:.0f}"
              f"  p90 {row['full']['p90']:.0f}  exhaustion-only {row['exhaustion_only']['mean']:.0f}"
              f"  fast-path adv {row['fast_path_advantage']['mean']:.0f} h{ex}")
    results["S5"] = table


def s6(pool, results):
    print("\n" + "=" * 100)
    print("S6  ablations: switch off one design rule, measure the failure it prevents (50 seeds)")
    print("=" * 100)
    step = ARCHETYPES["step"]
    rel = ARCHETYPES["reliable"]
    unrel = ARCHETYPES["unreliable"]
    fixed_allowance = SimParams().slo_miss * 0.5 * 720 * 0.39  # calibrated at 0.5 incidents/h
    ablations = {
        # rule: (operator, rule-on params, rule-off params)
        "R1 volume denomination (reliable @2/h)":
            (rel, dict(incident_rate=2.0), dict(incident_rate=2.0, allowance=fixed_allowance)),
        "R2 governed denomination (step)":
            (step, {}, dict(denominate_governed=False)),
        "R3 attribution (unreliable p=0.20)":
            (unrel, {}, dict(burn_supervised=True)),
        "R3 attribution (borderline p=0.05)":
            (ARCHETYPES["borderline"], {}, dict(burn_supervised=True)),
        "R5 asymmetry (step@1440, 2% noise, 180 d)":
            (dict(base_rate=0.01, step_at=1440, step_to=0.30),
             dict(horizon=4320, adjudication_noise=0.02),
             dict(horizon=4320, adjudication_noise=0.02, promotion_window=72, require_evidence=False)),
        "R6 granularity: fast-burn (reliable)":
            (rel, dict(fast_burn_multiplier=10.0), dict(fast_burn_multiplier=7.0)),
        "R6 granularity: window (reliable)":
            (rel, dict(window=720, promotion_window=720, evidence_window=720),
             dict(window=168, promotion_window=168, evidence_window=168)),
        "R7 noise floor (reliable, 2% noise)":
            (rel, dict(adjudication_noise=0.02, slo_miss=0.06), dict(adjudication_noise=0.02, slo_miss=0.03)),
    }
    specs = {}
    for name, (okw, on, off) in ablations.items():
        specs[(name, "on")] = (okw, REGIME_AEB, {}, on)
        specs[(name, "off")] = (okw, REGIME_AEB, {}, off)
        specs[(name, "oracle")] = (okw, REGIME_ORACLE, {}, on)
    cells = run_cells(pool, specs)
    table = {}
    for name in ablations:
        on, off, orc = cells[(name, "on")], cells[(name, "off")], cells[(name, "oracle")]
        row = {}
        for label, c in (("on", on), ("off", off), ("oracle", orc)):
            row[label] = {m: summary([x[m] for x in c]) for m in ("cost", "harm", "demotions", "transitions", "latency")}
            row[label]["detected"] = sum(1 for x in c if x["latency"] is not None)
        row["off_vs_on_cost"] = compare([x["cost"] for x in on], [x["cost"] for x in off])
        table[name] = row
        o = row["oracle"]["cost"]["mean"]
        def lat(r):
            return f"{r['latency']['mean']:5.0f}h" if r["latency"].get("n") else "    -"
        print(f"{name:<44} on: cost/oracle {row['on']['cost']['mean']/o:4.2f} dem {row['on']['demotions']['mean']:4.2f} "
              f"trans {row['on']['transitions']['mean']:5.1f} lat {lat(row['on'])} | "
              f"off: cost/oracle {row['off']['cost']['mean']/o:4.2f} dem {row['off']['demotions']['mean']:4.2f} "
              f"trans {row['off']['transitions']['mean']:5.1f} lat {lat(row['off'])} "
              f"harm {row['on']['harm']['mean']:.1f}->{row['off']['harm']['mean']:.1f}  "
              f"p={row['off_vs_on_cost']['p']:.1e} A12={row['off_vs_on_cost']['a12']:.2f}")
    results["S6"] = table


def s5b(pool, results):
    print("\n" + "=" * 100)
    print("S5b lag variance at a fixed 72 h mean, 400 paired seeds (step 0.01 -> 0.30, uniform phase)")
    print("=" * 100)
    n = 400
    rows = [(72, 0.0), (72, 0.35), (72, 0.8)]
    jobs, keys = [], []
    for lag, jit in rows:
        for s_ in range(n):
            op = dict(base_rate=0.01, step_at=720 + (s_ * 720) // n, step_to=0.30)
            jobs.append((op, REGIME_AEB, {}, dict(horizon=4400, adjudication_lag=lag,
                                                  adjudication_lag_jitter=jit), s_))
            keys.append((lag, jit))
    out = {}
    for k, r in zip(keys, pool.map(_run, jobs, chunksize=16)):
        out.setdefault(k, []).append(r["latency"])
    ok = [i for i in range(n) if all(out[k][i] is not None for k in rows)]
    base = [out[(72, 0.0)][i] for i in ok]
    table = {"n_paired": len(ok), "n": n}
    for lag, jit in rows:
        v = [out[(lag, jit)][i] for i in ok]
        row = dict(summary(v))
        if jit:
            row["vs_constant"] = compare(base, v)
            row["levene_p"] = float(levene(v, base).pvalue)
        table[f"{lag}/{jit}"] = row
        extra = (f"  Wilcoxon p={row['vs_constant']['p']:.2g}  Levene p={row['levene_p']:.2g}" if jit else "")
        print(f"  jitter {jit:<4} mean {row['mean']:6.1f}  sd {row['sd']:5.1f}  p50 {row['median']:5.0f}"
              f"  p90 {row['p90']:5.0f}{extra}")
    print(f"  ({len(ok)}/{n} seeds detected under all three rows; the rest had a pre-step demotion)")
    results["S5b"] = table


def s7(pool, results):
    print("\n" + "=" * 100)
    print("S7  dead-time overshoot: in-flight verdicts after a lagged demotion (50 seeds, 180 d)")
    print("=" * 100)
    def op(s_):
        return dict(base_rate=0.01, step_at=720 + (s_ * 720) // len(SEEDS), step_to=0.30)
    jobs, keys = [], []
    for lag in (0, 24, 72, 168):
        for hold in ("none", "lag"):
            if lag == 0 and hold == "lag":
                continue
            for s_ in SEEDS:
                pk = dict(horizon=4320, adjudication_lag=lag,
                          demotion_holdoff=(lag if hold == "lag" else 0))
                jobs.append((op(s_), REGIME_AEB, {}, pk, s_))
                keys.append((lag, hold))
    raw = {}

    for k, r in zip(keys, pool.map(_depth_job, jobs, chunksize=8)):
        raw.setdefault(k, []).append(r)
    table = {}
    for (lag, hold), rs in raw.items():
        over = sum(1 for r in rs if r["deep"] < 2)
        row = dict(overshoot=over, cost=summary([r["cost"] for r in rs]),
                   toil=summary([r["toil"] for r in rs]), harm=summary([r["harm"] for r in rs]),
                   latency=summary([r["latency"] for r in rs]))
        if hold == "lag":
            row["vs_no_holdoff_cost"] = compare([r["cost"] for r in raw[(lag, "none")]],
                                                [r["cost"] for r in rs])
        table[f"{lag}/{hold}"] = row
        cmp = row.get("vs_no_holdoff_cost")
        cmps = f"  vs none: p={cmp['p']:.1e} A12={cmp['a12']:.2f}" if cmp else ""
        print(f"  lag {lag:>3} holdoff {hold:<4}  overshoot below supervised {over:>2}/50"
              f"  cost {fmt(row['cost'])}  toil {row['toil']['mean']:5.1f}  harm {row['harm']['mean']:5.1f}"
              f"  latency {row['latency']['mean']:5.0f}{cmps}")
    results["S7"] = table


def s7b(pool, results):
    print("\n" + "=" * 100)
    print("S7b hold-off sizing under a jittered pipeline (72 h mean): none vs mean vs p95 of the lag")
    print("=" * 100)
    table = {}
    for jit in (0.35, 0.8):
        # quantiles of the mean-preserving lognormal lag 72 * exp(N(-s^2/2, s))
        sizes = {"none": 0, "mean": 72,
                 "p95": round(72 * math.exp(-jit * jit / 2 + 1.645 * jit))}
        for label, hold in sizes.items():
            jobs = [(dict(base_rate=0.01, step_at=720 + (s_ * 720) // len(SEEDS), step_to=0.30),
                     REGIME_AEB, {}, dict(horizon=4320, adjudication_lag=72,
                                          adjudication_lag_jitter=jit, demotion_holdoff=hold), s_)
                    for s_ in SEEDS]
            rs = list(pool.map(_depth_job, jobs, chunksize=8))
            over = sum(1 for r in rs if r["deep"] < 2)
            row = dict(holdoff=hold, overshoot=over, cost=summary([r["cost"] for r in rs]),
                       latency=summary([r["latency"] for r in rs]))
            table[f"{jit}/{label}"] = row
            print(f"  jitter {jit:<4} holdoff {label:<4} ({hold:>3} h)  overshoot {over:>2}/50"
                  f"  cost {fmt(row['cost'])}")
    results["S7b"] = table


def s8(pool, results):
    print("\n" + "=" * 100)
    print("S8  admissibility (C1-C3, p_ok=0.01, z_min=2) vs measured false demotions (from S4)")
    print("=" * 100)
    s4 = results["S4"]
    cfgs = [("default", {}, "slo_miss=0.03"),
            ("slo_miss=0.01", dict(slo_miss=0.01), None), ("slo_miss=0.05", dict(slo_miss=0.05), None),
            ("window=168", dict(window=168), None), ("window=2160", dict(window=2160), None),
            ("fast_burn_multiplier=5", dict(fast_burn_multiplier=5.0), None),
            ("fast_burn_multiplier=20", dict(fast_burn_multiplier=20.0), None),
            ("catch_prob=0.6", dict(catch_prob=0.6), None), ("catch_prob=0.99", dict(catch_prob=0.99), None),
            ("review_toil=0.01", dict(review_toil=0.01), None), ("review_toil=0.05", dict(review_toil=0.05), None),
            ("incident_rate=0.1", dict(incident_rate=0.1), None), ("incident_rate=2", dict(incident_rate=2.0), None),
            ("adjudication_noise=0.02", dict(adjudication_noise=0.02), None),
            ("adjudication_noise=0.05", dict(adjudication_noise=0.05), None)]
    table, correct = {}, 0
    for name, kw, key in cfgs:
        a = admissibility(SimParams(**kw), p_ok=0.01)
        row = s4[key or name]
        fd = row["reliable_demotions"]
        predicted_ok = a["admissible"]
        observed_ok = fd <= 0.1
        correct += predicted_ok == observed_ok
        table[name] = dict(a, false_demotions=fd, cost_ratio=row["reliable"])
        print(f"  {name:<26} A={a['allowance']:6.2f} F={a['fast_threshold']:5.2f} z={a['z']:6.2f}"
              f"  C1={a['C1']!s:<5} C2={a['C2']!s:<5} C3={a['C3']!s:<5}  false dem/90d={fd:.2f}")
    print(f"  classified correctly: {correct}/{len(cfgs)}  (observed ok := <= 0.1 false demotions / 90 d)")
    table["classified_correctly"] = correct
    results["S8"] = table


def _depth_job(job):
    op_kw, regime, run_kw, param_kw, seed = job
    r = run_sim(Operator(**op_kw), regime, SimParams(seed=seed, **param_kw), **run_kw)
    st = op_kw["step_at"]
    post = [(t, n) for (t, o, n) in r.transitions if t >= st and n < o]
    first = post[0][0] if post else None
    deep = min([n for (t, n) in post if first is not None and t <= first + 168], default=3)
    return dict(cost=r.total_cost, toil=r.toil, harm=r.harm, deep=deep, latency=r.detection_latency)


if __name__ == "__main__":
    only = set(sys.argv[1:])
    results = {}
    if os.path.exists(OUT):
        with open(OUT) as f:
            results = json.load(f)
    with ProcessPoolExecutor() as pool:
        for name, fn in (("S1", s1), ("S1b", s1_oscillation), ("S2", s2), ("S3", s3), ("S4", s4), ("S5", s5), ("S5b", s5b), ("S6", s6), ("S7", s7), ("S7b", s7b), ("S8", s8)):
            if not only or name in only:
                fn(pool, results)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"\nwrote {os.path.relpath(OUT)}")
