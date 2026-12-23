"""Robustness runs: the same detector under conditions it was not tuned for.

The software (observer parameters, controller gains) always believes it drives
the cold motor with the bare rotor and an ideal inverter. Each condition only
changes the simulated hardware. Loads, seeds, scoring and the tuning method
are the ones of benchmark.py, at 15 kHz.

Every condition is scored with
  frozen   the setting chosen in the nominal benchmark (results/benchmark.json)
  retuned  the tuning method of benchmark.py applied again in that condition
and with two attempts at one setting for all conditions
  pooled   same rule, threshold from the largest deceleration on set A over all
           conditions, longer windows allowed
  limit    the deceleration only counts while the speed controller has asked
           for the maximum current during the whole window; tuned the same way

Tuning only sees sets A (normal cutting) and T (events). Sets B and E are
scored once, at the end. The conditions and both fixes were fixed before any
of them was scored on B or E.
"""

from dataclasses import dataclass
import math

import numpy as np

from .benchmark import (FLOOR, JAM_LEVELS, MARGIN, SNAG_LEVELS, WINDOWS_MS,
                        judge, observer_params, window_n)
from .detector import window_decel
from .loads import event_run, normal_cutting
from .params import Setup, param_vector
from .sim import NO_DETECT, simulate

FS = 15e3
SKIP = int(0.05 * FS)
SEED_A, SEED_B, SEED_T, SEED_E = 10000, 20000, 300000, 500000   # as in benchmark.py
# Heavy chains stall slowly. A jam keeps its final torque for this much longer
# than in the nominal benchmark, so that every rotor reaches the validity
# floor before the run ends. The first part of a run does not change.
JAM_TAIL_S = 0.15
# A detection counts by the same rule as in benchmark.py. Those that come later
# than this are also counted separately, since a heavy rotor can take more than
# 100 ms to reach the floor and a detection just before that is of little use.
LATE_MS = 20.0

# The pooled fix may use longer windows than the benchmark. 16 ms is the longest
# that fits the 256 sample ring buffer of the C detector at 15 kHz.
POOLED_WINDOWS_MS = WINDOWS_MS + (12.0, 16.0)
LIMIT_WINDOWS_MS = (1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0)

# Hot motor. Copper gains 0.39 %/K, so +50 % resistance is a winding about
# 127 K above the temperature of the known value. Sintered NdFeB loses about
# 0.12 % of its remanence per K (Arnold Magnetic Technologies catalogue,
# N42SH). I assume the magnets warm up less than the winding, by about 80 K.
R_HOT = 1.5
PSI_HOT = 0.9

# Dead time [s]. 0.1 us is what a TI 36 V, 1 kW power tool reference design
# uses (TIDUDE5), 0.4 us is the longest setting of its gate driver (DRV8323),
# 1 us is my own upper bound for a slower discrete gate drive.
DEAD_TIMES = (0.1e-6, 0.4e-6, 1.0e-6)


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    hw: dict                 # Setup fields that differ from nominal
    blind: bool = True       # False: the software was told about the change

    def setup(self):
        return Setup(fs=FS, **self.hw)


def _heavy(factor):
    return dict(inertia_factor=factor, gain_inertia_factor=1.0)


_HOT = dict(R_factor=R_HOT, psi_factor=PSI_HOT)

CONDITIONS = (
    Condition("nominal", "nominal", {}),
    Condition("hot_r", "stator resistance +50 %", dict(R_factor=R_HOT)),
    Condition("hot_psi", "magnet flux -10 %", dict(psi_factor=PSI_HOT)),
    Condition("hot", "hot motor (both)", _HOT),
    Condition("j2", "2x inertia", _heavy(2.0)),
    Condition("j4", "4x inertia", _heavy(4.0)),
    Condition("j2_known", "2x inertia, speed gains adapted", dict(inertia_factor=2.0), blind=False),
    Condition("j4_known", "4x inertia, speed gains adapted", dict(inertia_factor=4.0), blind=False),
    Condition("dt100", "dead time 0.1 us", dict(dead_time_s=DEAD_TIMES[0])),
    Condition("dt400", "dead time 0.4 us", dict(dead_time_s=DEAD_TIMES[1])),
    Condition("dt1000", "dead time 1 us", dict(dead_time_s=DEAD_TIMES[2])),
    Condition("all_j2", "hot, 2x inertia, 1 us", dict(_HOT, **_heavy(2.0), dead_time_s=DEAD_TIMES[2])),
    Condition("all_j4", "hot, 4x inertia, 1 us", dict(_HOT, **_heavy(4.0), dead_time_s=DEAD_TIMES[2])),
)
BY_KEY = {c.key: c for c in CONDITIONS}


@dataclass(frozen=True)
class Rule:
    """One detector setting: fire when the mean deceleration over n samples is
    above a_th. With at_limit, only while the current reference has been at
    its maximum for all n samples."""
    bw: float | None         # observer bandwidth [Hz]
    window_ms: float
    n: int
    a_th: float
    at_limit: bool = False

    def first_fire(self, wh, iq_ref):
        idx = np.flatnonzero(deceleration(wh, iq_ref, self.n, self.at_limit) > self.a_th)
        return int(idx[0]) if idx.size else -1


def enable_speed():
    return FLOOR * Setup(fs=FS).w_ref


def deceleration(wh, iq_ref, n, at_limit=False):
    """Windowed deceleration, -inf wherever the detector is not allowed to fire."""
    ok = wh > enable_speed()
    ok[:max(SKIP, n)] = False
    if at_limit:
        full = np.concatenate([[0], np.cumsum(iq_ref >= Setup().motor.Imax)])
        ok[n - 1:] &= (full[n:] - full[:-n]) == n
    return np.where(ok, window_decel(wh, n, 1 / FS), -math.inf)


def make_rule(bw, ms, peak, at_limit=False):
    return Rule(bw=bw, window_ms=ms, n=window_n(ms, FS), a_th=MARGIN * peak, at_limit=at_limit)


# Runs. Loads depend on the seed only, so every condition sees the same ones.
def normal_runs(cond, kind, bw, seed0, proto):
    """Yields (tb, w, w_hat, iq_ref)."""
    s = cond.setup()
    P, op = param_vector(s), observer_params(kind, bw, s)
    for seed in range(seed0, seed0 + proto.n_normal):
        tb, tr = normal_cutting(np.random.default_rng(seed), FS, proto.normal_s)
        w, wh, _, _, iq_ref = simulate(P, kind, op, tb, tr, seed, 1, NO_DETECT, 0.0, False)[:5]
        yield tb, w, wh, iq_ref


def event_runs(cond, kind, bw, seed0, n_per_level):
    """Yields (event, w, w_hat, iq_ref), same seeds as benchmark.run_events."""
    s = cond.setup()
    P, op = param_vector(s), observer_params(kind, bw, s)
    tail = int(JAM_TAIL_S * FS)
    for k_ind, (name, levels) in enumerate((("jam", JAM_LEVELS), ("snag", SNAG_LEVELS))):
        for lev in levels:
            for j in range(n_per_level):
                seed = seed0 + 100000 * k_ind + 1000 * int(lev * 10) + j
                tb, tr, ev = event_run(np.random.default_rng(seed), FS, name, lev)
                if name == "jam":
                    tb = np.concatenate([tb, np.full(tail, tb[-1])])
                    tr = np.concatenate([tr, np.full(tail, tr[-1])])
                w, wh, _, _, iq_ref = simulate(P, kind, op, tb, tr, seed, 1, NO_DETECT, 0.0, False)[:5]
                yield ev, w, wh, iq_ref


# Set A: what a threshold has to clear
def peaks_on_a(cond, kind, bw, proto):
    """Largest windowed deceleration on set A: {(at_limit, window_ms): peak}."""
    keys = [(False, ms) for ms in POOLED_WINDOWS_MS] + [(True, ms) for ms in LIMIT_WINDOWS_MS]
    pk = dict.fromkeys(keys, -math.inf)
    for _, _, wh, iq_ref in normal_runs(cond, kind, bw, SEED_A, proto):
        for at_limit, ms in keys:
            a = deceleration(wh, iq_ref, window_n(ms, FS), at_limit)
            pk[at_limit, ms] = max(pk[at_limit, ms], float(a.max()))
    return pk


# Sets T and E: events
def score_rules(cond, kind, bw, rules, seed0, n_per_level):
    """judge() rows for every rule."""
    rows = [[] for _ in rules]
    for ev, w, wh, iq_ref in event_runs(cond, kind, bw, seed0, n_per_level):
        for r, out in zip(rules, rows):
            out.append(judge(ev, w, r.first_fire(wh, iq_ref), FS, enable_speed()))
    return rows


def rate_and_median(rows):
    lat = [r[3] for r in rows if r[2]]
    return float(np.mean([r[2] for r in rows])), float(np.median(lat)) if lat else math.inf


# Set B: false alarms
def available_torque(cond):
    """Load the real motor can hold at rated speed and maximum current [Nm]."""
    s = cond.setup()
    return s.motor.Kt * s.psi_factor * s.motor.Imax - s.motor.B * s.w_ref


def false_alarms(cond, kind, bw, rules, proto):
    """Per rule: (runs with an alarm, those where the load at the first alarm
    was more than the motor can hold)."""
    count = [[0, 0] for _ in rules]
    limit = available_torque(cond)
    for tb, _, wh, iq_ref in normal_runs(cond, kind, bw, SEED_B, proto):
        for r, c in zip(rules, count):
            k = r.first_fire(wh, iq_ref)
            if k >= 0:
                c[0] += 1
                c[1] += bool(tb[k] > limit)
    return count


def summarise_events(rows):
    """Counts and latencies of jams per severity, and snags."""
    def stats(sel):
        lat = [r[3] for r in sel if r[2]]
        return dict(n=len(sel), detected=len(lat), late=sum(x > LATE_MS for x in lat),
                    fired_early=sum(bool(r[4]) for r in sel),
                    median_ms=float(np.median(lat)) if lat else None,
                    p95_ms=float(np.percentile(lat, 95)) if lat else None)
    jams = [r for r in rows if r[0] == "jam"]
    snags = [r for r in rows if r[0] == "snag"]
    return dict(jams=stats(jams),
                jams_by_level={f"{lv:g}": stats([r for r in jams if r[1] == lv]) for lv in JAM_LEVELS},
                snags_by_level={f"{lv:g}": stats([r for r in snags if r[1] == lv]) for lv in SNAG_LEVELS})
