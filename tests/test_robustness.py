import math

import numpy as np
import pytest

from jamsim import robustness as rb
from jamsim import params as pm
from jamsim.benchmark import first_fire, observer_params
from jamsim.params import Setup, param_vector
from jamsim.sim import OBS_EMF, OBS_IDEAL, OBS_MRAS, NO_DETECT, _dead_time_error, simulate


def changed(**hw):
    """Names of the simulator parameters that differ from nominal."""
    names = {getattr(pm, n): n for n in dir(pm) if n.startswith("P_")}
    a, b = param_vector(Setup()), param_vector(Setup(**hw))
    return {names[i] for i in np.flatnonzero(a != b)}


def run(kind, seconds=0.3, load=1.0, **hw):
    s = Setup(**hw)
    n = int(seconds * s.fs) + 1
    return simulate(param_vector(s), kind, observer_params(kind, 400.0, s), np.full(n, load), np.zeros(n),
                    5, 1, NO_DETECT, 0.0, False)


def test_new_conditions_are_off_by_default():
    s = Setup()
    P = param_vector(s)
    assert P[pm.P_RPLANT] == P[pm.P_R] and P[pm.P_PSIPLANT] == P[pm.P_PSI]
    assert P[pm.P_VDEAD] == 0.0
    assert s.J_gains == s.J == s.motor.J_rotor


def test_conditions_change_the_hardware_only():
    # controller gains, decoupling and dead time knowledge stay as they were
    assert changed(R_factor=1.5) == {"P_RPLANT"}
    assert changed(psi_factor=0.9) == {"P_PSIPLANT"}
    assert changed(inertia_factor=4.0, gain_inertia_factor=1.0) == {"P_J"}
    assert changed(dead_time_s=1e-6) == {"P_VDEAD"}
    # and so do the observers
    for c in rb.CONDITIONS:
        for kind in (OBS_MRAS, OBS_EMF):
            assert np.array_equal(observer_params(kind, 400.0, c.setup()), observer_params(kind, 400.0, Setup()))


def test_speed_gains_follow_the_inertia_only_when_told():
    assert changed(inertia_factor=2.0) == {"P_J", "P_KPW", "P_KIW"}


@pytest.mark.parametrize("kind", [OBS_IDEAL, OBS_MRAS, OBS_EMF])
def test_zero_dead_time_gives_the_same_run_bit_for_bit(kind):
    a = run(kind)
    b = run(kind, dead_time_s=0.0, dead_time_i0_A=7.0)
    c = run(kind, dead_time_s=1e-6)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    assert not np.array_equal(a[0], c[0])


def test_dead_time_opposes_the_current():
    # full positive current in a, half of it returning through b and c
    ea, eb = _dead_time_error(40.0, 0.0, 0.3, 1.0)
    assert ea == pytest.approx(4 / 3 * 0.3)
    assert eb == pytest.approx(0.0)
    for ang in np.linspace(0, 2 * math.pi, 50):
        ia, ib = 20 * math.cos(ang), 20 * math.sin(ang)
        ea, eb = _dead_time_error(ia, ib, 0.3, 1.0)
        assert ea * ia + eb * ib > 0


def test_controller_makes_up_for_dead_time_in_the_command_the_observer_sees():
    # The fundamental of a square wave of height V is 4/pi V. The current lies
    # on the q axis, so the commanded q voltage has to rise by that much.
    s = Setup(dead_time_s=1e-6)
    vq = []
    for dt in (0.0, 1e-6):
        out = run(OBS_IDEAL, seconds=0.5, dead_time_s=dt)
        w, u = out[0], out[6][:, 2:]
        th = np.cumsum(w) / s.fs * s.motor.p          # electrical angle, start at 0
        # ua, ub of row k was applied over the period before sample k
        mid = np.concatenate([[0.0], th[:-1]]) - 0.5 * w * s.motor.p / s.fs
        q = -u[:, 0] * np.sin(mid) + u[:, 1] * np.cos(mid)
        vq.append(q[3000:].mean())
    assert vq[1] - vq[0] == pytest.approx(4 / math.pi * s.dead_time_V, rel=0.1)


def test_hot_motor_can_hold_less_torque():
    cold, hot = (rb.available_torque(rb.BY_KEY[k]) for k in ("nominal", "hot"))
    assert cold > 1.43 > hot > 1.2         # 1.43 Nm: about the largest load in normal cutting
    w = run(OBS_IDEAL, seconds=0.5, load=1.4)[0]
    w_hot = run(OBS_IDEAL, seconds=0.5, load=1.4, psi_factor=0.9)[0]
    assert w[-1] > 0.95 * Setup().w_ref > 0.8 * Setup().w_ref > w_hot[-1]


def test_heavy_rotor_slows_down_in_proportion():
    decel = {}
    for key in ("nominal", "j2", "j4"):
        ev, w, _, _ = next(rb.event_runs(rb.BY_KEY[key], OBS_IDEAL, None, rb.SEED_E, 1))
        assert ev.kind == "jam" and ev.severity == 2.0
        k = ev.k_on + int(0.02 * rb.FS)          # current has reached its limit
        decel[key] = (w[k] - w[k + 150]) * rb.FS / 150
    assert decel["nominal"] / decel["j2"] == pytest.approx(2.0, rel=0.05)
    assert decel["nominal"] / decel["j4"] == pytest.approx(4.0, rel=0.05)


def test_every_jam_reaches_the_floor_before_the_run_ends():
    ev, w, _, _ = next(rb.event_runs(rb.BY_KEY["j4"], OBS_IDEAL, None, rb.SEED_E, 1))
    assert w.min() < rb.enable_speed()


def test_rule_matches_the_benchmark_detector():
    rule = rb.make_rule(400.0, 4.0, 15000.0)
    for _, _, wh, iq_ref in rb.event_runs(rb.BY_KEY["nominal"], OBS_MRAS, 400.0, rb.SEED_T, 1):
        assert rule.first_fire(wh, iq_ref) == first_fire(wh, rule.n, 1 / rb.FS, rule.a_th, rb.enable_speed(), rb.SKIP)


def test_limit_rule_waits_for_the_current_limit():
    n = 3000
    wh = np.full(n, 800.0)
    wh[1500:] -= np.arange(n - 1500) * 0.3        # 4.5 krad/s^2
    iq = np.full(n, 30.0)
    rule = rb.make_rule(None, 2.0, 3000.0, at_limit=True)
    assert rule.first_fire(wh, iq) == -1
    iq[1600:] = 60.0
    assert rule.first_fire(wh, iq) == 1600 + rule.n - 1
