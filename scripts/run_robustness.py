"""Run the detector on a hot motor, a heavier chain and an inverter with dead
time, and write results/robustness.json and results/robustness.md.

    python scripts/run_robustness.py            # full protocol, a few minutes
    python scripts/run_robustness.py --quick    # small sets, for CI

The frozen settings come from results/benchmark.json, so run_benchmark.py has
to be run first if anything in the nominal benchmark changes.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jamsim import robustness as rb                                  # noqa: E402
from jamsim.benchmark import BANDWIDTHS, WINDOWS_MS, Protocol        # noqa: E402
from jamsim.sim import OBS_EMF, OBS_IDEAL, OBS_MRAS, OBS_NAMES       # noqa: E402

KINDS = (OBS_IDEAL, OBS_MRAS, OBS_EMF)
BLIND = [c.key for c in rb.CONDITIONS if c.blind]
SETTINGS = ("frozen", "retuned", "pooled", "limit")
FAMILY = {"pooled": (False, rb.POOLED_WINDOWS_MS), "limit": (True, rb.LIMIT_WINDOWS_MS)}


def bandwidths(kind):
    return (None,) if kind == OBS_IDEAL else BANDWIDTHS


def frozen_rules():
    d = json.loads((ROOT / "results" / "benchmark.json").read_text())
    return {r["observer"]: rb.Rule(*(r["chosen"][k] for k in ("bw", "window_ms", "n", "a_th")))
            for r in d["results"] if r["fs"] == rb.FS}


def job_a(args):
    (key, kind, bw), proto = args
    return rb.peaks_on_a(rb.BY_KEY[key], kind, bw, proto)


def job_t(args):
    (key, kind, bw), rules, proto = args
    return rb.score_rules(rb.BY_KEY[key], kind, bw, rules, rb.SEED_T, proto.n_tune)


def job_be(args):
    (key, kind, bw), rules, proto = args
    c = rb.BY_KEY[key]
    return (rb.false_alarms(c, kind, bw, rules, proto),
            rb.score_rules(c, kind, bw, rules, rb.SEED_E, proto.n_eval))


def tune(ex, proto):
    """{(setting, condition, observer): Rule}, from sets A and T only."""
    combos = [(c.key, k, bw) for c in rb.CONDITIONS for k in KINDS for bw in bandwidths(k)]
    peaks = dict(zip(combos, ex.map(job_a, [(x, proto) for x in combos])))

    def pooled_peak(kind, bw, at_limit, ms):
        return max(peaks[key, kind, bw][at_limit, ms] for key in BLIND)

    tried = {}
    for key, kind, bw in combos:
        rules = [("retuned", rb.make_rule(bw, ms, peaks[key, kind, bw][False, ms])) for ms in WINDOWS_MS]
        if key in BLIND:
            for name, (at_limit, windows) in FAMILY.items():
                rules += [(name, rb.make_rule(bw, ms, pooled_peak(kind, bw, at_limit, ms), at_limit))
                          for ms in windows]
        tried[key, kind, bw] = rules
    rows = ex.map(job_t, [(x, [r for _, r in tried[x]], proto) for x in combos])

    scored = defaultdict(list)       # rows on set T, pooled over conditions for the two fixes
    for (key, kind, _), rules, rule_rows in zip(combos, tried.values(), rows):
        for (name, rule), rr in zip(rules, rule_rows):
            scored[name, key if name == "retuned" else None, kind, rule] += rr
    best = {}
    for (name, key, kind, rule), rr in scored.items():
        rate, median = rb.rate_and_median(rr)
        # highest detection rate on set T, then lowest median latency
        rank = (-rate, median)
        if (name, key, kind) not in best or rank < best[name, key, kind][0]:
            best[name, key, kind] = (rank, rule)

    chosen = {}
    for kind, rule in frozen_rules().items():
        for c in rb.CONDITIONS:
            chosen["frozen", c.key, kind] = rule
            chosen["retuned", c.key, kind] = best["retuned", c.key, kind][1]
            for name in FAMILY if c.blind else ():
                chosen[name, c.key, kind] = best[name, None, kind][1]
    return chosen


def evaluate(ex, chosen, proto):
    """Score the chosen settings once on sets B and E."""
    jobs = defaultdict(list)
    for (name, key, kind), rule in chosen.items():
        jobs[key, kind, rule.bw].append((name, rule))
    results = []
    out = ex.map(job_be, [(x, [r for _, r in named], proto) for x, named in jobs.items()])
    for ((key, kind, _), named), (alarms, rows) in zip(jobs.items(), out):
        for (name, rule), alarm_loads, rr in zip(named, alarms, rows):
            results.append(dict(condition=key, observer=OBS_NAMES[kind], setting=name, rule=asdict(rule),
                                false_alarm_runs=len(alarm_loads), false_alarm_loads_Nm=alarm_loads,
                                holds_Nm=rb.available_torque(rb.BY_KEY[key]),
                                normal_runs=proto.n_normal, normal_seconds=proto.n_normal * proto.normal_s,
                                **rb.summarise_events(rr)))
    order = {c.key: i for i, c in enumerate(rb.CONDITIONS)}
    names = list(OBS_NAMES.values())
    return sorted(results, key=lambda r: (SETTINGS.index(r["setting"]), order[r["condition"]],
                                          names.index(r["observer"])))


def check_nominal(results):
    """The nominal row has to repeat the benchmark exactly."""
    d = json.loads((ROOT / "results" / "benchmark.json").read_text())
    for b in d["results"]:
        if b["fs"] != rb.FS:
            continue
        r = next(r for r in results if (r["setting"], r["condition"], r["observer"])
                 == ("frozen", "nominal", OBS_NAMES[b["observer"]]))
        jams = [e for e in b["chosen"]["events"] if e["kind"] == "jam"]
        snags = [e for e in b["chosen"]["events"] if e["kind"] == "snag"]
        assert r["false_alarm_runs"] == b["chosen"]["false_alarm_runs"]
        assert r["jams"]["detected"] == sum(e["detected"] for e in jams)
        assert sum(s["detected"] for s in r["snags_by_level"].values()) == sum(e["detected"] for e in snags)
        lat = sorted(e["latency_ms"] for e in jams if e["detected"])
        assert abs(r["jams"]["median_ms"] - (lat[(len(lat) - 1) // 2] + lat[len(lat) // 2]) / 2) < 1e-9


def ms(x):
    return "none" if x is None else f"{x:.1f}"


def level_cell(s):
    """Jams caught within 20 ms, and the later ones apart."""
    return f"{s['detected'] - s['late']}" + (f" (+{s['late']} late)" if s["late"] else "")


def table(results, setting, conditions):
    lv = [f"{x:g}" for x in rb.JAM_LEVELS]
    lines = ["| condition | speed source | " + ("bandwidth, window, threshold | " if setting == "retuned" else "")
             + "runs with a false alarm | jams caught | " + " | ".join(f"{x} Nm" for x in lv)
             + " | median, p95 latency [ms] | snags of 2 Nm and above |",
             "|" + "---|" * (6 + len(lv) + (setting == "retuned"))]
    for r in results:
        if r["setting"] != setting or r["condition"] not in conditions:
            continue
        j = r["jams"]
        fa = f"{r['false_alarm_runs']}/{r['normal_runs']}"
        if r["false_alarm_runs"]:
            fa += " (" + ", ".join(f"{x:.2f}" for x in sorted(r["false_alarm_loads_Nm"])) + " Nm)"
        snag = [s for x, s in r["snags_by_level"].items() if float(x) >= 2]
        rule = f"{rule_text(r['rule'])} | " if setting == "retuned" else ""
        lines.append(f"| {rb.BY_KEY[r['condition']].label} | {r['observer']} | {rule}{fa} | {j['detected']}/{j['n']} | "
                     + " | ".join(level_cell(r["jams_by_level"][x]) for x in lv)
                     + f" | {ms(j['median_ms'])}, {ms(j['p95_ms'])} | "
                     f"{sum(s['detected'] for s in snag)}/{sum(s['n'] for s in snag)} |")
    return lines


def latency_table(results):
    """Median and p95 latency per severity, nominal setting against one setting for all."""
    lv = [f"{x:g}" for x in rb.JAM_LEVELS]
    lines = ["| condition | speed source | setting | " + " | ".join(f"{x} Nm" for x in lv) + " |",
             "|" + "---|" * (3 + len(lv))]
    for key in BLIND:
        for kind in KINDS:
            for r in results:
                if (r["condition"], r["observer"]) == (key, OBS_NAMES[kind]) and r["setting"] in ("frozen", "pooled"):
                    cells = [r["jams_by_level"][x] for x in lv]
                    lines.append(f"| {rb.BY_KEY[key].label} | {r['observer']} | "
                                 f"{'nominal' if r['setting'] == 'frozen' else 'fix 1'} | "
                                 + " | ".join(f"{ms(c['median_ms'])}, {ms(c['p95_ms'])}" if c["detected"] else "none caught"
                                              for c in cells) + " |")
    return lines


def rule_text(rule):
    bw = "" if rule["bw"] is None else f"{rule['bw']:.0f} Hz, "
    win = "single sample" if rule["window_ms"] == 0 else f"{rule['window_ms']:g} ms"
    return f"{bw}{win}, {rule['a_th'] / 1e3:.1f} krad/s²"


def settings_line(results, setting):
    seen = {r["observer"]: rule_text(r["rule"]) for r in results if r["setting"] == setting}
    return "Settings: " + "; ".join(f"{k}: {v}" for k, v in seen.items()) + "."


def write_report(results, proto, path):
    every = [c.key for c in rb.CONDITIONS]
    known = [c.key for c in rb.CONDITIONS if not c.blind]
    lines = [
        "# Robustness: hot motor, heavier chain, inverter dead time", "",
        "Generated by scripts/run_robustness.py. Synthetic loads, simulation only, 15 kHz.", "",
        f"Each row has {proto.n_normal} runs of normal cutting ({proto.n_normal * proto.normal_s:.0f} s) and "
        f"{proto.n_eval} jams per severity that no tuning step has seen. The columns 2 Nm to 6 Nm count the jams "
        f"caught at that final load torque, out of {proto.n_eval}. \"Late\" is more than {rb.LATE_MS:.0f} ms after the "
        "load starts to rise. The load in brackets after a false alarm is the level of the cut that caused it. "
        f"At rated speed the cold motor can hold {rb.available_torque(rb.BY_KEY['nominal']):.2f} Nm and the hot one "
        f"{rb.available_torque(rb.BY_KEY['hot']):.2f} Nm. Except in the rows \"speed "
        "gains adapted\", the software still assumes the cold motor, the bare rotor and no dead time.", "",
        "## Frozen: the setting tuned on the nominal motor", "", settings_line(results, "frozen"), "",
        *table(results, "frozen", every), "",
        "## Retuned: the same tuning method, repeated in each condition", "",
        "The tuning step counts every detection before the rotor is down to 20 % of rated speed, also the late "
        "ones, and only has windows up to 8 ms to choose from. With a heavy chain it therefore sometimes picks a short "
        "window that catches 2 Nm jams late.", "",
        *table(results, "retuned", every), "",
        "## Fix 1: one setting for all conditions, windows up to 16 ms", "",
        "The threshold is 1.1 times the largest deceleration on set A over all conditions "
        f"(without {' and '.join(rb.BY_KEY[k].label for k in known)}). Bandwidth and window have the highest "
        "detection rate on set T over the same conditions.", "",
        settings_line(results, "pooled"), "", *table(results, "pooled", BLIND), "",
        "## Fix 2: deceleration only counts while the current reference is at its limit", "",
        "Tuned over all conditions like fix 1. The current reference has to be at 60 A during the whole window.", "",
        settings_line(results, "limit"), "", *table(results, "limit", BLIND), "",
        "## Latency by severity", "",
        "Median and 95th percentile in ms over the jams that were caught, late ones included.", "",
        *latency_table(results), ""]
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    proto = Protocol(n_normal=6, normal_s=2.0, n_tune=3, n_eval=4) if args.quick else Protocol()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        chosen = tune(ex, proto)
        print(f"tuned after {time.time() - t0:.0f} s", flush=True)
        results = evaluate(ex, chosen, proto)
    if not args.quick:
        check_nominal(results)
    out = ROOT / "results"
    name = "robustness_quick" if args.quick else "robustness"
    conditions = {c.key: dict(label=c.label, software_knows=not c.blind, **c.hw) for c in rb.CONDITIONS}
    (out / f"{name}.json").write_text(json.dumps(
        {"protocol": proto.__dict__, "fs": rb.FS, "conditions": conditions, "results": results}, indent=1) + "\n")
    write_report(results, proto, out / f"{name}.md")
    print(f"done in {time.time() - t0:.0f} s, see results/{name}.md")


if __name__ == "__main__":
    main()
