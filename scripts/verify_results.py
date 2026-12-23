"""Recompute reported aggregates from shipped per-run scores, using the standard library."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT / "results" / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def gain(base, new):
    return 100 * (1 - float(new) / float(base))


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-8)


def paper():
    saved = read("reproduction/metrics.csv")
    with (ROOT / "configs/experiments.json").open(encoding="utf-8") as f:
        plan = {job["id"]: job for job in json.load(f)["runs"]}
    require(len(saved) == len(plan) == 229 and {r["id"] for r in saved} == set(plan),
            "Missing or duplicated run IDs")
    failed, main, referenced = set(), set(), set()
    for r in saved:
        key = r["id"]
        job = plan[key]
        require(r["dataset"] == job["dataset"] and int(r["H"]) == job["args"]["pred_len"], key)
        if key.startswith(("T2-", "T3-", "T4-", "T5-")):
            main.add(key)
        if not job["reference"]:
            continue
        referenced.add(key)
        for stat in ("MSE", "MAE"):
            value, ref = float(r[stat]), float(job["reference"][stat])
            require(math.isfinite(value) and close(r[stat + "_paper"], ref), key)
            if abs(value - ref) > max(0.001, 0.05 * abs(ref)):
                failed.add(key)
    require(len(main) == 84 and main <= referenced and len(referenced) == 172, "Wrong coverage")
    require(failed == {"T5-03", "T5-04", "T5-11", "T5-12"}, "Unexpected exceptions")
    print(f"Main tables: {len(main - failed)}/{len(main)} within tolerance; "
          f"all comparable: {len(referenced - failed)}/{len(referenced)}")
    print("Outside tolerance:", ", ".join(sorted(failed)))


def delay():
    pairs = read("delay/paired_effects.csv")
    gains = defaultdict(list)
    seen = set()
    for r in pairs:
        key = (r["dataset"], r["H"], r["seed"], r["delay"])
        require(key not in seen, f"Duplicate pair {key}")
        seen.add(key)
        score = gain(r["MSE_clean_off"], r["MSE_clean_on"])
        require(close(score, r["MSE_gate_pct"]), f"Gate effect mismatch {key}")
        if r["delay"] == "24":
            gains[key[:2]].append(score)
    require(len(seen) == 72 and len(gains) == 6 and all(len(x) == 3 for x in gains.values()),
            "Incomplete paired delay experiment")
    wins = sum(v > 0 for vs in gains.values() for v in vs)
    macro = fmean(map(fmean, gains.values()))
    require(wins == 7 and round(macro, 5) == -0.00255, "Unexpected delay result")
    print(f"Fixed attenuation (24 steps): MSE gain {macro:+.5f}% ({wins}/18)")


def calibration():
    rows = read("calibration/all_scores.csv")
    summary = {(r["scope"], r["arm"], r["delay"]): r for r in read("calibration/summary.csv")}
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for r in rows:
        scope = r["split"]
        if scope == "weekly" and r["H"] in ("192", "720"):
            scope = "weekly_extra"
        group = (scope, r["arm"], r["delay"])
        task = (r["dataset"], r["H"])
        ident = (group, task, r["seed"])
        require(ident not in seen, f"Duplicate observation {ident}")
        seen.add(ident)
        g = tuple(gain(r["base_" + k], r[k]) for k in ("MSE", "MAE"))
        require(close(g[0], r["gain_pct"]) and close(g[1], r["mae_gain_pct"]), str(ident))
        groups[group][task].append(g)
    require(len(rows) == 2104 and groups.keys() == summary.keys(), "Incomplete calibration results")
    for group, tasks in groups.items():
        target = summary[group]
        mse, mae = [fmean(fmean(x[i] for x in values) for values in tasks.values()) for i in (0, 1)]
        wins = sum(x[0] > 0 for values in tasks.values() for x in values)
        require(len(tasks) == int(target["tasks"]) and wins == int(target["improved_seeds"])
                and close(mse, target["gain_pct"]) and close(mae, target["mae_gain_pct"]), str(group))
        if group[0] == "confirmation" and group[2] == "24" and group[1] in ("week_target", "age", "blend"):
            require(len(tasks) == 4 and all(len(x) == 3 for x in tasks.values()), str(group))
            print(f"ETT holdout, {group[1]}: MSE {mse:+.3f}%, MAE {mae:+.3f}% ({wins}/12)")
    print(f"Checked {len(rows)} per-run scores against {len(summary)} aggregates.")


if __name__ == "__main__":
    paper()
    delay()
    calibration()
