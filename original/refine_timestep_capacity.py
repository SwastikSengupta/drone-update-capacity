"""Matched-seed capacity-level time-step convergence around four crossings."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from sim import run

SWEEP = os.path.join(ROOT, "out", "sweep.json")
OUT = os.path.join(ROOT, "out", "timestep_capacity.json")
TARGET = 0.5
BOOT = 1500


def pava(y):
    blocks = []
    for i, value in enumerate(np.asarray(y, float)):
        blocks.append([i, i + 1, 1.0, value])
        while len(blocks) > 1 and blocks[-2][3] > blocks[-1][3]:
            a, b = blocks[-2], blocks[-1]
            w = a[2] + b[2]
            blocks[-2:] = [[a[0], b[1], w, (a[2]*a[3] + b[2]*b[3])/w]]
    out = np.empty(len(y))
    for lo, hi, _, value in blocks:
        out[lo:hi] = value
    return out


def crossing(ns, rates):
    ns = np.asarray(ns, float)
    y = pava(rates)
    if y[0] >= TARGET or y[-1] < TARGET:
        return float("nan")
    k = int(np.argmax(y >= TARGET))
    if y[k] == y[k-1]:
        return float(ns[k])
    f = (TARGET - y[k-1]) / (y[k] - y[k-1])
    return float(ns[k-1] + f * (ns[k] - ns[k-1]))


def one(job):
    return run(**job)


def summarize(ns, matrix, seed):
    rng = np.random.default_rng(seed)
    estimate = crossing(ns, matrix.mean(axis=1))
    samples = []
    for _ in range(BOOT):
        idx = rng.integers(0, matrix.shape[1], matrix.shape[1])
        value = crossing(ns, matrix[:, idx].mean(axis=1))
        if np.isfinite(value):
            samples.append(value)
    return {
        "estimate": estimate,
        "ci95": [float(np.quantile(samples, .025)),
                 float(np.quantile(samples, .975))],
        "bracket_probability": len(samples) / BOOT,
    }


def main():
    with open(SWEEP) as fh:
        sweep = json.load(fh)
    p = sweep["params"]
    seeds = p["seed_values"]
    cases = []
    jobs = []

    for twin in ("position", "intent"):
        for mu in (25.0, 200.0):
            curve = sweep["curves"][f"{twin}|{mu}"]
            points = curve["points"]
            means = np.asarray([x["mean"] for x in points])
            k = int(np.argmax(means >= TARGET))
            chosen = points[max(0, k-1):min(len(points), k+2)]
            if len(chosen) != 3:
                raise RuntimeError("capacity crossing lacks a three-point local grid")
            case = {"twin": twin, "mu": mu,
                    "N_values": [x["N"] for x in chosen],
                    "runs_dt_02": [x["runs"] for x in chosen]}
            cases.append(case)
            for point in chosen:
                for seed in seeds:
                    jobs.append(dict(N=point["N"], mu=mu, L=p["L"], v=p["v"],
                                     a=p["a"], s_min=p["s_min"], ell=p["ell"],
                                     twin=twin, scheduler="round_robin", dt=0.1,
                                     T=p["T_sim"], T_warm=p["T_warm"], seed=seed))

    with ProcessPoolExecutor(max_workers=min(7, os.cpu_count() or 1)) as pool:
        results = list(pool.map(one, jobs))

    cursor = 0
    rows = []
    for case_index, case in enumerate(cases):
        fine = []
        for _ in case["N_values"]:
            fine.append(results[cursor:cursor+len(seeds)])
            cursor += len(seeds)
        coarse_matrix = np.asarray([[x["los_per_ac_hour"] for x in runs]
                                    for runs in case.pop("runs_dt_02")])
        fine_matrix = np.asarray([[x["los_per_ac_hour"] for x in runs]
                                  for runs in fine])
        coarse = summarize(case["N_values"], coarse_matrix, 8100 + case_index)
        fine_summary = summarize(case["N_values"], fine_matrix, 9100 + case_index)
        shift = 100.0 * (fine_summary["estimate"] / coarse["estimate"] - 1.0)
        rows.append({**case, "dt_02": coarse, "dt_01": fine_summary,
                     "capacity_shift_pct": shift,
                     "runs_dt_01": fine})
        print(case["twin"], case["mu"], case["N_values"],
              round(coarse["estimate"], 2), round(fine_summary["estimate"], 2),
              f"{shift:+.2f}%", flush=True)

    with open(OUT, "w") as fh:
        json.dump({"target": TARGET, "bootstrap_replicates": BOOT,
                   "cases": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
