"""Regenerate all closed-loop evidence from individual seed-level runs."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import (ETA_HEX, PHI_RIGOROUS, capacity_exact, crossover_age,
                   geometry_limit, polydisperse_hole_density, s0_effective)
from sim import run

OUT = os.path.join(HERE, "..", "out")
os.makedirs(OUT, exist_ok=True)

L, v, a, s_min, ell = 4000.0, 20.0, 5.0, 30.0, 0.1
A = L * L
dt = 0.2
t_man = v / a
s0 = s0_effective(s_min, v, t_man)
MUS = [6.25, 12.5, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0]
FRACS = [0.55, 0.75, 0.95, 1.15, 1.40, 1.75, 2.20, 2.70]
SEED_VALUES = [31 + 977 * s for s in range(7)]
T_SIM = 300.0
T_WARM = 60.0
TARGETS = [0.1, 0.5, 2.0]
TARGET_MAIN = 0.5
WORKERS = min(7, max(1, os.cpu_count() or 1))


def _one(job):
    return run(**job)


def _episodes(base, seeds=SEED_VALUES, workers=WORKERS):
    jobs = [dict(base, seed=seed) for seed in seeds]
    if workers == 1:
        return [_one(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        return list(pool.map(_one, jobs))


def _point(N, mu, twin, *, perfect_twin=False, run_dt=dt, run_T=T_SIM,
           seeds=SEED_VALUES, scheduler="round_robin"):
    runs = _episodes(dict(
        N=N, mu=mu, L=L, v=v, a=a, s_min=s_min, ell=ell, twin=twin,
        scheduler=scheduler, dt=run_dt, T=run_T, T_warm=T_WARM,
        perfect_twin=perfect_twin,
    ), seeds=seeds)
    rates = np.array([x["los_per_ac_hour"] for x in runs])
    return dict(
        N=N,
        mean=float(rates.mean()),
        sd=float(rates.std(ddof=1)),
        runs=runs,
        speed_frac=float(np.mean([x["speed_frac"] for x in runs])),
    )


def main():
    res = {
        "params": dict(
            L=L, A=A, v=v, a=a, s_min=s_min, t_man=t_man, s0_eff=s0,
            ell=ell, T_sim=T_SIM, T_warm=T_WARM, seeds=len(SEED_VALUES),
            seed_values=SEED_VALUES, dt=dt, target_main=TARGET_MAIN,
            targets=TARGETS, phi=PHI_RIGOROUS, eta_hex_reference=ETA_HEX,
            polydisperse_counterexample_density=polydisperse_hole_density(),
            geometry_limit=geometry_limit(A, s0),
            geometry_limit_hex_reference=geometry_limit(A, s0, phi=ETA_HEX),
            crossover_age=crossover_age(v, a), workers=WORKERS,
        )
    }

    t0 = time.time()
    curves = {}
    for twin in ["position", "intent"]:
        for mu in MUS:
            n_env = capacity_exact(mu, A, v, a, s0, ell, twin)
            points = []
            for frac in FRACS:
                N = max(8, int(round(frac * n_env)))
                points.append(_point(N, mu, twin))
            curves[f"{twin}|{mu}"] = dict(
                twin=twin, mu=mu, N_envelope=n_env, points=points,
            )
            print(f"{twin:9s} mu={mu:7.2f} envelope={n_env:7.1f} "
                  f"NMAC={[round(p['mean'], 3) for p in points]} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    res["curves"] = curves

    # Perfect-state operational control.  It diagnoses the difference between
    # transient NMAC performance and instantaneous certified spacing; it is not
    # treated as a validation of the area envelope.
    control = []
    ng = geometry_limit(A, s0)
    for frac in FRACS:
        N = max(8, int(round(frac * ng)))
        point = _point(N, 1.0, "position", perfect_twin=True)
        control.append(point)
        print(f"perfect twin N={N:5d} envelope={ng:.1f} "
              f"NMAC={point['mean']:.3f} [{time.time()-t0:.0f}s]", flush=True)
    res["control_perfect_twin"] = dict(N_envelope=ng, points=control)

    # Age, queue, and scheduler validation.  Store full diagnostics.
    age_cases = []
    for scheduler, N, mu0 in [
        ("round_robin", 60, 25.0), ("round_robin", 200, 100.0),
        ("round_robin", 400, 400.0), ("round_robin", 120, 12.5),
        ("random", 60, 25.0), ("random", 120, 50.0),
    ]:
        rr = run(N, mu0, L=L, v=v, a=a, s_min=s_min, ell=ell,
                 twin="position", scheduler=scheduler, dt=dt, T=T_SIM,
                 T_warm=T_WARM, seed=5)
        age_cases.append(rr)
        print("age", scheduler, N, mu0, round(rr["age_mean"], 4),
              round(rr["age_pred_mean"], 4), flush=True)
    res["age_queue_validation"] = age_cases

    # Time-step convergence at two low- and two high-load conditions.  The same
    # three seeds are paired across dt values.
    dt_cases = []
    short_seeds = SEED_VALUES[:3]
    for twin, N, mu0 in [
        ("position", 140, 25.0), ("position", 420, 200.0),
        ("intent", 160, 25.0), ("intent", 480, 200.0),
    ]:
        row = dict(twin=twin, N=N, mu=mu0)
        for step in [0.2, 0.1]:
            p = _point(N, mu0, twin, run_dt=step, run_T=180.0,
                       seeds=short_seeds)
            row[f"dt={step}"] = p
        dt_cases.append(row)
        print("dt", twin, N, mu0, row["dt=0.2"]["mean"],
              row["dt=0.1"]["mean"], flush=True)
    res["timestep_validation"] = dt_cases

    with open(os.path.join(OUT, "sweep.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
