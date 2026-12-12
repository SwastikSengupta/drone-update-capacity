"""Robust analysis of the regenerated simulation sweep.

Capacity crossings use monotone (isotonic) curves, uncertainty comes from a
seed-block bootstrap, and controller calibration is evaluated out of sample.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import (ETA_HEX, PHI_RIGOROUS, age_expectation, capacity_asymptotic,
                   capacity_exact, geometry_limit, local_exponent,
                   normalized_age_moment, radius, regime_ratio,
                   scaling_exponent, unit_ball_volume)

OUT = os.path.join(HERE, "..", "out")
with open(os.path.join(OUT, "sweep.json")) as fh:
    S = json.load(fh)
P = S["params"]
A, v, a = P["A"], P["v"], P["a"]
s0, ell = P["s0_eff"], P["ell"]
TARGET = P["target_main"]
BOOT = 1500
RNG = np.random.default_rng(20260829)


def pava(values, weights=None):
    """Nondecreasing weighted isotonic regression (pool-adjacent violators)."""
    y = np.asarray(values, float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, float)
    blocks = []
    for i, (yi, wi) in enumerate(zip(y, w)):
        blocks.append([i, i + 1, wi, yi])
        while len(blocks) >= 2 and blocks[-2][3] > blocks[-1][3]:
            left, right = blocks[-2], blocks[-1]
            weight = left[2] + right[2]
            mean = (left[2] * left[3] + right[2] * right[3]) / weight
            blocks[-2:] = [[left[0], right[1], weight, mean]]
    out = np.empty_like(y)
    for start, end, _, mean in blocks:
        out[start:end] = mean
    return out


def _unique_xy(N, y):
    N = np.asarray(N, float)
    y = np.asarray(y, float)
    order = np.argsort(N)
    N, y = N[order], y[order]
    un, inv = np.unique(N, return_inverse=True)
    if len(un) == len(N):
        return N, y
    sy = np.zeros(len(un)); count = np.zeros(len(un))
    np.add.at(sy, inv, y); np.add.at(count, inv, 1)
    return un, sy / count


def crossing(N, y, target):
    """Threshold crossing after enforcing a nondecreasing response."""
    N, y = _unique_xy(N, y)
    y = pava(y)
    if y[0] >= target:
        return float(N[0])
    if y[-1] < target:
        return float("nan")
    k = int(np.argmax(y >= target))
    if y[k] == y[k - 1]:
        return float(N[k])
    frac = (target - y[k - 1]) / (y[k] - y[k - 1])
    return float(N[k - 1] + frac * (N[k] - N[k - 1]))


def seed_rates(point):
    return np.asarray([r["los_per_ac_hour"] for r in point["runs"]], float)


def bootstrap_curve(points, target, B=BOOT):
    """Paired seed-block bootstrap across every N on one curve."""
    N = np.asarray([p["N"] for p in points], float)
    rates = np.stack([seed_rates(p) for p in points])
    n_seed = rates.shape[1]
    estimate = crossing(N, rates.mean(axis=1), target)
    samples = np.empty(B)
    for b in range(B):
        idx = RNG.integers(0, n_seed, size=n_seed)
        samples[b] = crossing(N, rates[:, idx].mean(axis=1), target)
    finite = samples[np.isfinite(samples)]
    lo, hi = ((float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975)))
              if len(finite) else (float("nan"), float("nan")))
    return dict(estimate=estimate, ci95=[lo, hi],
                bracket_probability=float(len(finite) / B)), samples


def empirical_exponent(mus, capacities):
    mus = np.asarray(mus, float); capacities = np.asarray(capacities, float)
    good = np.isfinite(capacities) & (capacities > 0)
    return float(np.polyfit(np.log(mus[good]), np.log(capacities[good]), 1)[0])


def _moments_at_capacity(N, mu, twin):
    T = N / mu
    m1 = age_expectation(T, ell, lambda D: radius(D, v, a, twin))
    m2 = age_expectation(T, ell, lambda D: radius(D, v, a, twin) ** 2)
    return m1, m2


def calibrate(rows, train_idx, alpha, capacities=None):
    """Fit only kappa; alpha is fixed by the independent perfect-twin control."""
    ns = np.asarray([r["N_sim"] for r in rows] if capacities is None else capacities,
                    float)
    mus = np.asarray([r["mu"] for r in rows], float)
    K = PHI_RIGOROUS * A / unit_ball_volume(2)

    def residual(q):
        kappa = q[0]
        out = []
        for i in train_idx:
            m1, m2 = _moments_at_capacity(ns[i], mus[i], rows[i]["twin"])
            lhs = ns[i] * (alpha ** 2 + 2 * alpha * kappa * m1 + kappa ** 2 * m2)
            out.append(np.log(lhs / K))
        return np.asarray(out)

    fit = least_squares(residual, [1.0],
                        bounds=([0.05], [8.0]),
                        xtol=1e-11, ftol=1e-11, gtol=1e-11)
    return float(alpha), float(fit.x[0])


analysis = {
    "params": P,
    "method": dict(bootstrap_replicates=BOOT, bootstrap_seed=20260829,
                   crossing="PAVA isotonic plus linear interpolation",
                   uncertainty="paired seed-block bootstrap"),
    "capacity": {},
    "fits": {},
}
boot_samples = {}

for twin in ["position", "intent"]:
    curves = sorted((c for c in S["curves"].values() if c["twin"] == twin),
                    key=lambda c: c["mu"])
    rows = []
    for c in curves:
        main, samples = bootstrap_curve(c["points"], TARGET)
        row = dict(
            twin=twin, mu=c["mu"], N_envelope=c["N_envelope"],
            N_sim=main["estimate"], N_sim_ci95=main["ci95"],
            bracket_probability=main["bracket_probability"],
            envelope_ratio=(main["estimate"] / c["N_envelope"]),
            envelope_local_exponent=local_exponent(
                c["mu"], A, v, a, s0, ell, twin),
            regime_ratio=regime_ratio(c["N_envelope"], c["mu"], v, a,
                                      s0, ell, twin),
        )
        for target in P["targets"]:
            summary, _ = bootstrap_curve(c["points"], target, B=500)
            row[f"N_sim@{target}"] = summary["estimate"]
            row[f"N_sim@{target}_ci95"] = summary["ci95"]
        rows.append(row)
        boot_samples[(twin, c["mu"])] = samples
    analysis["capacity"][twin] = rows

    mus = np.asarray([r["mu"] for r in rows])
    ns = np.asarray([r["N_sim"] for r in rows])
    exp = empirical_exponent(mus, ns)
    exp_boot = []
    for b in range(BOOT):
        draw = np.asarray([boot_samples[(twin, mu)][b] for mu in mus])
        if np.all(np.isfinite(draw)):
            exp_boot.append(empirical_exponent(mus, draw))
    analysis["fits"][twin] = dict(
        empirical_exponent=exp,
        empirical_exponent_ci95=[float(np.quantile(exp_boot, 0.025)),
                                 float(np.quantile(exp_boot, 0.975))],
        branch_exponent=scaling_exponent(twin, 2),
        n_curves=len(rows),
    )

# Threshold robustness of the ratio of empirical full-range slopes.
threshold_slopes = {}
for target in P["targets"]:
    vals = {}
    for twin in ["position", "intent"]:
        rows = analysis["capacity"][twin]
        vals[twin] = empirical_exponent(
            [r["mu"] for r in rows], [r[f"N_sim@{target}"] for r in rows])
    threshold_slopes[str(target)] = dict(
        position=vals["position"], intent=vals["intent"],
        ratio=vals["intent"] / vals["position"],
    )
analysis["threshold_robustness"] = threshold_slopes

# The perfect-twin control independently fixes the operational static margin.
control_points = S["control_perfect_twin"]["points"]
control_summary, perfect_samples = bootstrap_curve(control_points, TARGET)
K2 = PHI_RIGOROUS * A / unit_ball_volume(2)
alpha_fixed = float(np.sqrt(K2 / control_summary["estimate"]))

# Controller calibration: fit only kappa at alternating update rates, then
# evaluate the four untouched rates.
train_idx, test_idx = [0, 2, 4, 6], [1, 3, 5, 7]
analysis["heldout_calibration"] = {}
for twin in ["position", "intent"]:
    rows = analysis["capacity"][twin]
    alpha, kappa = calibrate(rows, train_idx, alpha_fixed)
    preds = [capacity_exact(r["mu"], A, v, a, s0, ell, twin,
                            alpha=alpha, kappa=kappa) for r in rows]
    test_err = np.asarray([preds[i] / rows[i]["N_sim"] - 1 for i in test_idx])

    # Bootstrap the calibration parameters.  This assesses seed uncertainty;
    # the held-out error separately assesses model-form generalization.
    boot_q = []
    for b in range(300):
        ns = [boot_samples[(twin, r["mu"])][b] for r in rows]
        n_perfect = perfect_samples[b]
        if np.all(np.isfinite(ns)) and np.isfinite(n_perfect):
            alpha_b = float(np.sqrt(K2 / n_perfect))
            boot_q.append(calibrate(rows, train_idx, alpha_b, ns))
    qa = np.asarray(boot_q)
    analysis["heldout_calibration"][twin] = dict(
        alpha=alpha, kappa=kappa,
        alpha_ci95=[float(np.quantile(qa[:, 0], 0.025)),
                    float(np.quantile(qa[:, 0], 0.975))],
        kappa_ci95=[float(np.quantile(qa[:, 1], 0.025)),
                    float(np.quantile(qa[:, 1], 0.975))],
        train_indices=train_idx, test_indices=test_idx,
        predictions=preds,
        heldout_mape_pct=float(100 * np.mean(np.abs(test_err))),
        heldout_max_abs_pct=float(100 * np.max(np.abs(test_err))),
        heldout_signed_pct=(100 * test_err).tolist(),
        interpretation=("constant radius inflation changes prefactors, not the "
                        "fractional exponent"),
    )

# Packing correction and scheduler/dimension generalization.
packing_rows = []
for twin in ["position", "intent"]:
    for mu in P.get("mu_values", [6.25, 25.0, 100.0, 400.0, 800.0]):
        n1 = capacity_exact(mu, A, v, a, s0, ell, twin, phi=1.0)
        nh = capacity_exact(mu, A, v, a, s0, ell, twin, phi=ETA_HEX)
        packing_rows.append(dict(twin=twin, mu=mu, rigorous=n1,
                                 hex_reference=nh, ratio=nh / n1))
analysis["packing_correction"] = dict(
    eta_hex=ETA_HEX,
    polydisperse_counterexample_density=P["polydisperse_counterexample_density"],
    rows=packing_rows,
    statement=("phi=1 is the rigorous unequal-radius volume envelope; eta_hex "
               "is retained only as an equal-radius sensitivity reference"),
)

sched = []
for d in [1, 2, 3]:
    for twin in ["position", "intent"]:
        q = 1 if twin == "position" else 2
        m_rr = normalized_age_moment(q * d, "round_robin")
        m_po = normalized_age_moment(q * d, "poisson")
        sched.append(dict(
            d=d, twin=twin, exponent=scaling_exponent(twin, d),
            rr_moment=m_rr, poisson_moment=m_po,
            poisson_to_rr_capacity=(m_rr / m_po) ** (1 / (1 + q * d)),
        ))
analysis["scheduler_dimension_robustness"] = sched

# Perfect-twin diagnostic, age/queue checks, and time-step convergence.
analysis["perfect_twin_control"] = dict(
    N_envelope=S["control_perfect_twin"]["N_envelope"],
    N_operational=control_summary["estimate"],
    N_operational_ci95=control_summary["ci95"],
    ratio=control_summary["estimate"] / S["control_perfect_twin"]["N_envelope"],
    alpha_operational=alpha_fixed,
    warning=("operational NMAC capacity and instantaneous certified-spacing "
             "capacity are different metrics"),
)

age_rows = []
for r in S["age_queue_validation"]:
    age_rows.append(dict(
        scheduler=r["scheduler"], N=r["N"], mu=r["mu"],
        measured=r["age_mean"], predicted=r["age_pred_mean"],
        abs_error=abs(r["age_mean"] - r["age_pred_mean"]),
        queue_conservation=(r["scheduled_updates"] - r["delivered_updates"] ==
                            r["pending_updates"]),
        peak_error=(None if r["age_pred_peak"] is None else
                    abs(r["age_peak"] - r["age_pred_peak"])),
    ))
analysis["age_queue_validation"] = age_rows

dt_rows = []
for row in S["timestep_validation"]:
    coarse, fine = row["dt=0.2"]["mean"], row["dt=0.1"]["mean"]
    dt_rows.append(dict(
        twin=row["twin"], N=row["N"], mu=row["mu"],
        rate_dt_02=coarse, rate_dt_01=fine,
        abs_difference=abs(coarse - fine),
        symmetric_relative_difference=(abs(coarse - fine) /
                                       max(0.5 * (coarse + fine), 0.1)),
    ))
analysis["timestep_validation"] = dt_rows

capacity_dt_path = os.path.join(OUT, "timestep_capacity.json")
if os.path.exists(capacity_dt_path):
    with open(capacity_dt_path) as fh:
        analysis["timestep_capacity_validation"] = json.load(fh)["cases"]

analysis["derived"] = dict(
    geometry_limit_phi1=geometry_limit(A, s0),
    geometry_limit_hex=geometry_limit(A, s0, phi=ETA_HEX),
    double_fleet_bandwidth_position=2 ** 1.5,
    double_fleet_bandwidth_intent=2 ** 1.25,
    double_bandwidth_gain_position=2 ** (2 / 3),
    double_bandwidth_gain_intent=2 ** (4 / 5),
    intent_branch_overlap_ceiling_ell0_kappa1=4 * v ** 2 / (3 * a),
    illustrative_s0_isolates_intent_branch=(s0 < 4 * v ** 2 / (3 * a)),
)

with open(os.path.join(OUT, "analysis.json"), "w") as fh:
    json.dump(analysis, fh, indent=1)

for twin in ["position", "intent"]:
    f = analysis["fits"][twin]
    c = analysis["heldout_calibration"][twin]
    print(f"\n{twin}: empirical full-range slope "
          f"{f['empirical_exponent']:.3f} "
          f"[{f['empirical_exponent_ci95'][0]:.3f}, "
          f"{f['empirical_exponent_ci95'][1]:.3f}]")
    print(f"  calibrated alpha={c['alpha']:.2f}, kappa={c['kappa']:.3f}; "
          f"held-out MAPE={c['heldout_mape_pct']:.1f}%")
    for r in analysis["capacity"][twin]:
        print(f"  mu={r['mu']:7.2f} N={r['N_sim']:7.1f} "
              f"CI={r['N_sim_ci95']} envelope={r['N_envelope']:7.1f}")
print("\npacking densities:", ETA_HEX,
      P["polydisperse_counterexample_density"], "< phi=1")
print("queue checks:", all(x["queue_conservation"]
                           for x in analysis["age_queue_validation"]))
