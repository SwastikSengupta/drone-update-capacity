"""Closed-loop stress simulation for a twin-mediated separation service.

The simulation is intentionally an *operational NMAC stress test*, not a proof
that the certified-spacing envelope in model.py is sufficient.  It tests the
mechanism and scale dependence while holding one simple controller fixed.

Corrections relative to the first package:

* in-flight reports are kept in a delivery queue, so a newer report cannot
  overwrite an older undelivered one;
* twins start from a valid t=0 report, eliminating an artificial stale startup;
* intent reachability switches both radius and centre at D=2v/a;
* a perfect-twin control is explicit and cannot allocate a billion updates;
* individual seed-level outcomes and queue diagnostics are returned.
"""
from collections import deque
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from model import radius, s0_effective as _s0_eff, uses_extrapolated_center


def wrap_delta(d, L):
    """Minimum-image displacement on a square torus of side L."""
    return d - L * np.round(d / L)


def intent_estimate(rep_p, rep_u, age, v, a, L):
    """Reachable-disc centre and radius for an intent-carrying twin."""
    extrap = uses_extrapolated_center(age, v, a)
    est = rep_p.copy()
    est[extrap] = rep_p[extrap] + rep_u[extrap] * age[extrap, None]
    return est % L, radius(age, v, a, "intent"), extrap


def _update_indices(N, n_up, ptr, scheduler, rng):
    if n_up <= 0:
        return np.empty(0, dtype=int), ptr
    if scheduler == "round_robin":
        idx = (ptr + np.arange(n_up, dtype=int)) % N
        return idx, (ptr + n_up) % N
    if scheduler == "random":
        return rng.integers(0, N, size=n_up), ptr
    raise ValueError(f"unknown scheduler: {scheduler}")


def run(N, mu, *, L=4000.0, v=20.0, a=5.0, s_min=30.0, t_man=None,
        ell=0.1, twin="position", scheduler="round_robin", dt=0.2, T=300.0,
        T_warm=60.0, T_leg=120.0, gain=3.0, seed=0, collect_age=False,
        perfect_twin=False):
    """Run one deterministic-seed episode and return measured outcomes."""
    if N < 2 or mu <= 0 or dt <= 0 or T <= 0:
        raise ValueError("N>=2 and positive mu, dt, T are required")
    if ell < 0:
        raise ValueError("ell must be nonnegative")

    rng = np.random.default_rng(seed)
    s0 = _s0_eff(s_min, v, v / a if t_man is None else t_man)
    steps = int(round((T + T_warm) / dt))
    warm = int(round(T_warm / dt))

    p = rng.uniform(0, L, size=(N, 2))
    th = rng.uniform(0, 2 * np.pi, size=N)
    u = v * np.column_stack([np.cos(th), np.sin(th)])
    des = u.copy()

    # Twin store, valid from t=0.  Each pending batch is
    # (arrival_time, indices, positions, velocities, measurement_time).
    rep_p, rep_u = p.copy(), u.copy()
    rep_t = np.zeros(N)
    pending = deque()
    ptr, credit = 0, 0.0
    scheduled_updates = delivered_updates = 0

    los_events = 0          # operational NMAC: true distance < s_min
    in_los = set()
    envelope_events = 0     # true distance < controller's current S_ij
    in_envelope = set()
    age_sum = age_sq_sum = age_peak_seen = 0.0
    age_n = 0
    speed_sum = 0.0
    speed_n = 0
    extrap_sum = 0
    ages_trace = []

    for k in range(steps):
        t = k * dt
        scoring = k >= warm

        if perfect_twin:
            rep_p[:], rep_u[:], rep_t[:] = p, u, t
        else:
            credit += mu * dt
            n_up = int(credit + 1e-12)
            credit -= n_up
            idx, ptr = _update_indices(N, n_up, ptr, scheduler, rng)
            if len(idx):
                pending.append((t + ell, idx, p[idx].copy(), u[idx].copy(), t))
                scheduled_updates += len(idx)

            # Fixed ell preserves chronological delivery order.  Keeping every
            # batch prevents the overwrite/starvation bug in the first version.
            while pending and pending[0][0] <= t + 1e-12:
                _, idx, pp, uu, stamp = pending.popleft()
                newer = stamp >= rep_t[idx]
                if np.any(newer):
                    use_idx = idx[newer]
                    rep_p[use_idx], rep_u[use_idx], rep_t[use_idx] = \
                        pp[newer], uu[newer], stamp
                delivered_updates += len(idx)

        age = np.maximum(t - rep_t, 0.0)

        if twin == "position":
            est = rep_p % L
            r = radius(age, v, a, "position")
            extrap = np.zeros(N, dtype=bool)
        elif twin == "intent":
            est, r, extrap = intent_estimate(rep_p, rep_u, age, v, a, L)
        else:
            raise ValueError(f"unknown twin: {twin}")

        # A disc of this radius covers the full square torus; larger uncertainty
        # contains no extra spatial information.
        r = np.minimum(r, L / np.sqrt(2.0))
        R = s0 + 2.0 * float(r.max())

        # Twin-only deconfliction.
        push = np.zeros((N, 2))
        pairs = cKDTree(est, boxsize=L).query_pairs(R, output_type="ndarray")
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            S = s0 + r[i] + r[j]
            d = wrap_delta(est[i] - est[j], L)
            dn = np.hypot(d[:, 0], d[:, 1])
            hit = dn < S
            if hit.any():
                i, j, S, d, dn = i[hit], j[hit], S[hit], d[hit], dn[hit]
                e = d / np.maximum(dn, 1e-9)[:, None]
                wgt = ((S - dn) / np.maximum(S, 1e-9))[:, None]
                np.add.at(push, i, wgt * e)
                np.add.at(push, j, -wgt * e)

        # Speed-limited commanded velocity and acceleration-limited execution.
        w = des + gain * v * push
        sp = np.hypot(w[:, 0], w[:, 1])
        over = sp > v
        w[over] *= (v / sp[over])[:, None]
        dv = w - u
        mag = np.hypot(dv[:, 0], dv[:, 1])
        big = mag > a * dt
        dv[big] *= (a * dt / mag[big])[:, None]
        u_prev = u.copy()
        u += dv
        # Trapezoidal position update represents the bounded acceleration over
        # the interval.  A semi-implicit p += u_new*dt step would travel an
        # extra |dv|*dt/2 and can escape the continuous-time reachable disc.
        p = (p + 0.5 * (u_prev + u) * dt) % L

        if T_leg > 0 and k % int(round(T_leg / dt)) == int(round(T_leg / dt)) - 1:
            th = rng.uniform(0, 2 * np.pi, size=N)
            des = v * np.column_stack([np.cos(th), np.sin(th)])

        if scoring:
            gt = cKDTree(p, boxsize=L)
            gp = gt.query_pairs(s_min, output_type="ndarray")
            now = set(map(tuple, gp)) if len(gp) else set()
            los_events += len(now - in_los)
            in_los = now

            gq = gt.query_pairs(R, output_type="ndarray")
            now_env = set()
            if len(gq):
                ii, jj = gq[:, 0], gq[:, 1]
                Sij = s0 + r[ii] + r[jj]
                dd = wrap_delta(p[ii] - p[jj], L)
                bad = np.hypot(dd[:, 0], dd[:, 1]) < Sij
                if bad.any():
                    now_env = set(map(tuple, gq[bad]))
            envelope_events += len(now_env - in_envelope)
            in_envelope = now_env

            age_sum += float(age.sum())
            age_sq_sum += float(np.square(age).sum())
            age_peak_seen = max(age_peak_seen, float(age.max()))
            age_n += N
            speed_sum += float(np.hypot(u[:, 0], u[:, 1]).sum())
            speed_n += N
            extrap_sum += int(extrap.sum())
            if collect_age:
                ages_trace.append(float(age.mean()))

    aircraft_hours = T / 3600.0 * N
    mean_age = age_sum / max(age_n, 1)
    return dict(
        N=N, mu=mu, twin=twin, scheduler=scheduler, seed=seed,
        perfect_twin=perfect_twin,
        los_per_ac_hour=los_events / max(aircraft_hours, 1e-12),
        los_events=los_events,
        envelope_per_ac_hour=envelope_events / max(aircraft_hours, 1e-12),
        envelope_events=envelope_events,
        age_mean=mean_age,
        age_second_moment=age_sq_sum / max(age_n, 1),
        age_peak=age_peak_seen,
        age_pred_mean=(0.0 if perfect_twin else
                       N / (2.0 * mu) + ell if scheduler == "round_robin" else
                       N / mu + ell),
        age_pred_peak=(0.0 if perfect_twin else
                       N / mu + ell if scheduler == "round_robin" else None),
        speed_frac=speed_sum / max(speed_n, 1) / v,
        intent_extrapolated_fraction=extrap_sum / max(age_n, 1),
        scheduled_updates=scheduled_updates,
        delivered_updates=delivered_updates,
        pending_updates=sum(len(batch[1]) for batch in pending),
        ages_trace=ages_trace if collect_age else None,
    )


def capacity(mu, *, target=0.5, lo=4, hi=2048, reps=5, base_seed=0, **kw):
    """Largest integer N below a mean operational NMAC-rate threshold."""
    cache = {}

    def rate(N):
        if N not in cache:
            cache[N] = [run(N, mu, seed=base_seed + 977 * s, **kw)
                        for s in range(reps)]
        return float(np.mean([x["los_per_ac_hour"] for x in cache[N]]))

    if rate(lo) > target:
        return lo, cache
    while rate(hi) <= target and hi <= 100000:
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if rate(mid) <= target:
            lo = mid
        else:
            hi = mid
    return lo, cache
