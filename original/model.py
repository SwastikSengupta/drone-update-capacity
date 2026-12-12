"""Staleness-limited certified-spacing capacity.

The model closes the loop

    fleet size -> update age -> reachable set -> exclusion volume -> fleet size.

It deliberately distinguishes two quantities that an earlier draft conflated:

* ``phi=1`` is the rigorous area/volume envelope for non-overlapping,
  unequal-radius exclusion balls. The hexagonal constant is only an
  equal-radius reference; it is not a universal bound for polydisperse discs.
* the analytic envelope is a feasibility screen for a certified pairwise
  spacing rule. It is not an operational near-mid-air-collision forecast.

For a scale-invariant update scheduler, write the twin age as

    D = ell + (N / mu) X,

where the normalized age X has a distribution independent of N. Round robin
has X ~ Uniform(0, 1); random per-source service has X ~ Exp(1). If reachable
radius grows as D**q in d dimensions, the information-limited capacity exponent
is q*d/(1+q*d), irrespective of the scheduler's constant, the occupancy factor,
or a controller-specific inflation kappa.

SI units are used throughout.
"""
from math import gamma, pi

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


PHI_RIGOROUS = 1.0
ETA_HEX = np.pi / np.sqrt(12.0)  # equal-radius planar packing reference only
SCHEDULERS = ("round_robin", "poisson")


def unit_ball_volume(d):
    """Volume of the unit ball in d Euclidean dimensions."""
    if int(d) != d or d < 1:
        raise ValueError("d must be a positive integer")
    return pi ** (d / 2.0) / gamma(d / 2.0 + 1.0)


# ---------------------------------------------------------------------------
# Age
# ---------------------------------------------------------------------------
def refresh_interval(N, mu):
    """Mean per-aircraft refresh interval under aggregate service rate mu."""
    if mu <= 0:
        raise ValueError("mu must be positive")
    return np.asarray(N, dtype=float) / mu


def age_peak(N, mu, ell=0.0):
    """Round-robin peak age (not finite for Poisson service)."""
    return refresh_interval(N, mu) + ell


def age_mean(N, mu, ell=0.0, scheduler="round_robin"):
    T = refresh_interval(N, mu)
    if scheduler == "round_robin":
        return ell + T / 2.0
    if scheduler == "poisson":
        return ell + T
    raise ValueError(f"unknown scheduler: {scheduler}")


def normalized_age_moment(order, scheduler="round_robin"):
    """E[X**order] for the normalized stationary age X."""
    if order < 0:
        raise ValueError("order must be nonnegative")
    if scheduler == "round_robin":
        return 1.0 / (order + 1.0)
    if scheduler == "poisson":
        return gamma(order + 1.0)
    raise ValueError(f"unknown scheduler: {scheduler}")


def age_expectation(T, ell, fn, scheduler="round_robin"):
    """Evaluate E[fn(ell + T*X)] for a supported normalized-age law."""
    if T < 0 or ell < 0:
        raise ValueError("T and ell must be nonnegative")
    if T == 0:
        return float(fn(ell))
    if scheduler == "round_robin":
        val, _ = quad(lambda x: float(fn(ell + T * x)), 0.0, 1.0,
                      limit=250, epsabs=1e-11, epsrel=1e-11)
        return val
    if scheduler == "poisson":
        val, _ = quad(lambda x: float(fn(ell + T * x)) * np.exp(-x),
                      0.0, np.inf, limit=350, epsabs=1e-10, epsrel=1e-10)
        return val
    raise ValueError(f"unknown scheduler: {scheduler}")


# ---------------------------------------------------------------------------
# Reachability
# ---------------------------------------------------------------------------
def radius(D, v, a=None, twin="position"):
    """Radius of a guaranteed reachable disc.

    Position-only: centre is the last reported position, radius vD.

    Intent-carrying: for D <= 2v/a the disc is centred at the constant-velocity
    extrapolation and has radius aD^2/2. For older reports the smaller valid
    disc is centred back at the last reported position and has radius vD.
    The change of centre is essential; ``min`` is not valid about one fixed
    centre across both branches.
    """
    D = np.asarray(D, dtype=float)
    if np.any(D < 0):
        raise ValueError("age must be nonnegative")
    if twin == "position":
        return v * D
    if twin != "intent" or a is None or a <= 0:
        raise ValueError("intent twins require positive acceleration a")
    return np.minimum(v * D, 0.5 * a * D ** 2)


def uses_extrapolated_center(D, v, a):
    """True on the acceleration-disc branch of an intent reachable set."""
    return np.asarray(D, dtype=float) <= crossover_age(v, a)


def crossover_age(v, a):
    """Age at which aD^2/2 and vD are equal."""
    if v < 0 or a <= 0:
        raise ValueError("v must be nonnegative and a positive")
    return 2.0 * v / a


def s0_effective(s_min, v, t_man):
    """Illustrative age-independent pairwise budget.

    This is an operational design choice, not a universal stopping theorem:
    physical minimum plus maximum-closing-speed travel during lead time t_man.
    """
    return s_min + 2.0 * v * t_man


# ---------------------------------------------------------------------------
# Certified-spacing envelope
# ---------------------------------------------------------------------------
def rho_power_mean(T, ell, v, a, s0, twin, *, d=2, kappa=1.0,
                   scheduler="round_robin", alpha=None):
    """E[(alpha + kappa*r(D))**d].

    The certified kinematic choice is alpha=s0/2 and kappa=1. Other values can
    be estimated for a particular operational controller, but alter only the
    prefactor when constant across scale.
    """
    if d < 1 or kappa < 0:
        raise ValueError("d must be positive and kappa nonnegative")
    base = s0 / 2.0 if alpha is None else float(alpha)
    if base < 0:
        raise ValueError("alpha must be nonnegative")
    return age_expectation(
        T, ell,
        lambda D: (base + kappa * float(radius(D, v, a, twin))) ** d,
        scheduler,
    )


def capacity_exact(mu, volume, v, a=None, s0=190.0, ell=0.0,
                   twin="position", *, phi=PHI_RIGOROUS, kappa=1.0, d=2,
                   scheduler="round_robin", alpha=None, hi=1e5):
    """Largest continuous N allowed by the certified-spacing envelope.

        N E[(alpha + kappa r(D))^d] <= phi * volume / V_d,
        D = ell + (N/mu) X.

    ``phi=1`` is rigorous as a necessary volume condition for unequal balls.
    Values below one are optional occupancy assumptions, not universal bounds.
    """
    if not (0 < phi <= 1):
        raise ValueError("phi must lie in (0, 1]")
    if volume <= 0:
        raise ValueError("volume must be positive")
    K = phi * volume / unit_ball_volume(d)
    g = lambda N: (N * rho_power_mean(N / mu, ell, v, a, s0, twin,
                                      d=d, kappa=kappa, scheduler=scheduler,
                                      alpha=alpha) - K)
    if g(1.0) > 0:
        return 0.0
    upper = float(hi)
    while g(upper) < 0 and upper < 1e12:
        upper *= 10.0
    return brentq(g, 1.0, upper, xtol=1e-8, rtol=1e-13)


def growth_parameters(v, a, twin):
    """Return (c, q) for r(D)=c D^q on the requested asymptotic branch."""
    if twin == "position":
        return float(v), 1.0
    if twin == "intent":
        if a is None or a <= 0:
            raise ValueError("intent twins require positive a")
        return 0.5 * float(a), 2.0
    raise ValueError(f"unknown twin: {twin}")


def scaling_exponent(twin="position", d=2):
    """Information-limited exponent qd/(1+qd)."""
    q = 1.0 if twin == "position" else 2.0 if twin == "intent" else None
    if q is None:
        raise ValueError(f"unknown twin: {twin}")
    return q * d / (1.0 + q * d)


def capacity_asymptotic(mu, volume, v, a=None, twin="position", *,
                        phi=PHI_RIGOROUS, kappa=1.0, d=2,
                        scheduler="round_robin"):
    """Information-limited closed form for the selected growth branch.

    For intent this is the acceleration-disc branch and therefore applies only
    while the relevant ages remain below 2v/a. Very stale intent reports revert
    to the position branch because of the hard speed cap.
    """
    c, q = growth_parameters(v, a, twin)
    moment = normalized_age_moment(q * d, scheduler)
    power = q * d
    num = phi * volume * mu ** power
    den = unit_ball_volume(d) * kappa ** d * c ** d * moment
    return (num / den) ** (1.0 / (1.0 + power))


def geometry_limit(volume, s0, *, phi=PHI_RIGOROUS, d=2, alpha=None):
    """Age-independent certified-spacing volume envelope."""
    base = s0 / 2.0 if alpha is None else float(alpha)
    return phi * volume / (unit_ball_volume(d) * base ** d)


def regime_ratio(N, mu, v, a, s0, ell=0.0, twin="position", *,
                 kappa=1.0, scheduler="round_robin"):
    """Mean staleness contribution divided by static pairwise budget."""
    T = float(N) / mu
    er = age_expectation(T, ell, lambda D: radius(D, v, a, twin), scheduler)
    return 2.0 * kappa * er / s0


def regime_boundary_N(mu, v, s0, ell=0.0, kappa=1.0):
    """Position-twin N where 2*kappa*v*E[D] equals s0 under round robin."""
    return max(0.0, mu * (s0 / (kappa * v) - 2.0 * ell))


def local_exponent(mu, volume, v, a=None, s0=190.0, ell=0.0,
                   twin="position", *, phi=PHI_RIGOROUS, kappa=1.0, d=2,
                   scheduler="round_robin", alpha=None, h=1.02):
    """Numerical d log N / d log mu for the exact fixed point."""
    args = dict(volume=volume, v=v, a=a, s0=s0, ell=ell, twin=twin,
                phi=phi, kappa=kappa, d=d, scheduler=scheduler, alpha=alpha)
    lo = capacity_exact(mu=mu / h, **args)
    up = capacity_exact(mu=mu * h, **args)
    return np.log(up / lo) / np.log(h ** 2)


def polydisperse_hole_density():
    """Explicit density beating eta_hex by filling every triangular hole.

    Unit discs in a triangular lattice leave two holes per disc; each accepts a
    disc of radius 2/sqrt(3)-1. The construction proves eta_hex is not a
    universal upper bound for unequal discs.
    """
    small = 2.0 / np.sqrt(3.0) - 1.0
    return ETA_HEX * (1.0 + 2.0 * small ** 2)
