"""Compare the discrete service clock with ideal round robin on the full grid.

Count every record once per scored tick. The schedule is deterministic and
shared by all seven seeds. Distances between distributions are descriptive.
They are not statistics from independent random samples.
"""
from collections import Counter
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def histogram(n, rate, p):
    """Count ages in ticks from consecutive cumulative delivery totals."""
    dt = p['dt']
    assert 0 < p['ell'] < dt
    start = round(p['T_warm'] / dt)
    stop = start + round(p['T_sim'] / dt)
    # Multiply by four to represent the fractional slot budget exactly.
    credit = round(4 * dt * rate)
    assert abs(credit - 4 * dt * rate) < 1e-12
    hist = Counter()
    for k in range(start, stop):
        remaining = n
        age = 0
        while remaining > 0:
            end = k - age
            assert end > 0
            batch = end * credit // 4 - (end - 1) * credit // 4
            used = min(remaining, batch)
            age += 1
            if used:
                hist[age] += used
                remaining -= used
    assert sum(hist.values()) == n * (stop - start)
    return [(i * dt, c / hist.total()) for i, c in sorted(hist.items())]


def audit(row, p):
    report, n, rate = row['report'], int(row['N']), float(row['mu'])
    t, lag = n / rate, p['ell']
    dist = histogram(n, rate, p)
    assert abs(sum(d*w for d, w in dist) - float(row['mean_age_s'])) < 1e-8
    j = 2 if report == 'position' else 4
    moment = sum(((d - lag)/t)**j * w for d, w in dist)
    assert abs(moment - float(row[f'm{j}'])) < 1e-10
    # Check both sides at each jump of the empirical cumulative distribution.
    gap = total = 0.0
    for d, w in dist:
        u = min(1.0, max(0.0, (d - lag) / t))
        gap = max(gap, abs(total - u), abs(total + w - u))
        total += w
    v, a, b = p['v'], p['a'], p['s0_eff']/2

    def squared(d):
        r = v*d if report == 'position' else min(v*d, a*d*d/2)
        return (b + r)**2

    # Simpson integration, split at the center switch. Integrands have
    # degree at most four. Independent of reanalyze.py's antiderivatives.
    def integral(x, y):
        m = 256
        step = (y-x)/m
        terms = (squared(x + i*step) * (4 if i % 2 else 2) for i in range(1, m))
        return step * (squared(x) + squared(y) + math.fsum(terms)) / 3

    cut = min(lag + t, 2*v/a)
    assert cut >= lag
    ideal = (integral(lag, cut) + integral(cut, lag+t)) / t
    discrete = sum(w * squared(d) for d, w in dist)
    return dict(report=report, mu=rate, N=n, nearest=row['nearest'],
                moment_order=j, moment=moment, cdf_gap=gap,
                moment_change_pct=100*((j+1)*moment - 1),
                mean_area_change_pct=100*(discrete/ideal - 1))


def main():
    params = json.loads((ROOT/'data/sweep.json').read_text())['params']
    with (RESULTS/'all_grid.csv').open(newline='') as source:
        rows = [audit(r, params) for r in csv.DictReader(source)]
    assert len(rows) == 128
    with (RESULTS/'age_audit.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for report in ['position', 'intent']:
        for mode in ['nearest', 'full']:
            cases = [r for r in rows if r['report'] == report and
                     (mode == 'full' or r['nearest'] == 'True')]
            assert len(cases) == (64 if mode == 'full' else 8)
            for key in ['cdf_gap', 'moment_change_pct', 'mean_area_change_pct']:
                worst = max(cases, key=lambda r: abs(r[key]))
                print(report, mode, key, round(worst[key], 6),
                      'at', worst['mu'], 'updates/s and', worst['N'], 'drones')


if __name__ == '__main__':
    main()
