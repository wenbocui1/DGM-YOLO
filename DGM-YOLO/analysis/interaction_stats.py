# -*- coding: utf-8 -*-
"""Interaction contrasts.

    g = y_XY - y_X - y_Y + y_0

``paired`` reads one value per (configuration, seed) from a long-format CSV.
``marginal`` starts from per-configuration means and standard deviations. Both
report a Welch--Satterthwaite interval and a Holm correction over the six pairs.
"""
import argparse
import csv
import json
import math
import os

N_DEFAULT = 5
PAIRS = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("B", "D"), ("C", "D")]

# Table 10, 30-shot column: configuration -> (mean, sd) over five seeds
TABLE10 = {
    "base": (72.4, 0.4), "A": (74.6, 0.6), "B": (73.9, 0.6), "C": (75.4, 0.4),
    "D": (74.2, 0.7), "AB": (77.6, 0.7), "AC": (78.6, 0.2), "AD": (77.9, 0.6),
    "BC": (78.2, 0.6), "BD": (77.1, 0.8), "CD": (77.7, 0.5), "ABC": (81.4, 0.4),
    "ABD": (80.5, 0.8), "BCD": (79.9, 0.6), "ACD": (82.9, 0.5), "ABCD": (84.3, 0.5),
}


# ------------------------------------------------------------------ Student t
def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = FPMIN if abs(d) < FPMIN else d
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1.0 + aa / c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1.0 + aa / c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _betai(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t, df):
    if df <= 0:
        return float("nan")
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def t_ppf(p, df):
    """Quantile of Student t for p > 0.5, by bisection."""
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 1.0 - 0.5 * t_two_sided_p(mid, df) > p:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------ analyses
def marginal_contrasts(table=None, n=N_DEFAULT):
    table = table or TABLE10
    rows = []
    for x, y in PAIRS:
        m_xy, s_xy = table[x + y]
        m_x, s_x = table[x]
        m_y, s_y = table[y]
        m_0, s_0 = table["base"]
        g = m_xy - m_x - m_y + m_0
        v = [s_xy ** 2, s_x ** 2, s_y ** 2, s_0 ** 2]
        se = math.sqrt(sum(v) / n)
        df = (sum(v) ** 2) / sum(vi ** 2 / (n - 1) for vi in v)
        t = g / se
        p = t_two_sided_p(t, df)
        half = t_ppf(0.975, df) * se
        rows.append({"X": x, "Y": y, "g": g, "se": se, "df": df, "p": p,
                     "lo": g - half, "hi": g + half})
    return rows


def paired_contrasts(csv_path):
    """Read config,seed,value rows and compute per-seed contrasts."""
    vals = {}
    with open(csv_path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            vals.setdefault(row["config"], {})[int(row["seed"])] = float(row["value"])
    seeds = sorted(set.intersection(*[set(v) for v in vals.values()]))
    rows = []
    for x, y in PAIRS:
        g = [vals[x + y][s] - vals[x][s] - vals[y][s] + vals["base"][s] for s in seeds]
        n = len(g)
        mean = sum(g) / n
        var = sum((v - mean) ** 2 for v in g) / (n - 1)
        se = math.sqrt(var / n)
        df = n - 1
        t = mean / se if se > 0 else 0.0
        p = t_two_sided_p(t, df)
        half = t_ppf(0.975, df) * se
        rows.append({"X": x, "Y": y, "g": mean, "se": se, "df": df, "p": p,
                     "lo": mean - half, "hi": mean + half})
    return rows


def holm(rows):
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * rows[i]["p"]))
        rows[i]["holm"] = running
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="marginal", choices=["marginal", "paired"])
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", default="runs/interaction_table13.json")
    a = ap.parse_args()

    if a.mode == "paired":
        if not a.csv:
            raise SystemExit("--mode paired needs --csv with config,seed,value rows")
        rows = paired_contrasts(a.csv)
    else:
        rows = marginal_contrasts()
    rows = holm(rows)

    hdr = f"{'X':<3}{'Y':<3}{'g':>7}{'SE':>7}{'df':>6}{'p':>8}{'lo':>8}{'hi':>8}{'holm':>8}"
    print(hdr)
    for r in rows:
        print(f"{r['X']:<3}{r['Y']:<3}{r['g']:>7.2f}{r['se']:>7.3f}{r['df']:>6.1f}"
              f"{r['p']:>8.4f}{r['lo']:>8.2f}{r['hi']:>8.2f}{r['holm']:>8.3f}")

    out_dir = os.path.dirname(a.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"mode": a.mode, "rows": rows}, fh, indent=2)
    print(f"\nwritten to {a.out}")

    if a.mode == "marginal":
        print("\nnote: marginal mode assumes independent runs and is conservative; "
              "use --mode paired with the per-seed log for the narrower interval.")


if __name__ == "__main__":
    main()
