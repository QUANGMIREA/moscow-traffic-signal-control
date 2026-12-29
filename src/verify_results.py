import csv
import math
from collections import defaultdict
from statistics import mean

import numpy as np

from records import ROOT, expand, need, sha


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def holm(values):
    adjusted = [0.0] * len(values)
    last = 0.0
    for rank, i in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        last = max(last, min(1.0, (len(values) - rank) * values[i]))
        adjusted[i] = last
    return adjusted


def check_results(study, seed):
    folder = ROOT / "results" / study
    records = read_csv(folder / "all_runs.csv")
    switching = study == "switching"
    expected = 2100 if switching else 4740
    groups = defaultdict(list)
    for row in records:
        groups[row["method"], int(row["demand"]), int(row["scale"])].append(row)
    need(len(records) == expected, "Unexpected number of rows")
    need(
        len({r.get("canonical_run", r.get("tripinfo_sha")) for r in records}) == 4540
        if not switching
        else len({(r["method"], r["seed"], r["demand"], r["scale"]) for r in records})
        == 2100,
        "Grid mismatch",
    )
    draws = np.random.default_rng(seed).integers(0, 20, size=(20000, 20))
    families = defaultdict(list)
    for row in read_csv(folder / "paired_statistics.csv"):
        metric = row.get("metric", "lower_bound_s")
        scale = int(row.get("scale", 0 if row.get("family") == "main" else 4))
        scales = [scale] if scale else range(2, 7)
        start = 97001 if switching else 96001

        def value(method, demand):
            return mean(
                mean(float(item[metric]) for item in groups[method, demand, x])
                for x in scales
            )

        diff = np.array(
            [
                value(row["method"], d) - value(row["reference"], d)
                for d in range(start, start + 20)
            ]
        )
        lo, hi = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
        wins = int((diff < -1e-10).sum())
        losses = int((diff > 1e-10).sum())
        n = wins + losses
        p = min(
            1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
        )
        suffix = "" if switching else "_s"
        for key, actual in [
            ("mean_difference" + suffix, diff.mean()),
            ("CI95_low" + suffix, lo),
            ("CI95_high" + suffix, hi),
            ("p_raw" if switching else "p_sign", p),
        ]:
            need(
                math.isclose(actual, float(row[key]), abs_tol=1e-9),
                f"{study} {row['method']} {metric} {key}",
            )
        families[row.get("family"), metric if switching else None, scale].append(
            (p, float(row["p_holm"]))
        )
    count = sum(map(len, families.values()))
    need(count == (588 if switching else 18), "Incomplete comparison grid")
    for group in families.values():
        np.testing.assert_allclose(
            holm([v[0] for v in group]), [v[1] for v in group], atol=1e-12, rtol=0
        )
    print(f"{study}: {len(records)} rows, {count} paired contrasts verified")


if __name__ == "__main__":
    for line in (ROOT / "checksums.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        need(sha(ROOT / name) == digest, name)
    for path in (ROOT / "data").glob("*/*.rou.xml"):
        expand(path, 4)
    check_results("evaluation", 20261211)
    check_results("switching", 20261253)
