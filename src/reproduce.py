"""Replay the published design with archived weights or independently trained models."""

import argparse
import csv
import hashlib
import re
import tempfile
from pathlib import Path

from records import ROOT, need, read, rel, sha
from verify_results import read_csv

CONFIG = ROOT / "config/controllers.json"
METHODS = read(CONFIG)
PILOT = {"A": "PPO-QN", "B": "ABS-0.05", "C": "SP-OCC", "D": "SP-QUEUE"}
ALIASES = {
    "A": "PPO-QN",
    "B": "SIGNED-0.30",
    "S3-Q": "PPO-Q",
    "S3-QN": "PPO-QN",
    "penalty": "lambda_0.05",
}
COUNTS = {
    "calibration": 360,
    "training": 900,
    "development": 2040,
    "evaluation": 4540,
    "diagnostics": 150,
    "benchmark": 360,
    "replay": 3,
    "masks": 90,
    "tuning": 60,
    "switching": 2100,
}
WEIGHTS = {
    (r["method"], int(r["seed"]), int(r["transition"])): r
    for r in read_csv(ROOT / "weights/manifest.csv")
}
ROUTES = {int(p.name[:5]): p for p in (ROOT / "data").glob("*/*.rou.xml")}
VERSION = hashlib.sha256(
    "".join(sha(p) for p in sorted((ROOT / "src").glob("*.py")) + [CONFIG]).encode()
).hexdigest()


def series(stage):
    folder = ROOT / "results"
    if stage in ("benchmark", "diagnostics"):
        filename = "timing_runs" if stage == "benchmark" else "phase_behavior_summary"
        cases = {}
        for row in read_csv(folder / "diagnostics" / f"{filename}.csv"):
            label = row["method"]
            demand, scale, rep = map(
                int, re.search(r"_d(\d+)_x(\d+)_r(\d+)", row["case"]).groups()
            )
            cases[row["case"]] = dict(
                method=label,
                seed=0 if label.endswith(("FT", "MP")) else 11,
                demand=demand,
                scale=scale,
                replicate=rep,
            )
        return list(cases.values())
    if stage == "replay":
        return [
            dict(method=m, seed=0 if m == "MP" else 11, demand=96001, scale=4)
            for m in ("A", "MP", "S7-QN")
        ]
    if stage in ("masks", "tuning"):
        return read_csv(
            folder
            / "switching"
            / ("switching_audit.csv" if stage == "masks" else "tuning_results.csv")
        )
    rows = read_csv(folder / stage / "all_runs.csv")
    if stage == "training":
        rows.extend(read_csv(folder / stage / "checkpoint_runs.csv"))
    return rows


def jobs(stage):
    unique = {}
    for row in series(stage):
        label = row.get("method", row.get("arm"))
        method = (PILOT if stage == "calibration" else ALIASES).get(label, label)
        if stage == "masks":
            method = "PPO-QN"
        conf = METHODS[method].copy()
        if stage == "masks":
            conf["min_green"] = int(label.split("min")[-1])
        seed, demand, scale = [int(row[k]) for k in ("seed", "demand", "scale")]
        mark = (
            int(row.get("checkpoint_transition") or conf["training_transitions"])
            if seed
            else 0
        )
        if seed:
            need(
                (method, seed, mark) in WEIGHTS, f"Missing model {method} {seed} {mark}"
            )
        need(demand in ROUTES, "Missing route")
        key = (
            method,
            seed,
            mark,
            demand,
            scale,
            conf.get("min_green", 10),
            row.get("replicate", 0),
        )
        unique.setdefault(key, (conf, row))
    need(len(unique) == COUNTS[stage], f"{stage}: found {len(unique)} cases")
    return unique


def artifact(path):
    return {"path": rel(path), "sha256": sha(path)}


def checkpoint(method, seed, mark, trained):
    if not seed:
        return None
    if trained:
        folder = ROOT / "runs" / method / str(seed) / "train"
        info = read(folder / "model.json")
        need(
            info["configuration"] == METHODS[method] and info["seed"] == seed,
            "Training configuration mismatch",
        )
        item = next(v for v in info["checkpoints"] if v["transition"] == mark)
        path = folder / item["file"]
    else:
        item = WEIGHTS[method, seed, mark]
        path = ROOT / item["file"]
    need(sha(path) == item["sha256"], "Checkpoint drift")
    return artifact(path)


def train_all():
    from experiment import train

    for method, seed in sorted({(m, s) for m, s, _ in WEIGHTS}):
        folder = ROOT / "runs" / method / str(seed) / "train"
        conf = METHODS[method]
        if not folder.exists():
            folder.parent.mkdir(parents=True, exist_ok=True)
            scratch = Path(tempfile.mkdtemp(dir=folder.parent))
            train(dict(configuration=conf, seed=seed, plan_sha=VERSION), scratch)
            scratch.rename(folder)
        checkpoint(method, seed, conf["training_transitions"], True)


def execute(stage, entries, trained, limit):
    from experiment import evaluate

    parent = ROOT / "runs" / ("retrained" if trained else "published") / stage
    parent.mkdir(parents=True, exist_ok=True)
    results = []
    for key, (conf, row) in list(entries.items())[:limit]:
        method, seed, mark, demand, scale, minimum, rep = key
        folder = parent / "_".join(map(str, key))
        case = dict(
            configuration=conf,
            seed=seed,
            route=artifact(ROUTES[demand]),
            checkpoint=checkpoint(method, seed, mark, trained),
            demand=demand,
            scale=scale,
        )
        if not folder.exists():
            scratch = Path(tempfile.mkdtemp(dir=parent))
            evaluate(
                dict(
                    case=case,
                    plan_sha=VERSION,
                    published=not trained,
                    benchmark=stage == "benchmark",
                ),
                scratch,
            )
            scratch.rename(folder)
        result = read(folder / "result.json")
        need(
            result["case"] == case
            and result["plan_sha"] == VERSION
            and result["tripinfo_sha"] == sha(folder / "tripinfo.xml"),
            f"Stale output {folder}",
        )
        values = {
            k: result[k]
            for k in (
                "lower_bound_s",
                "arrived",
                "unfinished",
                "teleports",
                "mean_normalized_queue",
                "cohort_completion_pct",
            )
        }
        if "lower_bound_s" in row:
            values["difference_s"] = result["lower_bound_s"] - float(
                row["lower_bound_s"]
            )
        results.append(
            dict(
                method=method,
                seed=seed,
                transition=mark,
                demand=demand,
                scale=scale,
                min_green=minimum,
                replicate=rep,
                **values,
            )
        )
        print(stage, len(results), folder.name, values, flush=True)
    name = (
        "summary.csv" if len(results) == len(entries) else f"sample_{len(results)}.csv"
    )
    with (parent / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plan", "train", "all", *COUNTS])
    parser.add_argument(
        "--trained", action="store_true", help="Use local training outputs"
    )
    parser.add_argument(
        "--limit", type=int, help="First N scenarios per selected stage"
    )
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.stage == "train"):
        parser.error("Use a positive limit for evaluation only")
    if args.stage == "plan":
        for stage in COUNTS:
            print(stage, len(jobs(stage)))
        print("models", len(set((m, s) for m, s, _ in WEIGHTS)))
        return
    import torch

    torch.set_num_threads(1)
    if args.stage == "train":
        train_all()
        return
    for stage in COUNTS if args.stage == "all" else [args.stage]:
        execute(stage, jobs(stage), args.trained, args.limit)


if __name__ == "__main__":
    main()
