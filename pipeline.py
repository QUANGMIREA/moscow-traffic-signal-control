"""Rebuild inputs, check historical evidence and launch the corrected protocol."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
H = ROOT / "history"
R = H / "records"
D = ROOT / "data"
NETWORK = "2026-10-28-02-48-30"
BASE = "04_Experiments/multi_agent_design"
PY = sys.executable
sys.path.insert(0, str(ROOT / "src"))


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def call(cwd, *args):
    print(">", *args, flush=True)
    subprocess.run(args, cwd=cwd, check=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    import numpy as np

    manifest = rows(H / "manifest.csv")
    for item in manifest:
        p = ROOT / item["file"]
        check(sha(p) == item["sha256"], p)
        if p.suffix == ".py":
            compile(p.read_bytes(), str(p), "exec")
        elif p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as a:
                check(a.files and all(np.isfinite(a[k]).all() for k in a.files), p)
    print("Historical files verified:", len(manifest))
    checks = {
        31: "baseline_test_10_runs",
        32: "run_audit",
        33: "summary/training_all_episodes",
        34: "comparison",
        35: "summary/all_runs",
        36: "summary/all_runs",
        37: "summary/all_runs",
        38: "paired_focus_edges_300s_differences",
        39: "summary/all_runs",
        40: "summary/all_runs",
        41: "summary/checkpoint_runs",
        42: "summary/all_runs",
        43: "summary/factorial_dev_runs",
        44: "summary/all_runs",
        45: "summary/case_diagnostics",
        46: "summary/timing_runs",
        47: "pilot_results",
    }
    for n, table in checks.items():
        path = R / f"step_5_{n}" / (table + ".csv")
        data = rows(path)
        check(data and all(None not in row for row in data), path)
        print(f"5.{n} {table}: {len(data)} rows")
    audit = json.loads(
        (R / "step_5_32/audit_report.json").read_text(encoding="utf-8-sig")
    )
    for name, key in [
        ("external_test", "heldout_runs"),
        ("development", "development_runs"),
    ]:
        check(len(list((R / name / "runs").rglob("*.json"))) == audit[key], key)
    catalog = {r["original_sha256"]: ROOT / r["file"] for r in manifest}
    for model in rows(R / "step_5_32/checkpoint_audit.csv"):
        check(catalog[model["checkpoint_sha256"]].suffix == ".npz", model["job_id"])
    archived = rows(R / "step_5_32/run_audit.csv")
    check(len(archived) == 150, "5.32 scenario count")
    for record in archived:
        fleet = 4 * len(xml(catalog[record["route_sha256"]]).findall("vehicle"))
        trips = xml(catalog[record["tripinfo_sha256"]]).findall("tripinfo")
        arrived = sum(float(t.get("arrival")) >= 0 for t in trips)
        check(
            arrived == int(record["arrived"])
            and fleet - arrived == int(record["unfinished"]),
            record["run_id"],
        )
    print("5.32: 150 TripInfo arrival and noncompletion counts verified")
    legacy = rows(R / "step_5_42/summary/reward_components.csv")
    check(
        len(legacy) == 1800
        and all(float(x["прокси_переполнения"]) == 0 for x in legacy),
        "5.42 legacy values changed",
    )
    groups = {}
    for x in rows(R / "step_5_44/summary/all_runs.csv"):
        if x["scale"] != "4":
            continue
        key = (x["seed"], x["demand"], x["scale"])
        groups.setdefault(x["method"], {})[key] = tuple(
            x[k]
            for k in (
                "departed",
                "arrived",
                "teleports",
                "remaining",
                "cohort_completed",
                "cohort_completion_pct",
                "all_completion_pct",
                "unfinished",
                "uninserted",
                "eligible",
                "lower_bound_s",
                "waiting_s_IF_ELIGIBLE",
                "travel_s_IF_ELIGIBLE",
                "timeloss_s_IF_ELIGIBLE",
                "arrived_3600",
                "mean_normalized_queue",
            )
        )
    for a, b in [
        ("A", "SP_b0.00_l0.10"),
        ("A", "SP_b0.00_l0.30"),
        ("B", "ABS-SP_b0.05_l0.10"),
    ]:
        check(len(groups[a]) == 100 and groups[a] == groups[b], (a, b))
    print(
        "Legacy anomaly confirmed: 1800 zero proxies and three identical sets of 100 pairs"
    )
    call(ROOT, PY, "historical_replay.py", "plan")
    call(ROOT, PY, "src/verify_results.py")
    call(ROOT, PY, "src/reproduce.py", "plan")


def xml(p):
    with gzip.open(p) if p.suffix == ".gz" else p.open("rb") as f:
        return ET.parse(f).getroot()


def tree(e):
    return (
        e.tag,
        sorted(e.attrib.items()),
        (e.text or "").strip(),
        [tree(c) for c in e],
    )


def rebuild(work):
    import demand

    src = H / "network"
    home = Path(os.environ["SUMO_HOME"])
    check(
        "1.28.0" in subprocess.check_output(["netconvert", "--version"], text=True),
        "Use SUMO 1.28.0",
    )
    net = work / "osm.net.xml.gz"
    call(
        work,
        "netconvert",
        "-c",
        src / "moscow.netccfg",
        "--type-files",
        home / "data/typemap/osmNetconvert.typ.xml",
        "--osm-files",
        src / "moscow.osm.xml.gz",
        "-o",
        net,
    )
    check(tree(xml(net)) == tree(xml(D / "moscow.net.xml.gz")), "Network XML differs")
    args = shlex.split((src / "trip_generation.txt").read_text())[2:]
    call(work, PY, home / "tools/randomTrips.py", *args)
    trips = work / "osm.passenger.trips.xml"
    check(
        tree(xml(trips)) == tree(xml(src / "passenger.trips.xml")), "Trip XML differs"
    )
    routes = work / "template.rou.xml"
    call(work, "duarouter", "-n", net, "-r", trips, "-o", routes, "--ignore-errors")
    check(tree(xml(routes)) == tree(xml(D / "template.rou.xml")), "Route XML differs")
    demand.SOURCE = routes
    attrs, defs, strata, n, _ = demand.load_templates()
    check(n == 328, n)
    targets = [
        *D.glob("*/*.rou.xml"),
        *(H / "inputs/demand_splits_v1").glob("*/*.rou.xml"),
    ]
    check(len(targets) == 82, len(targets))
    for p in targets:
        expected = xml(p)
        prefix, seed, _ = expected.find("vehicle").get("id").rsplit("_", 2)
        generated, _ = demand.create_one(prefix, int(seed), attrs, defs, strata)
        check(tree(generated) == tree(expected), p)
        out = work / p.parent.name / p.name
        out.parent.mkdir(exist_ok=True)
        ET.ElementTree(generated).write(out, encoding="utf-8", xml_declaration=True)
    print("Network, trips, 328 routes and 82 demand files match")


def prepare(work, records=False):
    for item in rows(H / "manifest.csv"):
        rel = item["original"]
        pilot = item["kind"] == "simulation" and (
            records or rel.startswith("04_Experiments/pilot_v1/")
        )
        if (
            not pilot
            and item["kind"] not in ("input", "source")
            and not (
                item["kind"] == "record"
                and (
                    records
                    or rel.startswith(
                        (
                            BASE + "/pressure_audit/",
                            BASE + "/multi_tls_smoke.add.xml",
                            "04_Experiments/tls_control_smoke_test/",
                        )
                    )
                )
            )
        ):
            continue
        target = work / rel
        check(target.resolve().is_relative_to(work.resolve()), rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        if pilot:
            target.write_bytes(gzip.decompress((ROOT / item["file"]).read_bytes()))
        else:
            shutil.copyfile(ROOT / item["file"], target)
    (work / NETWORK).mkdir()
    shutil.copyfile(D / "moscow.net.xml.gz", work / NETWORK / "osm.net.xml.gz")
    print("Restored historical layout:", work, flush=True)


def smoke(work):
    prepare(work)
    for name in (
        "analyze_pilot",
        "analyze_pilot_demand",
        "test_single_tls_env",
        "test_multi_tls_parallel_env",
        "test_action_masks",
        "test_maskable_shared_ppo",
        "test_baseline_controllers",
        "test_common_observation_layout",
        "test_v2_offline_integration",
    ):
        call(work, PY, "tests/" + name + ".py")
    call(
        work,
        PY,
        "-c",
        "import sys; sys.path.insert(0,'tests'); import step_5_47_occupancy_audit as a; a.OUT.mkdir(parents=True,exist_ok=True); print(a.unit()); print(a.controlled_probe())",
    )
    probe = rows(
        work / BASE / "v5_occupancy_correction_v1/raw_occupancy_validation.csv"
    )
    check(
        probe == rows(R / "step_5_47/raw_occupancy_validation.csv"),
        "Lane API probe differs",
    )
    print("5.47 Lane API and unit tests passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "verify",
            "network",
            "prepare",
            "smoke",
            "check",
            "sample",
            "full",
            "retrain",
            "complete",
        ],
    )
    a = parser.parse_args().stage
    if a in ("verify", "check", "sample", "full", "retrain", "complete"):
        verify()
    if a == "verify":
        return
    root = ROOT / "runs"
    root.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="audit_", dir=root))
    print("Output:", work, flush=True)
    if a == "prepare":
        prepare(work, True)
        return
    if a != "smoke":
        rebuild(work)
    if a == "network":
        return
    smoke(work)
    if a in ("sample", "full", "retrain", "complete"):
        if a == "complete":
            call(ROOT, PY, "historical_replay.py", "all")
        if a == "retrain":
            call(ROOT, PY, "src/reproduce.py", "train")
        extra = {
            "sample": ["--limit", "1"],
            "full": [],
            "complete": [],
            "retrain": ["--trained"],
        }[a]
        call(ROOT, PY, "src/reproduce.py", "all", *extra)


if __name__ == "__main__":
    main()
