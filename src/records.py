import csv
import gzip
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
LB = "lower_bound_s"
HORIZON = 4200


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def write(p, x):
    with Path(p).open("x", encoding="utf-8") as f:
        json.dump(x, f, indent=2, ensure_ascii=False, allow_nan=False)


def expand(path, scale):
    root = ET.parse(path).getroot()
    need(root.tag == "routes", "Wrong route root")
    scheduled = {}
    source = []
    for e in root:
        need(
            e.tag
            in ("vType", "vTypeDistribution", "route", "routeDistribution", "vehicle"),
            "Unsupported demand tag: " + e.tag,
        )
        if e.tag != "vehicle":
            continue
        v = e.attrib["id"]
        t = float(e.attrib["depart"])
        need(
            "." not in v and 0 <= t < 3600 and v not in scheduled,
            "Invalid source vehicle",
        )
        source.append(t)
        for i in range(scale):
            scheduled[v if i == 0 else f"{v}.{i}"] = t
    cohort = {v: t for v, t in scheduled.items() if 300 <= t < 3600}
    need(
        len(source) == 328
        and source == sorted(source)
        and len(scheduled) == 328 * scale
        and len(cohort) == 300 * scale,
        "Scaled universe mismatch",
    )
    return {
        "path": Path(path),
        "sha256": sha(path),
        "scheduled": scheduled,
        "cohort": cohort,
    }


def metrics(records, route, counts):
    scheduled, cohort = route["scheduled"], route["cohort"]
    n = len(scheduled)
    nc = len(cohort)
    need(
        set(records) <= set(scheduled),
        "Unrecognized TripInfo vehicle ID; inspect SUMO scaling",
    )
    need(
        counts["arrived"] == len(records)
        and 0 <= counts["arrived"] <= counts["departed"] <= n
        and counts["remaining"] >= 0
        and counts["teleports"] >= 0,
        "Traffic counters mismatch",
    )
    for v, r in records.items():
        need(
            abs(scheduled[v] - (r["depart"] - r["departDelay"])) <= 0.035
            and r["arrival"] >= scheduled[v] - 0.035,
            "Planned departure mismatch: " + v,
        )
    arrived = [records[v] for v in cohort if v in records]
    eligible = (
        len(arrived) == nc
        and counts["arrived"] == counts["departed"] == n
        and counts["remaining"] == counts["teleports"] == 0
    )
    return {
        "fleet": n,
        "cohort_size": nc,
        "cohort_completed": len(arrived),
        "cohort_completion_pct": 100 * len(arrived) / nc,
        "all_completion_pct": 100 * len(records) / n,
        "unfinished": n - len(records),
        "uninserted": n - counts["departed"],
        "eligible": eligible,
        LB: mean(
            (records[v]["arrival"] if v in records else HORIZON) - t
            for v, t in cohort.items()
        ),
        "waiting_s_IF_ELIGIBLE": mean(r["waitingTime"] for r in arrived)
        if eligible
        else None,
        "travel_s_IF_ELIGIBLE": mean(r["duration"] for r in arrived)
        if eligible
        else None,
        "timeloss_s_IF_ELIGIBLE": mean(r["timeLoss"] for r in arrived)
        if eligible
        else None,
    }


def parse_tripinfo(path):
    need(path.is_file(), f"Missing tripinfo: {path}")
    rows = {}
    for _, e in ET.iterparse(path, events=("end",)):
        if e.tag != "tripinfo":
            continue
        vid = e.get("id")
        need(bool(vid) and vid not in rows, "Duplicate/empty TripInfo ID")
        fields = (
            "arrival",
            "depart",
            "departDelay",
            "duration",
            "waitingTime",
            "timeLoss",
        )
        r = {k: float(e.attrib[k]) for k in fields}
        need(
            all(math.isfinite(x) for x in r.values()),
            f"Invalid TripInfo numbers: {vid}",
        )
        need(
            0 <= r["arrival"] <= HORIZON + 0.01
            and r["duration"] >= 0
            and r["waitingTime"] >= 0
            and r["departDelay"] >= 0,
            f"Invalid TripInfo times: {vid}",
        )
        rows[vid] = r
        e.clear()
    return rows


def csv_write(path, rows, columns=None):
    rows = iter(rows)
    first = next(rows, None)
    if first is None and columns is None:
        raise RuntimeError(f"No rows for {path}")
    opener = gzip.open if path.suffix == ".gz" else Path.open
    mode = "xt" if path.suffix == ".gz" else "x"
    with opener(path, mode, encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns or list(first))
        writer.writeheader()
        if first is not None:
            writer.writerow(first)
            writer.writerows(rows)


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def checked_path(item):
    path = ROOT / item["path"]
    need(sha(path) == item["sha256"], "Input checksum mismatch")
    return path
