
from pathlib import Path
from collections import defaultdict
import csv

ROOT = Path(__file__).resolve().parents[1]

MOVEMENTS = (
    ROOT / "03_SUMO_Network"
    / "validation" / "tls_lane_movements.csv"
)

QUEUES = (
    ROOT / "04_Experiments"
    / "corridor_queue_profile"
    / "lane_queue_summary.csv"
)

OUTPUT = (
    ROOT / "04_Experiments"
    / "corridor_queue_profile"
    / "boundary_queue_summary.csv"
)

def read_csv(path):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

movements = read_csv(MOVEMENTS)
queue_rows = read_csv(QUEUES)

# Group all input/output lanes for each physical location.
incoming = defaultdict(set)
outgoing = defaultdict(set)

# Record which TLS produces and receives each lane.
producers = defaultdict(lambda: defaultdict(set))
consumers = defaultdict(lambda: defaultdict(set))

for row in movements:
    group = row["junction"]
    tls = row["tls_id"]
    lane_in = row["incoming_lane"]
    lane_out = row["outgoing_lane"]

    incoming[group].add(lane_in)
    outgoing[group].add(lane_out)

    consumers[group][lane_in].add(tls)
    producers[group][lane_out].add(tls)

# A lane is classified as an intra-group connector
# only when output of one TLS is input of another.
internal = defaultdict(set)
external = defaultdict(set)

for group in incoming:
    for lane in incoming[group]:
        upstream_tls = producers[group].get(
            lane, set()
        )
        downstream_tls = consumers[group].get(
            lane, set()
        )

        if any(
            a != b
            for a in upstream_tls
            for b in downstream_tls
        ):
            internal[group].add(lane)
        else:
            external[group].add(lane)

print("=" * 76)
print("BOUNDARY / INTERNAL QUEUE ANALYSIS")
print("=" * 76)

for group in sorted(incoming):
    print(
        f"{group}: "
        f"external={len(external[group])}, "
        f"internal={len(internal[group])}"
    )

results = []

for scale in sorted(
    set(float(r["scale"]) for r in queue_rows)
):
    for group in sorted(incoming):
        relevant = [
            row for row in queue_rows
            if float(row["scale"]) == scale
            and row["junction"] == group
        ]

        ext = [
            float(row["mean_halting"])
            for row in relevant
            if row["lane_id"] in external[group]
        ]

        intr = [
            float(row["mean_halting"])
            for row in relevant
            if row["lane_id"] in internal[group]
        ]

        # Means can be summed because lane samples
        # were collected at the same time points.
        # Small differences may arise from CSV rounding.
        ext_mean = sum(ext)
        int_mean = sum(intr)

        record = {
            "scale": scale,
            "junction": group,
            "external_lanes": len(external[group]),
            "internal_lanes": len(internal[group]),
            "external_mean_halt": round(ext_mean, 3),
            "internal_mean_halt": round(int_mean, 3),
            "external_mean_per_lane": round(
                ext_mean / len(external[group]), 3
            ) if external[group] else 0.0,
            "internal_mean_per_lane": round(
                int_mean / len(internal[group]), 3
            ) if internal[group] else 0.0,
        }

        results.append(record)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 76)
print("QUEUE RESULTS")
print("=" * 76)

for r in results:
    print(
        f"Scale={r['scale']:>3g} | "
        f"{r['junction']} | "
        f"external={r['external_mean_halt']:>6.3f} | "
        f"internal={r['internal_mean_halt']:>6.3f} | "
        f"external/lane="
        f"{r['external_mean_per_lane']:.3f}"
    )

print("\nTOP EXTERNAL LANES AT SCALE 4.5")

top = [
    row for row in queue_rows
    if abs(float(row["scale"]) - 4.5) < 1e-8
    and row["lane_id"]
    in external[row["junction"]]
]

top.sort(
    key=lambda x: float(x["mean_halting"]),
    reverse=True
)

for row in top[:10]:
    print(
        row["junction"],
        row["lane_id"],
        "mean=",
        row["mean_halting"],
        "peak=",
        row["peak_halting"]
    )

print("\nSaved:", OUTPUT)
print("BOUNDARY QUEUE ANALYSIS COMPLETED")
