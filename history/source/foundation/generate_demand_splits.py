"""Step 5.18 - reproducible stratified-bootstrap traffic demand splits.

Creates disjoint-seeded *realizations* of the pilot empirical route distribution.
This is NOT independent OD field data or validation of OD realism.
Does not modify the original routes or existing PPO checkpoints.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import csv
import json
import random
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "03_SUMO_Network" / "validation" / "moscow_test_routes.rou.xml"
OUTPUT = ROOT / "03_SUMO_Network" / "demand_splits_v1"

# These are demand-generation seeds, NOT PPO training seeds or SUMO random seeds.
SPLITS = {
    "train": tuple(range(51001, 51009)),
    "validation": tuple(range(62001, 62004)),
    "test": tuple(range(73001, 73006)),
}
DEPARTURE_WINDOW = 3600.0
STRATUM_SECONDS = 300.0
DEPARTURE_JITTER_SECONDS = 20.0
SUGGESTED_SUMO_SCALE = 4.0


def digest(path):
    h = sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def route_signature(vehicle, named_routes):
    route = vehicle.find("route")
    if route is not None:
        edges = route.get("edges")
        if not edges:
            raise ValueError(f"Vehicle {vehicle.get('id')} contains route without edges")
        return " ".join(edges.split())
    route_id = vehicle.get("route")
    if route_id:
        if route_id not in named_routes:
            raise ValueError(f"Unknown referenced route id: {route_id}")
        return named_routes[route_id]
    raise ValueError(f"Vehicle {vehicle.get('id')} has neither a nested route nor route reference")


def load_templates():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    source_root = ET.parse(SOURCE).getroot()
    if source_root.tag != "routes":
        raise ValueError("Expected XML root <routes>")

    unsupported = Counter(ch.tag for ch in source_root if ch.tag in {
        "flow", "person", "personFlow", "trip", "container", "containerFlow"
    })
    if unsupported:
        raise ValueError(
            f"Unsupported demand elements {dict(unsupported)}. "
            "This generator expects explicit <vehicle> entries. "
            "Do not silently transform flows/trips/persons."
        )

    vehicles = [v for v in source_root if v.tag == "vehicle"]
    if not vehicles:
        raise ValueError("No <vehicle> entries found; inspect source route format")

    named_routes = {}
    for ch in source_root:
        if ch.tag == "route" and ch.get("id") and ch.get("edges"):
            named_routes[ch.get("id")] = " ".join(ch.get("edges").split())

    if len({v.get("id") for v in vehicles}) != len(vehicles):
        raise ValueError("Duplicate vehicle IDs in source")

    strata = defaultdict(list)
    source_ods = Counter()
    for vehicle in vehicles:
        raw_time = vehicle.get("depart")
        try:
            dep = float(raw_time)
        except (TypeError, ValueError):
            raise ValueError(
                f"Vehicle {vehicle.get('id')}: depart={raw_time!r} is not numeric; "
                "triggered/begin departures require a different generator"
            ) from None
        if not 0 <= dep < DEPARTURE_WINDOW:
            raise ValueError(
                f"Vehicle {vehicle.get('id')}: depart={dep} outside [0,{DEPARTURE_WINDOW})"
            )
        route = route_signature(vehicle, named_routes)
        edges = route.split()
        if not edges:
            raise ValueError(f"Empty route: {vehicle.get('id')}")
        source_ods[(edges[0], edges[-1])] += 1
        strata[int(dep // STRATUM_SECONDS)].append((vehicle, dep, route))

    # <vType>, named <route>, <routeDistribution>, etc. before vehicle insertions.
    # Fail on unknown top-level elements rather than dropping important definitions.
    allowed_definitions = {"vType", "vTypeDistribution", "route", "routeDistribution", "param"}
    bad_definitions = [ch.tag for ch in source_root if ch.tag not in allowed_definitions | {"vehicle"}]
    if bad_definitions:
        raise ValueError(f"Unsupported top-level definitions: {sorted(set(bad_definitions))}")
    definitions = [deepcopy(ch) for ch in source_root if ch.tag != "vehicle"]
    return source_root.attrib, definitions, strata, len(vehicles), source_ods


def create_one(split, seed, root_attrs, definitions, strata):
    rng = random.Random(seed)
    produced = []
    ods = Counter()
    # Preserve *counts per 5-min window*, resample route templates with replacement.
    # This preserves the pilot's time-dependent demand profile without inventing new paths.
    for bucket in sorted(strata):
        templates = strata[bucket]
        left = bucket * STRATUM_SECONDS
        right = min((bucket + 1) * STRATUM_SECONDS, DEPARTURE_WINDOW)
        for _ in range(len(templates)):
            base_vehicle, base_depart, route = rng.choice(templates)
            duplicate = deepcopy(base_vehicle)
            depart = max(left, min(right - 0.001,
                                   base_depart + rng.uniform(-DEPARTURE_JITTER_SECONDS,
                                                             DEPARTURE_JITTER_SECONDS)))
            duplicate.set("depart", f"{depart:.3f}")
            edges = route.split()
            ods[(edges[0], edges[-1])] += 1
            produced.append((depart, duplicate))

    produced.sort(key=lambda item: item[0])
    root = ET.Element("routes", root_attrs)
    for definition in definitions:
        root.append(deepcopy(definition))
    for idx, (_, vehicle) in enumerate(produced):
        vehicle.set("id", f"{split}_{seed}_veh{idx:05d}")
        root.append(vehicle)
    return root, ods


def main():
    attrs, definitions, strata, n, source_ods = load_templates()
    print("=" * 92)
    print("STEP 5.18 - STRATIFIED DEMAND REALIZATIONS (EMPIRICAL BOOTSTRAP)")
    print("=" * 92)
    print(f"Source vehicles: {n}; unique source OD pairs: {len(source_ods)}")
    print(f"Source vehicle counts per 300 s: {dict(sorted((k, len(v)) for k,v in strata.items()))}")
    print("Method: route-template bootstrap within 300-second strata + ±20s departure jitter")
    print("NOT new independent OD observations. NOT separate field-measured demand data.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = []

    for split, seeds in SPLITS.items():
        folder = OUTPUT / split
        folder.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            tree_root, ods = create_one(split, seed, attrs, definitions, strata)
            out = folder / f"moscow_{split}_demand_seed{seed}.rou.xml"
            ET.ElementTree(tree_root).write(out, encoding="utf-8", xml_declaration=True)
            # Verify the serialized output and sorted insertion times.
            loaded = ET.parse(out).getroot()
            generated = [x for x in loaded if x.tag == "vehicle"]
            times = [float(x.get("depart")) for x in generated]
            assert len(generated) == n
            assert times == sorted(times)
            assert len({x.get("id") for x in generated}) == n
            assert all(0 <= x < DEPARTURE_WINDOW for x in times)
            rel = out.relative_to(ROOT)
            manifest.append({
                "split": split, "demand_seed": seed,
                "route_file": str(rel).replace("\\", "/"),
                "vehicles_before_scale": n,
                "expected_vehicles_at_scale4": n * 4,
                "unique_od_pairs": len(ods),
                "sha256": digest(out),
            })
            print(f"{split:<10} seed={seed} vehicles={n:>4} "
                  f"unique_OD={len(ods):>3} sha256={digest(out)[:12]}...")

    with (OUTPUT / "demand_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)

    metadata = {
        "version": "pilot-bootstrap-v1",
        "source_route": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": digest(SOURCE),
        "method": "stratified bootstrap of full vehicle/route templates with replacement",
        "stratum_seconds": STRATUM_SECONDS,
        "departure_jitter_seconds": DEPARTURE_JITTER_SECONDS,
        "vehicles_before_scale": n,
        "scale_for_future_sumo_runs": SUGGESTED_SUMO_SCALE,
        "scope": "within-original-OD-distribution synthetic demand variability; not independent OD source",
        "train_seed_values": SPLITS["train"],
        "validation_seed_values": SPLITS["validation"],
        "test_seed_values": SPLITS["test"],
        "caution": "Do not select model/beta using test simulations. Keep SUMO simulator seed separate from demand seed.",
    }
    (OUTPUT / "demand_generation_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nFiles: {len(manifest)} total "
          f"({len(SPLITS['train'])} train, {len(SPLITS['validation'])} validation, "
          f"{len(SPLITS['test'])} test)")
    print("Manifest:", OUTPUT / "demand_manifest.csv")
    print("Metadata:", OUTPUT / "demand_generation_metadata.json")
    print("STEP 5.18 DEMAND GENERATION COMPLETED")


if __name__ == "__main__":
    main()
