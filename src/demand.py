import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/template.rou.xml"


DEPARTURE_WINDOW = 3600.0
STRATUM_SECONDS = 300.0
DEPARTURE_JITTER_SECONDS = 20.0


def route_signature(vehicle, named_routes):
    route = vehicle.find("route")
    if route is not None:
        edges = route.get("edges")
        if not edges:
            raise ValueError(
                f"Vehicle {vehicle.get('id')} contains route without edges"
            )
        return " ".join(edges.split())
    route_id = vehicle.get("route")
    if route_id:
        if route_id not in named_routes:
            raise ValueError(f"Unknown referenced route id: {route_id}")
        return named_routes[route_id]
    raise ValueError(
        f"Vehicle {vehicle.get('id')} has neither a nested route nor route reference"
    )


def load_templates():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    source_root = ET.parse(SOURCE).getroot()
    if source_root.tag != "routes":
        raise ValueError("Expected XML root <routes>")

    unsupported = Counter(
        ch.tag
        for ch in source_root
        if ch.tag
        in {"flow", "person", "personFlow", "trip", "container", "containerFlow"}
    )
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

    allowed_definitions = {
        "vType",
        "vTypeDistribution",
        "route",
        "routeDistribution",
        "param",
    }
    bad_definitions = [
        ch.tag for ch in source_root if ch.tag not in allowed_definitions | {"vehicle"}
    ]
    if bad_definitions:
        raise ValueError(
            f"Unsupported top-level definitions: {sorted(set(bad_definitions))}"
        )
    definitions = [deepcopy(ch) for ch in source_root if ch.tag != "vehicle"]
    return source_root.attrib, definitions, strata, len(vehicles), source_ods


def create_one(split, seed, root_attrs, definitions, strata):
    rng = random.Random(seed)
    produced = []
    ods = Counter()

    for bucket in sorted(strata):
        templates = strata[bucket]
        left = bucket * STRATUM_SECONDS
        right = min((bucket + 1) * STRATUM_SECONDS, DEPARTURE_WINDOW)
        for _ in range(len(templates)):
            base_vehicle, base_depart, route = rng.choice(templates)
            duplicate = deepcopy(base_vehicle)
            depart = max(
                left,
                min(
                    right - 0.001,
                    base_depart
                    + rng.uniform(-DEPARTURE_JITTER_SECONDS, DEPARTURE_JITTER_SECONDS),
                ),
            )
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
