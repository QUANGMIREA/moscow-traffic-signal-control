
from pathlib import Path
from collections import defaultdict
import csv
import gzip
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]

NETWORK = (
    ROOT / "2026-10-28-02-48-30"
    / "osm.net.xml.gz"
)

OUTPUT = (
    ROOT / "04_Experiments"
    / "multi_agent_design"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

AGENTS = {
    "A1": (
        "J2",
        "cluster_280136385_2845467963_392574209",
    ),
    "A2": ("J3", "267758239"),
    "A3": ("J3", "267758240"),
    "A4": ("J4", "410985382"),
}


def classify_state(state):
    has_green = any(c in "Gg" for c in state)
    has_yellow = any(c in "Yy" for c in state)

    if has_green and has_yellow:
        return "MIXED_GREEN_YELLOW"

    if has_green:
        return "GREEN_PRESENT"

    if has_yellow:
        return "YELLOW_ONLY"

    if all(c in "rR" for c in state):
        return "ALL_RED"

    return "OTHER"


with gzip.open(NETWORK, "rb") as file:
    root = ET.parse(file).getroot()

programs = defaultdict(list)

for logic in root.findall("tlLogic"):
    programs[logic.get("id")].append(logic)

phase_rows = []
summary_rows = []

print("=" * 100)
print("MULTI-AGENT TLS PHASE AUDIT")
print("=" * 100)

for agent, (junction, tls_id) in AGENTS.items():
    available = programs.get(tls_id, [])

    if not available:
        raise RuntimeError(
            f"No tlLogic for {agent}: {tls_id}"
        )

    print(f"\n{agent} | {junction} | {tls_id}")

    for logic in available:
        program_id = logic.get("programID", "")
        program_type = logic.get("type", "")

        phases = list(logic.findall("phase"))

        kinds = []
        phase_states = []

        print(
            f"  Program={program_id} "
            f"| type={program_type} "
            f"| phases={len(phases)}"
        )

        for index, phase in enumerate(phases):
            state = phase.get("state", "")
            kind = classify_state(state)
            kinds.append(kind)
            phase_states.append(state)

            duration = phase.get("duration", "")
            min_dur = phase.get("minDur", "")
            max_dur = phase.get("maxDur", "")
            next_phase = phase.get("next", "")

            print(
                f"    phase={index:<2} "
                f"state={state:<16} "
                f"class={kind:<20} "
                f"dur={duration:<6} "
                f"min={min_dur:<6} "
                f"max={max_dur:<6} "
                f"next={next_phase}"
            )

            phase_rows.append({
                "agent": agent,
                "junction": junction,
                "tls_id": tls_id,
                "program_id": program_id,
                "program_type": program_type,
                "phase_index": index,
                "state": state,
                "classification": kind,
                "duration": duration,
                "minDur": min_dur,
                "maxDur": max_dur,
                "next": next_phase,
            })

        summary_rows.append({
            "agent": agent,
            "junction": junction,
            "tls_id": tls_id,
            "program_id": program_id,
            "program_type": program_type,
            "phase_count": len(phases),
            "green_present": kinds.count(
                "GREEN_PRESENT"
            ),
            "yellow_only": kinds.count(
                "YELLOW_ONLY"
            ),
            "mixed_green_yellow": kinds.count(
                "MIXED_GREEN_YELLOW"
            ),
            "all_red": kinds.count("ALL_RED"),
            "explicit_next": sum(
                bool(p.get("next"))
                for p in phases
            ),
        })


def save_csv(filename, rows):
    path = OUTPUT / filename

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


print("\n" + "=" * 100)
print("PROGRAM SUMMARY")
print("=" * 100)

for row in summary_rows:
    print(
        f"{row['agent']} | "
        f"program={row['program_id']} | "
        f"phases={row['phase_count']} | "
        f"green={row['green_present']} | "
        f"yellow={row['yellow_only']} | "
        f"mixed={row['mixed_green_yellow']} | "
        f"all_red={row['all_red']} | "
        f"explicit_next={row['explicit_next']}"
    )

save_csv(
    "tls_phase_inventory.csv",
    phase_rows,
)

save_csv(
    "tls_program_summary.csv",
    summary_rows,
)

print("\nMULTI-AGENT PHASE AUDIT COMPLETED")
