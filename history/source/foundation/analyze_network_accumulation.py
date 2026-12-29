
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]

BASE = (
    ROOT / "04_Experiments"
    / "demand_calibration"
)

SCALES = [1, 2, 4, 4.5, 5, 5.5, 6, 8, 12]

print("=" * 74)
print("MOSCOW NETWORK ACCUMULATION")
print("=" * 74)

print(
    f"{'Scale':<8}"
    f"{'Peak running':>15}"
    f"{'Peak halting':>15}"
    f"{'Peak waiting':>15}"
    f"{'Running @3600':>16}"
)

for scale in SCALES:
    summary = (
        BASE / f"scale_{scale}" / "summary.xml"
    )

    if not summary.exists():
        print(f"{scale:<8} Not available")
        continue

    steps = ET.parse(summary).getroot().findall("step")

    # Examine the demand period separately
    demand_steps = [
        s for s in steps
        if float(s.get("time", "-1")) <= 3600
    ]

    if not demand_steps:
        print(f"{scale:<8} No observations")
        continue

    def maximum(field):
        return max(
            int(float(s.get(field, "0")))
            for s in demand_steps
        )

    final_3600 = max(
        demand_steps,
        key=lambda s: float(s.get("time"))
    )

    print(
        f"{scale:<8}"
        f"{maximum('running'):>15}"
        f"{maximum('halting'):>15}"
        f"{maximum('waiting'):>15}"
        f"{final_3600.get('running', 'N/A'):>16}"
    )

print("=" * 74)
print("NOTE: Summary data sampled every 60 seconds.")
print("Peaks are sampled maxima, not exact 1-second maxima.")
