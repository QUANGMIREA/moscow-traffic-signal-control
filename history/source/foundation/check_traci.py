
from pathlib import Path
import shutil

import traci

# Generated test network
net_file = Path(__file__).with_name("smoke.net.xml")

sumo_binary = shutil.which("sumo")
if sumo_binary is None:
    raise RuntimeError("SUMO executable not found in PATH.")

if not net_file.exists():
    raise FileNotFoundError(net_file)

# Start SUMO and establish TraCI connection
traci.start([
    sumo_binary,
    "--net-file", str(net_file),
    "--end", "10",
    "--no-step-log", "true",
])

try:
    print("TraCI connected successfully")

    tls_ids = traci.trafficlight.getIDList()
    print("Traffic light IDs:", tls_ids)

    for step in range(5):
        traci.simulationStep()
        print(
            "Simulation time:",
            traci.simulation.getTime()
        )

    print("SUMO + Python + TraCI: OK")

finally:
    traci.close()
