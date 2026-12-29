import argparse

import torch

import records
from experiment import evaluate, train


def artifact(path):
    return {"path": records.rel(path), "sha256": records.sha(path)}


def main():
    config_file = records.ROOT / "config/controllers.json"
    configs = records.read(config_file)
    parser = argparse.ArgumentParser(
        description="Train a controller or evaluate one SUMO scenario."
    )
    parser.add_argument("action", choices=["train", "evaluate", "smoke"])
    parser.add_argument("method", choices=sorted(configs))
    parser.add_argument("--seed", type=int, choices=[11, 22, 33, 44, 55], default=11)
    parser.add_argument("--demand", type=int, default=86001)
    parser.add_argument("--scale", type=int, choices=range(2, 7), default=4)
    args = parser.parse_args()
    conf = configs[args.method]
    native = conf["algorithm"] in ("MP", "FT")
    if native and args.action != "evaluate":
        parser.error("Fixed-time and Max-Pressure require only evaluation.")
    torch.set_num_threads(1)
    output = records.ROOT / "runs" / args.method / str(0 if native else args.seed)
    digest = records.sha(config_file)
    if args.action != "evaluate":
        target = output / args.action
        target.mkdir(parents=True, exist_ok=False)
        train(
            {
                "configuration": conf,
                "seed": args.seed,
                "smoke": args.action == "smoke",
                "plan_sha": digest,
            },
            target,
        )
        print(target / "model.json")
        return
    (route,) = (records.ROOT / "data").glob(f"*/{args.demand}.rou.xml")
    checkpoint = None
    if not native:
        metadata = records.read(output / "train/model.json")
        records.need(
            metadata["configuration"] == conf and metadata["seed"] == args.seed,
            "Wrong model",
        )
        last = metadata["checkpoints"][-1]
        checkpoint = artifact(output / "train" / last["file"])
        records.need(
            checkpoint["sha256"] == last["sha256"]
            and last["transition"] == conf["training_transitions"],
            "Checkpoint mismatch",
        )
    case = {
        "route": artifact(route),
        "configuration": conf,
        "seed": 0 if native else args.seed,
        "demand": args.demand,
        "scale": args.scale,
        "checkpoint": checkpoint,
    }
    target = output / f"{args.demand}_{args.scale}"
    target.mkdir(parents=True, exist_ok=False)
    evaluate({"case": case, "plan_sha": digest}, target)
    print(target / "result.json")


if __name__ == "__main__":
    main()
