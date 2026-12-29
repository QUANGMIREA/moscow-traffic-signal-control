"""Run diagnostic replays in the pre-correction observation environment."""

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

from pipeline import ROOT, H, R, check, prepare, rows, sha

LB = "cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s"


def series():
    for stage in (
        "development",
        "external_test",
        "step_5_31",
        "step_5_33",
        "step_5_34",
    ):
        folder = R / stage
        files = (
            (folder / "runs").rglob("*.json")
            if (folder / "runs").exists()
            else (folder / "evaluation").rglob("result.json")
        )
        for p in sorted(files):
            r = json.loads(p.read_text(encoding="utf-8-sig"))
            m = r.get(
                "variant", r.get("method", r.get("config_id", "PPO-QN").split("_")[0])
            )
            yield (
                stage,
                {
                    "method": m,
                    "seed": r.get("training_seed", r.get("seed", 0)),
                    "demand": r.get(
                        "development_demand_seed",
                        r.get("test_demand_seed", r.get("demand")),
                    ),
                    "model_sha": r.get(
                        "checkpoint_sha256",
                        r.get("checkpoint_sha", r.get("model_sha", "")),
                    ),
                    "route_sha": r.get("route_sha256", r.get("route_sha")),
                    "lower_bound_s": r[LB],
                    "teleports": r["teleports"],
                },
            )
    for n in (35, 36, 37, 38, 39, 40, 41, 42, 43, 44):
        stage = f"step_5_{n}"
        folder = R / stage / "summary"
        if n == 38:
            for p in sorted(folder.parent.glob("*/replay_integrity.json")):
                x = json.loads(p.read_text(encoding="utf-8-sig"))
                yield (
                    stage,
                    {
                        "method": x["variant"],
                        "seed": x["training_seed"],
                        "demand": x["validation_seed"],
                        "route_sha": x["frozen_route_sha256"],
                        "model_sha": x["frozen_checkpoint_sha256"],
                        "lower_bound_s": None,
                        "teleports": x["replay_teleports"],
                        "arrived": x["replay_arrived"],
                    },
                )
        elif n == 41:
            models = {
                (x["метод"], x["seed"], x["steps"]): x["sha256"]
                for x in rows(folder / "checkpoints_manifest.csv")
            }
            models.update(
                {
                    ("PPO-QN", x["seed"], x["steps"]): x["checkpoint_sha"]
                    for x in rows(R / "step_5_33/summary/ppo_checkpoint_evaluation.csv")
                }
            )
            routes = {
                x["demand_seed"]: x["sha256"]
                for x in rows(H / "inputs/demand_splits_v1/demand_manifest.csv")
            }
            for r in rows(folder / "checkpoint_runs.csv"):
                m, s, t, d = [
                    r[k] for k in ("метод", "seed_обучения", "переходы", "seed_спроса")
                ]
                yield (
                    stage,
                    {
                        "method": m,
                        "seed": s,
                        "demand": d,
                        "model_sha": models[m, s, t],
                        "route_sha": routes[d],
                        "lower_bound_s": r["T_LB_с"],
                        "teleports": r["телепортации"],
                    },
                )
        else:
            for r in rows(
                folder / ("factorial_dev_runs.csv" if n == 43 else "all_runs.csv")
            ):
                yield stage, r

    for n in (45, 46, 47):
        stage = f"step_5_{n}"
        folder = R / stage
        if n == 47:
            pilot = rows(folder / "pilot_results.csv")
            for c, x in zip(
                json.loads(
                    (folder / "pilot_plan.json").read_text(encoding="utf-8-sig")
                )["cases"],
                pilot,
                strict=True,
            ):
                check(
                    all(
                        str(c[k]) == x[k]
                        for k in ("method", "demand", "seed", "corrected", "footprint")
                    ),
                    x,
                )
                yield (
                    stage,
                    dict(
                        c,
                        lower_bound_s=x["lower_bound_s"] or None,
                        teleports=x["teleports"],
                        arrived=x["arrived"],
                    ),
                )
        else:
            for c in json.loads((folder / "plan.json").read_text(encoding="utf-8-sig"))[
                "cases"
            ]:
                key = f"{c['footprint']}tls_{c['method']}_s{c['seed']}_d{c['demand']}_x{c['scale']}_rep{c['replicate']}".lower().replace(
                    "-", "_"
                )
                x = json.loads(
                    (folder / "cases" / (key + ".json")).read_text(encoding="utf-8-sig")
                )
                check(all(c[k] == x[k] for k in c), key)
                yield (
                    stage,
                    dict(c, lower_bound_s=x["lower_bound_s"], teleports=x["teleports"]),
                )


def temporal(work, c, target, policy):
    import numpy as np
    import trace_validation_62002_temporal as trace
    from multi_tls_parallel_env import MoscowTLSParallelEnv

    env = MoscowTLSParallelEnv(
        route_file=work / c["route"],
        tripinfo_output=target / "tripinfo.xml",
        episode_seconds=4200,
        decision_interval=5,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        include_neighbor_obs=c["method"] == "PPO-QPN",
        pressure_beta=0.1,
        enforce_action_masks=True,
        pad_local_to_32=True,
    )
    records = [[], [], []]
    count = {"teleports": 0, "arrived": 0}
    agents = trace.AGENTS
    try:
        obs, _ = env.reset(seed=2028)
        lanes, edges = trace.monitored_lanes(env)
        for t in range(5, 4201, 5):
            mask = np.stack([env.action_masks(a) for a in agents]).astype(bool)
            batch = np.stack([obs[a] for a in agents])
            actions = dict(zip(agents, map(int, policy(batch, mask, env, agents))))
            obs, _, _, _, info = env.step(actions)
            for k in count:
                count[k] += int(info[agents[0]]["traffic_counts"][k])
            for table, values in zip(
                records,
                trace.take_snapshot(
                    c["method"], t, env, actions, mask, info, lanes, edges
                ),
                strict=True,
            ):
                table.extend(values)
    finally:
        env.close()
    for name, data in zip(("tls", "lanes", "focus_edges"), records):
        trace.write_csv(target / (name + "_5sec.csv"), data)
    return dict(count, lower_bound_s=None)


def plan():
    by_hash = {
        x["original_sha256"]: x
        for x in rows(H / "manifest.csv")
        if x["kind"] == "parameters" or x["original"].endswith(".rou.xml")
    }
    cases = {}
    for stage, r in series():
        controller = r.get("controller", r["method"])
        if controller == "PPO-QP":
            controller = "PPO-Q"
        path = by_hash[r["route_sha"]]
        model = by_hash[r["model_sha"]] if r["model_sha"] else None
        check((model is None) == (controller in ("FT", "MP")), r)
        check(path["sha256"] == r["route_sha"], path)
        case = {
            "method": r["method"],
            "controller": controller,
            "route": path["original"],
            "route_sha": r["route_sha"],
            "model": model["file"] if model else None,
            "model_sha": r["model_sha"],
            "seed": int(r["seed"]),
            "scale": int(r.get("scale", 4)),
            "footprint": int(r.get("footprint", 3)),
            "demand": int(r["demand"]),
            "replicate": r.get("replicate", 0),
        }
        for k in (
            "corrected",
            "beta",
            "spillback_weight",
            "absolute",
            "horizon",
            "arrived",
        ):
            if k in r:
                case[k] = r[k]
        cases.setdefault(stage, []).append(
            (
                case,
                float(r["lower_bound_s"]) if r["lower_bound_s"] is not None else None,
                int(r["teleports"]),
            )
        )
    return cases


def run(cases, limit):
    import torch

    from policies import load_policy

    torch.set_num_threads(1)
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=runs, prefix="legacy_"))
    prepare(work, True)
    sys.path.insert(0, str(work / "tests"))
    import teacher_revision_later as core

    native = core.build_policy
    manifest = {x["file"]: x for x in rows(H / "manifest.csv")}

    def policy(c):
        if not c["model"]:
            return native(c)
        p = ROOT / c["model"]
        check(sha(p) == manifest[c["model"]]["sha256"], p)
        alg = c["controller"]
        infer = load_policy(
            p,
            "PPO" if alg.startswith("PPO") else alg,
            c["seed"],
            32 if c["demand"] == 62002 else 33 + c["footprint"],
        )
        return lambda obs, mask, env, agents: infer(obs, mask), None

    core.build_policy = policy
    with (work / "diagnostic.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "stage",
                "index",
                "method",
                "demand",
                "seed",
                "scale",
                "reference_s",
                "observed_s",
                "difference_s",
                "teleports",
                "reference_teleports",
            ]
        )
        for stage, entries in cases.items():
            for i, (case, lb, tp) in enumerate(entries[:limit], 1):
                target = work / "diagnostic" / stage / str(i)
                target.mkdir(parents=True)
                check(sha(work / case["route"]) == case["route_sha"], case["route"])
                expected = case.pop("arrived", None)
                if stage == "step_5_38":
                    result = temporal(work, case, target, policy(case)[0])
                elif stage == "step_5_47":
                    import step_5_47_occupancy_audit as audit

                    audit.pilot_child(target, case)
                    result = core.read(target / "result.json")
                else:
                    recorder = None
                    if stage == "step_5_45":
                        from step_5_45_mp_decisions import Trace

                        recorder = Trace()
                    if stage == "step_5_46":
                        from step_5_46_computational_cost import Timer

                        recorder = Timer()
                    result = core.evaluate(
                        case, target, "historical_diagnostic_only", recorder=recorder
                    )
                diff = result["lower_bound_s"] - lb if lb is not None else None
                if expected is not None:
                    check(result["arrived"] == int(expected), target)
                writer.writerow(
                    [
                        stage,
                        i,
                        case["method"],
                        case["demand"],
                        case["seed"],
                        case["scale"],
                        lb,
                        result["lower_bound_s"],
                        diff,
                        result["teleports"],
                        tp,
                    ]
                )
                stream.flush()
                print(stage, i, "difference (s)", diff, flush=True)
                check(
                    (diff is None or abs(diff) < 1e-8) and tp == result["teleports"],
                    target,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = plan()
    parser.add_argument("stage", choices=["plan", "all", *cases])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Positive limit required")
    if args.stage == "plan":
        print({k: len(v) for k, v in cases.items()})
    else:
        run(
            cases if args.stage == "all" else {args.stage: cases[args.stage]},
            args.limit,
        )


if __name__ == "__main__":
    main()
