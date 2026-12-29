"""Regenerate the eight study illustrations from the published tables and SUMO network."""

import gzip
import xml.etree.ElementTree as ET
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from network import NET, TLS
from records import ROOT
from verify_results import read_csv


def rows(name):
    return read_csv(ROOT / "results" / f"{name}.csv")


def save(fig, index):
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(folder / f"figure_{index:02d}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def diagrams():
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")
    labels = [
        "Сеть SUMO",
        "Наблюдения\n36 / 40 признаков",
        "Общая политика\nPPO и маска",
        "Действия\n3 / 7 объектов",
    ]
    for i, label in enumerate(labels):
        x = 0.12 + 0.25 * i
        ax.text(
            x,
            0.6,
            label,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=.7", fc="#edf4fa", ec="#245581"),
        )
        if i:
            ax.annotate(
                "", (x - 0.09, 0.6), (x - 0.16, 0.6), arrowprops=dict(arrowstyle="->")
            )
    ax.plot([0.87, 0.87, 0.12], [0.45, 0.18, 0.18], color="#245581")
    ax.annotate(
        "",
        (0.12, 0.45),
        (0.12, 0.17),
        arrowprops=dict(arrowstyle="->", color="#245581"),
    )
    ax.text(
        0.5, 0.23, "5 с моделирования · новое состояние и вознаграждение", ha="center"
    )
    ax.set(xlim=(0, 1), ylim=(0, 1))
    save(fig, 1)
    net = ET.parse(gzip.open(NET)).getroot()
    fig, ax = plt.subplots(figsize=(9, 6))
    for lane in net.findall("edge/lane"):
        xy = np.array(
            [list(map(float, p.split(",")[:2])) for p in lane.get("shape").split()]
        )
        ax.plot(*xy.T, color="#a3afbd", lw=0.8)
    offsets = [
        (-34, 20),
        (-36, -21),
        (12, -23),
        (17, 24),
        (27, -10),
        (-30, 20),
        (25, 18),
    ]
    for (name, tls), offset in zip(TLS.items(), offsets, strict=True):
        node = net.find(f"junction[@id='{tls}']")
        xy = float(node.get("x")), float(node.get("y"))
        color = "#156299" if name in ("A2", "A3", "A4") else "#ba4926"
        ax.scatter(*xy, color=color, zorder=3)
        ax.annotate(
            name,
            xy,
            xytext=offset,
            textcoords="offset points",
            color=color,
            arrowprops=dict(arrowstyle="-", color=color),
        )
    ax.set_aspect("equal")
    ax.set(xlabel="Координата X, м", ylabel="Координата Y, м")
    save(fig, 2)


def learning():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    logs = rows("training/episodes")
    points = rows("training/learning_summary")
    for method in ("PPO-QN", "Q-learning-QN", "DQN-QN"):
        groups = defaultdict(list)
        for r in logs:
            if r["method"] == method and r["complete_episode"] == "True":
                groups[int(r["transitions"])].append(
                    float(r["reward_corrected"]) / int(r["samples"])
                )
        x = np.array(sorted(groups))
        assert all(len(groups[t]) == 5 for t in x)
        y = np.array([np.mean(groups[t]) for t in x])
        sd = np.array([np.std(groups[t], ddof=1) for t in x])
        left.plot(x / 1000, y, label=method)
        left.fill_between(x / 1000, y - sd, y + sd, alpha=0.12)
        subset = [r for r in points if r["method"] == method]
        right.plot(
            [int(r["transition"]) / 1000 for r in subset],
            [float(r["mean_T_LB_s"]) for r in subset],
            "o-",
            label=method,
        )
    left.set_ylabel("Вознаграждение за переход")
    right.set_ylabel("Нижняя оценка времени поездки, с")
    for ax in (left, right):
        ax.set_xlabel("Переходы агентов, тыс.")
        ax.legend()
    save(fig, 3)


def comparisons():
    fig, ax = plt.subplots(figsize=(7, 4))
    pressure = rows("evaluation/pressure_sensitivity")
    for prefix, label in [("SIGNED", "Модуль суммы"), ("ABS", "Сумма модулей")]:
        points = []
        for r in pressure:
            name = r["method"].replace("PPO-QPN", "SIGNED-0.10")
            if name.startswith(prefix):
                points.append((float(name.split("-")[1]), float(r["lower_bound_s"])))
        ax.plot(*zip(*sorted(points)), "o-", label=label)
    ax.set(xlabel="Вес давления β", ylabel="Нижняя оценка времени поездки, с")
    ax.legend()
    save(fig, 4)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in ("FT", "MP", "Q-learning-QN", "DQN-QN", "A"):
        points = sorted(
            (int(r["scale"]) * 328, float(r["lower_bound_s"]))
            for r in rows("evaluation/method_by_scale")
            if r["method"] == name
        )
        ax.plot(*zip(*points), "o-", label="PPO-QN" if name == "A" else name)
    ax.set(
        xlabel="Плановое количество автомобилей",
        ylabel="Нижняя оценка времени поездки, с",
    )
    ax.legend()
    save(fig, 5)
    fig, ax = plt.subplots(figsize=(8, 6))
    stats = [
        r for r in rows("evaluation/paired_statistics") if r["family"] != "pressure"
    ]
    for i, r in enumerate(stats):
        ax.hlines(i, float(r["CI95_low_s"]), float(r["CI95_high_s"]), color="#245581")
        ax.scatter(float(r["mean_difference_s"]), i, color="#245581")
    ax.set_yticks(
        range(len(stats)), [r["method"] + " − " + r["reference"] for r in stats]
    )
    ax.axvline(0, color="gray", ls="--")
    ax.set_xlabel("Парная разность и 95%-й интервал, с")
    save(fig, 6)


def phases():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    table = rows("diagnostics/phase_behavior_summary")
    for ax, metric, label, factor in zip(
        axes,
        ["switch_fraction", "green_median_s"],
        ["Решения о переключении, %", "Средняя медиана зелёной фазы, с"],
        [100, 1],
    ):
        for m in ["PPO-QN", "MP", "S7-QN", "S7-MP"]:
            values = [
                np.mean(
                    [
                        float(r[metric]) * factor
                        for r in table
                        if r["method"] == m and int(r["scale"]) == x
                    ]
                )
                for x in (4, 5, 6)
            ]
            ax.plot([1312, 1640, 1968], values, "o-", label=m)
        ax.set(xlabel="Плановое количество автомобилей", ylabel=label)
        ax.legend()
    save(fig, 7)
    table = [r for r in rows("switching/summary_by_demand") if r["scale"] == "0"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = {
        "min10": "PPO-10",
        "min15": "PPO-15",
        "min20": "PPO-20",
        "penalty": "PPO-Ш",
        "MP": "MP",
    }
    for ax, key, label in zip(
        axes,
        ["lower_bound_s", "switch_rate_pct"],
        ["Нижняя оценка времени поездки, с", "Фактические переключения, %"],
    ):
        bars = ax.bar(
            [labels[r["method"]] for r in table],
            [float(r[key]) for r in table],
            color=["#255279", "#407fa5", "#71a9bf", "#b36032", "#358172"],
        )
        ax.bar_label(bars, fmt="%.2f")
        ax.margins(y=0.16)
        ax.set_ylabel(label)
    save(fig, 8)


if __name__ == "__main__":
    diagrams()
    learning()
    comparisons()
    phases()
