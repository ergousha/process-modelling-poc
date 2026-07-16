"""Export publication-ready static figures from the generated PoC evidence."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np


INK = "#172126"
MUTED = "#667176"
ASSET = "#b23a32"
PROCESS = "#087e6a"
SIGNAL = "#dc8c22"
NAVY = "#23425b"
PAPER = "#f7f4ec"


def load_inputs():
    with open("data/results.json", encoding="utf-8") as file:
        return json.load(file)


def style_figure(figure):
    figure.patch.set_facecolor(PAPER)
    for axis in figure.axes:
        axis.set_facecolor(PAPER)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#c7c2b7")
        axis.tick_params(colors=MUTED, labelsize=9)
        axis.title.set_color(INK)


def save(figure, filename):
    style_figure(figure)
    figure.savefig(filename, dpi=180, bbox_inches="tight", facecolor=PAPER)
    plt.close(figure)


def topology_contract_figure(results):
    contract = results["contract"]
    figure, axis = plt.subplots(figsize=(13, 6.2))
    axis.set_xlim(0, 13)
    axis.set_ylim(0, 7)
    axis.axis("off")

    raw_counts = contract["raw_feature_counts"]
    topologies = [
        ("Topology A", "1 x 200 HL", 1, raw_counts["Topology_A"], False),
        ("Topology B", "4 x 100 HL", 4, raw_counts["Topology_B"], False),
        ("Topology C", "2 x 150 HL", 2, raw_counts["Topology_C"], True),
    ]
    colors = [ASSET, NAVY, SIGNAL]
    for index, ((title, subtitle, vessel_count, raw_count, shared), color) in enumerate(
        zip(topologies, colors)
    ):
        x = 0.7 + index * 4.25
        axis.text(x + 1.65, 6.3, title, ha="center", color=INK, weight="bold", fontsize=12)
        axis.text(x + 1.65, 5.9, subtitle, ha="center", color=MUTED, fontsize=10)
        vessel_width = 0.75
        start_x = x + 1.65 - (vessel_count * vessel_width + (vessel_count - 1) * 0.18) / 2
        for vessel_index in range(vessel_count):
            vessel_x = start_x + vessel_index * (vessel_width + 0.18)
            axis.add_patch(
                plt.Rectangle(
                    (vessel_x, 4.55), vessel_width, 0.9,
                    facecolor=color, edgecolor="none", alpha=0.9,
                )
            )
            axis.text(
                vessel_x + vessel_width / 2, 5.0, f"FV{vessel_index + 1}",
                ha="center", va="center", color="white", fontsize=8, weight="bold",
            )
        if shared:
            axis.plot([x + 0.9, x + 2.4], [4.25, 4.25], color=color, linewidth=2)
            axis.text(x + 1.65, 3.95, "shared glycol", ha="center", color=MUTED, fontsize=8)
        axis.text(
            x + 1.65, 3.45, f"{raw_count} raw fields",
            ha="center", color=color, fontsize=10, weight="bold",
        )
        axis.annotate(
            "",
            xy=(6.5, 2.25),
            xytext=(x + 1.65, 3.15),
            arrowprops={"arrowstyle": "->", "color": "#9b968c", "lw": 1.5},
        )

    axis.add_patch(
        plt.Rectangle((4.2, 0.65), 4.6, 1.6, facecolor=PROCESS, edgecolor="none")
    )
    axis.text(6.5, 1.7, "ProcessRun", ha="center", color="white", fontsize=16, weight="bold")
    axis.text(
        6.5, 1.27,
        "Fermenter + ConditioningTank | volume-weighted intensive state | equipment spread",
        ha="center", color="white", fontsize=8.5,
    )
    axis.text(
        6.5, 0.98, "spans two equipment types | total utility intensity",
        ha="center", color="white", fontsize=8.5,
    )
    axis.text(
        6.5, 0.28,
        f"{contract['asset_specific_adapter_count']} asset adapters  ->  "
        f"{contract['generic_process_aggregator_count']} generic aggregator  |  "
        "shared utility remains unallocated",
        ha="center", color=INK, fontsize=10, weight="bold",
    )
    figure.suptitle(
        "Figure 1. One analytical run contract spans different equipment compositions",
        x=0.06, ha="left", fontsize=15, fontweight="bold", color=INK,
    )
    save(figure, "figures/figure_1_topology_contract.png")


def topology_model_figure(results):
    raw = results["asset_centric"]["raw_transfer"]
    process = results["process_centric"]
    entries = [
        ("Raw asset A to A", raw["a_on_a_raw"], ASSET),
        ("Raw asset A to B", raw["a_on_b_raw"], ASSET),
        ("A-only to B", process["single_topology_a_model"]["Topology_B"], NAVY),
        ("Global A+B to B", process["global_a_b_model"]["Topology_B"], PROCESS),
        ("Global A+B to unseen C", process["global_a_b_model"]["Topology_C"], SIGNAL),
    ]
    labels = [entry[0] for entry in entries]
    scores = np.asarray([entry[1]["macro_f1"] for entry in entries]) * 100
    fprs = np.asarray([entry[1]["fpr"] for entry in entries]) * 100
    colors = [entry[2] for entry in entries]
    positions = np.arange(len(entries))

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"wspace": 0.42})
    for axis, values, title, xlabel in [
        (axes[0], scores, "Classification balance", "Macro-F1 (%)"),
        (axes[1], fprs, "Healthy alarm burden", "False-positive rate (%)"),
    ]:
        axis.barh(positions, values, color=colors, height=0.68)
        axis.set_yticks(positions, labels)
        axis.set_xlim(0, 105)
        axis.invert_yaxis()
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel(xlabel, color=MUTED)
        for position, value in zip(positions, values):
            axis.text(value + 1.2, position, f"{value:.1f}", va="center", color=INK, fontsize=9)
    axes[1].axvline(5, color=INK, linestyle="--", linewidth=1, alpha=0.65)
    figure.suptitle(
        "Figure 2. Raw asset model collapses across sites; the process contract carries B and unseen C",
        x=0.06, ha="left", fontsize=15, fontweight="bold", color=INK,
    )
    save(figure, "figures/figure_2_topology_models.png")


def cross_equipment_figure(results):
    """A second equipment type: the run model detects conditioning-only faults."""
    cross = results["cross_equipment"]
    by_site = cross["conditioning_process_model"]["by_site"]
    recall = cross["conditioning_only_fault_recall"]

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"wspace": 0.32})

    sites = ["Topology_A", "Topology_B", "Topology_C"]
    labels = ["A (seen)", "B (seen)", "C (unseen)"]
    scores = np.asarray([by_site[s]["macro_f1"] for s in sites]) * 100
    fprs = np.asarray([by_site[s]["fpr"] for s in sites]) * 100
    positions = np.arange(len(sites))
    axes[0].bar(positions - 0.2, scores, width=0.38, color=PROCESS, label="Macro-F1")
    axes[0].bar(positions + 0.2, fprs, width=0.38, color=ASSET, label="Healthy FPR")
    axes[0].set_xticks(positions, labels)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("%", color=MUTED)
    axes[0].set_title("Conditioning ProcessRun model (one global model)", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=9)

    faults = list(recall)
    rec = np.asarray([recall[f] for f in faults]) * 100
    fpos = np.arange(len(faults))
    axes[1].barh(fpos, rec, color=SIGNAL, height=0.5)
    axes[1].set_yticks(fpos, [f"{f}\n(signal: {cross['fault_carrying_signals'][f]})" for f in faults])
    axes[1].set_xlim(0, 105)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Recall (%)", color=MUTED)
    axes[1].set_title("Conditioning-only faults — invisible to fermenter schema", loc="left", fontweight="bold")
    for pos, value in zip(fpos, rec):
        axes[1].text(value - 6, pos, f"{value:.0f}", va="center", color="white", fontsize=10, weight="bold")

    figure.suptitle(
        "Figure 3. One ProcessRun spans two equipment types; a fermenter asset model is structurally blind here",
        x=0.06, ha="left", fontsize=14, fontweight="bold", color=INK,
    )
    save(figure, "figures/figure_3_cross_equipment.png")


def main():
    os.makedirs("figures", exist_ok=True)
    results = load_inputs()
    topology_contract_figure(results)
    topology_model_figure(results)
    cross_equipment_figure(results)
    print("Static figures written to figures/")


if __name__ == "__main__":
    main()
