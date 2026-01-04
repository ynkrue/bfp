import json
import matplotlib.pyplot as plt
from collections import defaultdict
import numpy as np
from matplotlib.ticker import LogLocator, ScalarFormatter

# ==============================
# Configuration
# ==============================
json_path = "output/outConjGrad.json"
baseline_line_name = "FP32_CuBlas"   # optional baseline

# styling
TITLE_SIZE = 20
AXIS_LABEL_SIZE = 24
TICK_LABEL_SIZE = 13
LEGEND_FONT_SIZE = 14
LINE_WIDTH = 3.2

# ==============================
# Helper functions
# ==============================
def time_unit_to_seconds(unit: str) -> float:
    unit = unit.lower()
    return {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}.get(unit, 1.0)

def extract_b_from_name(name: str) -> str:
    for seg in name.split("/"):
        if seg.startswith("B"):
            return seg
    return "B_UNKNOWN"

def extract_line_name(name: str) -> str:
    segments = name.split("/")
    precision = segments[3] if len(segments) > 3 else "UNKNOWN"
    impl = segments[4] if len(segments) > 4 else "impl"
    return f"{precision}_{impl}"

# ==============================
# Read JSON
# ==============================
with open(json_path, "r") as f:
    j = json.load(f)

benchmarks = j["benchmarks"]

# ==============================
# Aggregate CG runtime data
# data_runtime[B][line_name] = [runtime_ms, ...]
# ==============================
data_runtime = defaultdict(lambda: defaultdict(list))


for entry in benchmarks:
    name = entry.get("name", "")

    # Only CG benchmarks
    if "ConjugateGradient" not in name or entry.get("run_type") != "iteration":
        continue

    line_name = extract_line_name(name)
    b = extract_b_from_name(name)

    runtime_s = entry["real_time"] * time_unit_to_seconds(
        entry.get("time_unit", "ns")
    )
    runtime_ms = runtime_s * 1e3

    data_runtime[b][line_name].append(runtime_ms)

# ==============================
# Assign colors per block size
# ==============================
all_block_sizes = sorted(data_runtime.keys())
cmap = plt.get_cmap("tab10")
block_to_color = {
    b: cmap(i % 10) for i, b in enumerate(all_block_sizes)
}

def plot_cg_runtime_by_type(data_runtime, filename="cg_runtime_by_type.svg"):
    plt.figure(figsize=(16, 8))  # larger figure
    plt.rcParams.update({'font.size': 18})  # increase default font

    x_pos = 1
    group_centers = []
    group_labels = []

    all_block_sizes = sorted(data_runtime.keys())

    excluded = {"Hybrid_CUDA_Vectorized"}

    all_line_names = sorted(set(
    ln
    for lines in data_runtime.values()
    for ln in lines.keys()
    if ln not in excluded
    ))



    for line_name in all_line_names:
        start_x = x_pos

        for b in all_block_sizes:
            if line_name not in data_runtime[b]:
                continue

            runtimes = data_runtime[b][line_name]

            vp = plt.violinplot(
                [runtimes],
                positions=[x_pos],
                widths=0.2,
                showmeans=True,
                showextrema=False
            )

            color = "black" if line_name == baseline_line_name else block_to_color[b]
            for pc in vp["bodies"]:
                pc.set_facecolor(color)
                pc.set_edgecolor(color)
                pc.set_alpha(0.7)

            if 'cmeans' in vp and vp['cmeans'] is not None:
                vp['cmeans'].set_color('black')
                vp['cmeans'].set_linewidth(LINE_WIDTH)

            x_pos += 0.3

        end_x = x_pos - 0.3
        # center of the group for implementation label
        mid_x = (start_x + end_x) / 2
        group_centers.append(mid_x)
        group_labels.append(line_name)


    # X-axis labels for implementation/type
    plt.xticks(group_centers, group_labels, rotation=0, fontsize=18)
    plt.ylabel("Runtime per CG solve [ms]", fontsize=18)
    plt.title("Conjugate Gradient Runtime for Matrix of Size 1024x1024", fontsize=18)

    ax = plt.gca()
    ax.set_yscale("log")

    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))

    # Major grid
    ax.grid(True, which="major", axis="y", linestyle="--", linewidth=2.0, alpha=0.9)

    # Minor grid
    ax.grid(True, which="minor", axis="y", linestyle="--", linewidth=1.5, alpha=0.6)

    ax.tick_params(
        axis="y",
        which="major",
        length=10,
        width=1.5
    )

    ax.tick_params(
        axis="y",
        which="minor",
        length=6,
        width=1.0
    )

    # Legend for block sizes
    handles = []
    for b, color in block_to_color.items():
        if b == "B_UNKNOWN":
            continue
        label = "No blocks" if b == "B_UNKNOWN" else b
        handles.append(plt.Line2D([0], [0], color=color, lw=6, label=label))

    plt.legend(handles=handles, title="Block Size",
               bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=18, title_fontsize=18)

    plt.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight")
    plt.close()



# ==============================
# Convert to runtime per iteration
# ==============================
data_runtime_per_iter = defaultdict(lambda: defaultdict(list))
for entry in benchmarks:
    name = entry.get("name", "")
    if "ConjugateGradient" not in name or entry.get("run_type") != "iteration":
        continue

    cg_iters = entry.get("CG_iters")
    if cg_iters in (None, 0):
        continue

    line_name = extract_line_name(name)
    b = extract_b_from_name(name)

    runtime_s = entry["real_time"] * time_unit_to_seconds(
        entry.get("time_unit", "ns")
    )
    runtime_ms = runtime_s * 1e3
    runtime_per_iter_ms = runtime_ms / cg_iters

    data_runtime_per_iter[b][line_name].append(runtime_per_iter_ms)

# ==============================
# Generate plot
# ==============================
def plot_cg_runtime_per_iter(data_runtime, filename="cg_runtime_per_iter.pdf"):
    plt.figure(figsize=(12, 6))

    x_pos = 1
    group_centers = []
    group_labels = []

    all_block_sizes = sorted(data_runtime.keys())

    excluded = {"Hybrid_CUDA_Vectorized"}
    all_line_names = sorted(set(
        ln
        for lines in data_runtime.values()
        for ln in lines.keys()
        if ln not in excluded
    ))

    for line_name in all_line_names:
        start_x = x_pos

        for b in all_block_sizes:
            if line_name not in data_runtime[b]:
                continue

            runtimes = data_runtime[b][line_name]

            vp = plt.violinplot(
                [runtimes],
                positions=[x_pos],
                widths=0.2,
                showmeans=True,
                showextrema=False
            )

            color = "black" if line_name == baseline_line_name else block_to_color[b]
            for pc in vp["bodies"]:
                pc.set_facecolor(color)
                pc.set_edgecolor(color)
                pc.set_alpha(0.7)

            if 'cmeans' in vp and vp['cmeans'] is not None:
                vp['cmeans'].set_color('black')

            x_pos += 0.3

        end_x = x_pos - 0.3
        mid_x = (start_x + end_x) / 2
        group_centers.append(mid_x)
        group_labels.append(line_name)

    plt.xticks(group_centers, group_labels, rotation=0, fontsize=TICK_LABEL_SIZE)
    plt.title(
        r"$\bf{BFP\ CG\ runtime\ per\ iteration\ on\ GH200,\ Matrix\ Size\ 2048x2048}$"
        "\nRuntime per iteration [ms] vs. kernel",
        fontsize=TITLE_SIZE,
        loc="left"
    )

    ax = plt.gca()
    ax.set_yscale("log")

    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))

    ax.grid(True, which="major", axis="y", linestyle="--", linewidth=0.6, alpha=0.25)
    ax.grid(True, which="minor", axis="y", linestyle="--", linewidth=0.5, alpha=0.2)

    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    ax.tick_params(axis="y", which="major", length=6, width=1.0)
    ax.tick_params(axis="y", which="minor", length=4, width=0.8)

    handles = []
    for b, color in block_to_color.items():
        if b == "B_UNKNOWN":
            continue
        label = "No blocks" if b == "B_UNKNOWN" else b
        handles.append(plt.Line2D([0], [0], color=color, lw=6, label=label))

    plt.legend(handles=handles, loc="upper right", fontsize=LEGEND_FONT_SIZE)

    plt.grid(True, axis="y", linestyle="--", alpha=0.25, linewidth=0.6)
    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight")
    plt.close()


plot_cg_runtime_per_iter(data_runtime_per_iter)
