import json
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from collections import defaultdict
import numpy as np

json_path = "output/outMatVec.json"
baseline_line_name = "FP32_CuBlas"

# axis font sizes
AXIS_LABEL_SIZE = 24
TICK_LABEL_SIZE = 13
LEGEND_FONT_SIZE = 14
TITLE_SIZE = 20
LINE_WIDTH = 3.2

# ---------- helper functions ----------
def time_unit_to_seconds(unit: str) -> float:
    unit = unit.lower()
    return {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}.get(unit, 1.0)

def extract_n_from_name(name: str) -> int:
    try:
        return int(name.split("/")[-1].split(":")[1])
    except:
        return None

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

def human_readable_size(n):
    for unit, div in [("G",1024**3),("M",1024**2),("k",1024)]:
        if n >= div:
            return f"{n//div}{unit}"
    return str(n)

def select_xticks(values, max_ticks=7):
    if len(values) <= max_ticks:
        return values
    step = int(np.ceil(len(values) / max_ticks))
    return values[::step]

# ---------- data containers ----------
# data[op_type][B][line_name][N] -> list(values)
data_runtime = defaultdict(
    lambda: defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(list)
        )
    )
)

data_thr = defaultdict(
    lambda: defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(list)
        )
    )
)

# baseline[op_type][line_name][N] -> list(values)
baseline_runtime = defaultdict(
    lambda: defaultdict(
        lambda: defaultdict(list)
    )
)

baseline_thr = defaultdict(
    lambda: defaultdict(
        lambda: defaultdict(list)
    )
)

# ---------- read JSON ----------
with open(json_path, "r") as f:
    j = json.load(f)

benchmarks = j["benchmarks"]

# ---------- process benchmarks ----------
for entry in benchmarks:
    name = entry["name"]
    op_type = name.split("/")[2] if len(name.split("/")) > 2 else "unknown"
    line_name = extract_line_name(name)
    n = extract_n_from_name(name)
    b = extract_b_from_name(name)

    if n is None:
        continue

    runtime_s = entry["real_time"] * time_unit_to_seconds(entry.get("time_unit", "ns"))

    # normalized runtime: ps / N^2
    norm_runtime = runtime_s / (n * n) * 1e12

    # effective throughput: 2*N^2 / time
    throughput = (2 * n * n) / runtime_s / 1e12  # TElements/s

    if line_name == baseline_line_name:
        baseline_runtime[op_type][line_name][n].append(norm_runtime)
        baseline_thr[op_type][line_name][n].append(throughput)
    else:
        data_runtime[op_type][b][line_name][n].append(norm_runtime)
        data_thr[op_type][b][line_name][n].append(throughput)

# ---------- assign colors ----------
all_line_names = sorted({
    line_name
    for op_type in data_runtime
    for b in data_runtime[op_type]
    for line_name in data_runtime[op_type][b]
})

cmap = plt.get_cmap("tab10")
line_to_color = {
    line: cmap(i % 10)
    for i, line in enumerate(all_line_names)
}

# ---------- plotting ----------
BW_LIMIT = 4e12  # bytes/s
BW_LIMIT_NORM_RUNTIME = 1 / BW_LIMIT * 1e12  # ps / N^2 (FP8)

def plot_violin(data_dict, baseline_dict, ylabel, filename_suffix,
                log_x=True, log_y=True, show_bw_limit=False,
                legend_loc="upper right"):

    for op_type, b_groups in data_dict.items():
        for b, lines in b_groups.items():
            plt.figure(figsize=(12, 6))

            # ---------- baseline ----------
            if baseline_line_name in baseline_dict.get(op_type, {}):
                n_dict = baseline_dict[op_type][baseline_line_name]
                n_keys = sorted(n_dict.keys())
                values = [n_dict[n] for n in n_keys]

                vp = plt.violinplot(
                    values,
                    positions=n_keys,
                    widths=np.array(n_keys) * 0.07,
                    showmeans=True,
                    showextrema=False
                )

                for pc in vp["bodies"]:
                    pc.set_facecolor("black")
                    pc.set_edgecolor("black")
                    pc.set_alpha(0.6)

                means = [np.mean(n_dict[n]) for n in n_keys]
                plt.plot(n_keys, means, "k--", alpha=0.6, linewidth=LINE_WIDTH)

            # ---------- other kernels ----------
            for line_name, n_dict in lines.items():
                n_keys = sorted(n_dict.keys())
                values = [n_dict[n] for n in n_keys]
                color = line_to_color.get(line_name, "gray")

                vp = plt.violinplot(
                    values,
                    positions=n_keys,
                    widths=np.array(n_keys) * 0.07,
                    showmeans=True,
                    showextrema=False
                )

                for pc in vp["bodies"]:
                    pc.set_facecolor(color)
                    pc.set_edgecolor(color)
                    pc.set_alpha(0.6)

                means = [np.mean(n_dict[n]) for n in n_keys]
                plt.plot(n_keys, means, color=color, alpha=0.6, linewidth=LINE_WIDTH)

            # ---------- bandwidth limit ----------
            all_ns = sorted({n for l in lines.values() for n in l})
            if show_bw_limit:
                # extract blocksize from "Bxx"
                try:
                    block_size = int(b[1:])  # "B64" -> 64
                except:
                    block_size = 1

                BW = 4e12  # bytes/s
                B = block_size  # from "Bxx"

                bw_limit_ps_per_n = []
                for n in all_ns:
                    bytes_total = (
                        n * n                  # matrix data
                        + 8 * (n // B) ** 2    # matrix metadata
                        + n                    # vector data
                        + 8 * (n // B)         # vector metadata
                    )

                    t_bw = bytes_total / BW  # seconds
                    t_bw_norm_ps = t_bw / (n * n) * 1e12  # ps / N^2
                    bw_limit_ps_per_n.append(t_bw_norm_ps)

                plt.plot(
                    all_ns,
                    bw_limit_ps_per_n,
                    "r:",
                    linewidth=LINE_WIDTH,
                    label=f"BW limit FP8 (4 TB/s, B={block_size})"
                )
                

            # ---------- legend ----------
            handles = [
                plt.Line2D([0], [0], color="black", lw=6, label=baseline_line_name)
            ]

            if show_bw_limit:
                handles.append(
                    plt.Line2D([0], [0], color="red", lw=2, linestyle=":",
                               label="Bandwidth bound FP8 (4 TB/s)")
                )

            for line_name, color in line_to_color.items():
                handles.append(
                    plt.Line2D([0], [0], color=color, lw=6, label=line_name)
                )

            plt.legend(handles=handles, loc=legend_loc, fontsize=LEGEND_FONT_SIZE)

            # ---------- axes ----------
            if log_x:
                plt.xscale("log", base=2)
            if log_y:
                plt.yscale("log")

            plt.title(
                r"$\bf{BFP\ matrix\ vector\ product\ on\ GH200}$"
                f"\n{ylabel} vs. matrix size N",
                fontsize=TITLE_SIZE,
                loc="left"
            )
            plt.grid(True, which="both", ls="--", alpha=0.25, linewidth=0.6)

            ax = plt.gca()
            xticks = select_xticks(all_ns)
            ax.set_xticks(xticks)
            ax.set_xticklabels([human_readable_size(x) for x in xticks])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)

            plt.tight_layout()
            plt.savefig(f"{op_type}_{filename_suffix}_{b}.svg", bbox_inches="tight")
            plt.close()

# ---------- generate plots ----------
plot_violin(
    data_runtime,
    baseline_runtime,
    "Normalized runtime (ps / N²)",
    "normalized_runtime",
    log_x=True,
    log_y=True,
    show_bw_limit=True,
    legend_loc="upper right"
)

plot_violin(
    data_thr,
    baseline_thr,
    "Effective Throughput (2·N² / time) [TFLOP/s]",
    "throughput",
    log_x=True,
    log_y=False,
    legend_loc="upper left"
)
