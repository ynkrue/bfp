import json
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from collections import defaultdict
import numpy as np

json_path = "output/outVecDot.json"
baseline_line_name = "FP32_CuBlas"

# axis font sizes
AXIS_LABEL_SIZE = 24
TICK_LABEL_SIZE = 14
LEGEND_FONT_SIZE = 16
TITLE_SIZE = 20
LINE_WIDTH = 3.2

# ---------- helper functions ----------
def time_unit_to_seconds(unit: str) -> float:
    return {"ns":1e-9, "us":1e-6, "ms":1e-3, "s":1.0}.get(unit.lower(), 1.0)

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

# ---------- containers ----------
# data[op][B][line][N] -> list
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
    benchmarks = json.load(f)["benchmarks"]

# ---------- process benchmarks ----------
for entry in benchmarks:
    name = entry["name"]
    op_type = name.split("/")[2] if len(name.split("/")) > 2 else "unknown"
    line_name = extract_line_name(name)
    n = extract_n_from_name(name)
    b = extract_b_from_name(name)

    if n is None:
        continue

    runtime_s = entry["real_time"] * time_unit_to_seconds(entry.get("time_unit","ps"))

    # normalized runtime: ps / N
    norm_runtime = runtime_s / n * 1e12

    # effective throughput: 2*N / time
    throughput = (2 * n) / runtime_s / 1e12   # TElements/s

    if line_name == baseline_line_name:
        baseline_runtime[op_type][line_name][n].append(norm_runtime)
        baseline_thr[op_type][line_name][n].append(throughput)
    else:
        data_runtime[op_type][b][line_name][n].append(norm_runtime)
        data_thr[op_type][b][line_name][n].append(throughput)

# ---------- colors ----------
all_line_names = sorted({
    line
    for op in data_runtime
    for b in data_runtime[op]
    for line in data_runtime[op][b]
})

cmap = plt.get_cmap("tab10")
line_to_color = {l: cmap(i % 10) for i, l in enumerate(all_line_names)}

# ---------- plotting ----------
BW_LIMIT = 4e12  # bytes/s
BW_LIMIT_NORM_RUNTIME = 2 / BW_LIMIT * 1e12  # ps / N (FP8)
def plot_violin(data_dict, baseline_dict, ylabel, suffix,
                log_x=True, log_y=True, show_bw_limit=False,
                legend_loc="upper right"):

    for op_type, b_groups in data_dict.items():
        for b, lines in b_groups.items():
            plt.figure(figsize=(12,6))

            all_n = sorted({n for l in lines.values() for n in l})

            # baseline
            if baseline_line_name in baseline_dict.get(op_type, {}):
                n_dict = baseline_dict[op_type][baseline_line_name]
                n_keys = sorted(n_dict)
                vals = [n_dict[n] for n in n_keys]

                vp = plt.violinplot(vals, positions=n_keys,
                                    widths=np.array(n_keys)*0.12,
                                    showmeans=True, showextrema=False)
                for pc in vp["bodies"]:
                    pc.set_color("black")
                    pc.set_alpha(0.6)

                plt.plot(n_keys, [np.mean(n_dict[n]) for n in n_keys],
                         "k--", alpha=0.6, linewidth=LINE_WIDTH)

            # others
            for line, n_dict in lines.items():
                n_keys = sorted(n_dict)
                vals = [n_dict[n] for n in n_keys]
                color = line_to_color[line]

                vp = plt.violinplot(vals, positions=n_keys,
                                    widths=np.array(n_keys)*0.12,
                                    showmeans=True, showextrema=False)
                for pc in vp["bodies"]:
                    pc.set_color(color)
                    pc.set_alpha(0.6)

                plt.plot(n_keys, [np.mean(n_dict[n]) for n in n_keys],
                         color=color, alpha=0.6, linewidth=LINE_WIDTH)


            all_ns = sorted({n for l in lines.values() for n in l})
            if show_bw_limit:
                # extract blocksize from "Bxx"
                try:
                    block_size = int(b[1:])  # "B64" -> 64
                except:
                    block_size = 1

                bw_limit_ps_per_n = (2 + 16 / block_size) / BW_LIMIT * 1e12

                plt.plot(
                    all_ns,
                    [bw_limit_ps_per_n] * len(all_ns),
                    "r:",
                    linewidth=LINE_WIDTH,
                    label=f"BW limit FP8 (4 TB/s, B={block_size})"
                )
                
            # legend
            handles = [plt.Line2D([0],[0],color="black",lw=6,label=baseline_line_name)]
            if show_bw_limit:
                handles.append(
                    plt.Line2D([0],[0],color="red",lw=2,linestyle=":",
                               label="Bandwidth limit FP8 (4 TB/s)")
                )
            for l,c in line_to_color.items():
                handles.append(plt.Line2D([0],[0],color=c,lw=6,label=l))

            plt.legend(handles=handles, loc=legend_loc, fontsize=LEGEND_FONT_SIZE)

            if log_x:
                plt.xscale("log", base=2)
            if log_y:
                plt.yscale("log")
                ax = plt.gca()
                ax.yaxis.set_major_formatter(ScalarFormatter())
                ax.yaxis.get_major_formatter().set_scientific(False)
                ax.yaxis.get_major_formatter().set_useOffset(False)


            ax = plt.gca()
            xticks = select_xticks(all_n)
            ax.set_xticks(xticks)
            ax.set_xticklabels([human_readable_size(n) for n in xticks])
            ax.yaxis.set_major_formatter(ScalarFormatter())

            plt.title(
                r"$\bf{BFP\ vector\ dot\ product\ on\ GH200}$"
                f"\n{ylabel} vs. vector size N",
                fontsize=TITLE_SIZE,
                loc="left"
            )
            plt.grid(True, which="both", ls="--", alpha=0.25, linewidth=0.6)
            ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)

            plt.tight_layout()
            plt.savefig(f"{op_type}_{suffix}_{b}.svg", bbox_inches="tight")
            plt.close()

# ---------- generate plots ----------
plot_violin(
    data_runtime,
    baseline_runtime,
    "Normalized runtime (ps / N)",
    "normalized_runtime",
    log_x=True,
    log_y=True,
    show_bw_limit=True,
    legend_loc="upper right"
)

plot_violin(
    data_thr,
    baseline_thr,
    "Effective Throughput (2·N / time) [TFLOP/s]",
    "throughput",
    log_x=True,
    log_y=False,
    legend_loc="upper left"
)
