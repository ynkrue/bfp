import json
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from collections import defaultdict
import matplotlib.colors as mcolors
import numpy as np

json_path = "output/outMatVec_2.json"
baseline_line_name = "FP32_CuBlas"  # as per extract_line_name()

# ---------- helper functions ----------
def time_unit_to_seconds(unit: str) -> float:
    unit = unit.lower()
    return {"ns":1e-9, "us":1e-6, "ms":1e-3, "s":1.0}.get(unit, 1.0)

def extract_n_from_name(name: str) -> int:
    try:
        return int(name.split("/")[-1].split(":")[1])
    except:
        return None

def extract_b_from_name(name: str) -> str:
    segments = name.split("/")
    for seg in segments:
        if seg.startswith("B"):
            return seg
    return "B_UNKNOWN"

def extract_line_name(name: str) -> str:
    segments = name.split("/")
    precision = segments[3] if len(segments) > 3 else "UNKNOWN"
    impl = segments[4] if len(segments) > 4 else "impl"
    return f"{precision}_{impl}"

precision_to_bytes = {
    "FP32": 4,
    "FP16": 2,
    "FP8": 1, 
}

# ---------- read JSON ----------
with open(json_path, "r") as f:
    j = json.load(f)

benchmarks = j["benchmarks"]

# ---------- aggregate normalized runtime and bandwidth ----------
data_runtime = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
data_bw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
baseline_runtime = defaultdict(dict)
baseline_bw = defaultdict(dict)

for entry in benchmarks:
    name = entry["name"]
    line_name = extract_line_name(name)
    op_type = name.split("/")[2] if len(name.split("/"))>2 else "unknown"
    n = extract_n_from_name(name)
    b = extract_b_from_name(name)
    if n is None:
        continue

    runtime_s = entry["real_time"] * time_unit_to_seconds(entry.get("time_unit","ns"))
    norm_runtime = runtime_s / (n**2) * 1e9

    # bytes moved for bandwidth
    precision = name.split("/")[3]
    bytes_per_element = precision_to_bytes.get(precision, 4)
    bytes_moved = n**2 * bytes_per_element


    if precision == "FP8":
        # extract block size from token "Bxx"
        try:
            block_size = int(b[1:])   # remove 'B'
        except:
            block_size = 1  # fallback to avoid crashing

        # FP8: total = N*N*1  +  2*N  +  4*N/BlockSize  +  N*N
        bytes_moved = (
            n * n        # FP8 values (1 byte each)
            + 2 * n      # per-row scale (2 bytes per row)
            + 4* (4 * n) / block_size   # quant params (4 bytes per block)
            + 4* 2 * n * n / block_size / block_size     # dequant output
        )

    else:
        # default behavior for FP16/FP32
        bytes_moved = n * n * bytes_per_element+2*n*bytes_per_element
    
    bandwidth_gbps = bytes_moved / runtime_s / 1e9  # GB/s

    if line_name == baseline_line_name:
        # runtime
        if line_name not in baseline_runtime[op_type]:
            baseline_runtime[op_type][line_name] = {}
            baseline_bw[op_type][line_name] = {}
        baseline_runtime[op_type][line_name].setdefault(n, []).append(norm_runtime)
        baseline_bw[op_type][line_name].setdefault(n, []).append(bandwidth_gbps)
    else:
        # runtime
        data_runtime[op_type][b].setdefault(line_name, {})
        data_runtime[op_type][b][line_name].setdefault(n, []).append(norm_runtime)
        # bandwidth
        data_bw[op_type][b].setdefault(line_name, {})
        data_bw[op_type][b][line_name].setdefault(n, []).append(bandwidth_gbps)

# ---------- assign colors ----------
all_line_names = set()
for op_type, b_groups in data_runtime.items():
    for b, lines in b_groups.items():
        for line_name in lines.keys():
            if line_name != baseline_line_name:
                all_line_names.add(line_name)

all_line_names = sorted(all_line_names)
num_lines = len(all_line_names)
cmap = plt.get_cmap("tab10")
colors = [cmap(i % 10) for i in range(num_lines)]
line_to_color = {line_name: colors[i] for i, line_name in enumerate(all_line_names)}

# ---------- plotting function ----------
def plot_violin(data_dict, baseline_dict, ylabel, filename_suffix, log_x=True, log_y=True):
    for op_type, b_groups in data_dict.items():
        for b, lines in b_groups.items():
            plt.figure(figsize=(12,6))

            # baseline
            if baseline_line_name in baseline_dict.get(op_type, {}):
                n_dict = baseline_dict[op_type][baseline_line_name]
                n_keys = sorted(n_dict.keys())
                data_to_plot = [n_dict[n] for n in n_keys]
                positions = n_keys
                color = "black"

                vp = plt.violinplot(
                    data_to_plot,
                    positions=positions,
                    widths=np.array(positions)*0.05,
                    showmeans=True,
                    showmedians=False,
                    showextrema=False
                )
                for pc in vp['bodies']:
                    pc.set_facecolor(color)
                    pc.set_edgecolor(color)
                    pc.set_alpha(0.6)
                if 'cmeans' in vp:
                    vp['cmeans'].set_color('black')
                    vp['cmeans'].set_linewidth(1.5)
                means = [np.mean(n_dict[n]) for n in n_keys]
                plt.plot(n_keys, means, color=color, linestyle='--', marker='x', markersize=0, alpha=0.4)

            # FP8 / other benchmarks
            for line_name, n_dict in lines.items():
                n_keys = sorted(n_dict.keys())
                data_to_plot = [n_dict[n] for n in n_keys]
                positions = n_keys
                color = line_to_color.get(line_name, "gray")

                vp = plt.violinplot(
                    data_to_plot,
                    positions=positions,
                    widths=np.array(positions)*0.05,
                    showmeans=True,
                    showmedians=False,
                    showextrema=False
                )
                for pc in vp['bodies']:
                    pc.set_facecolor(color)
                    pc.set_edgecolor(color)
                    pc.set_alpha(0.6)
                if 'cmeans' in vp:
                    vp['cmeans'].set_color('black')
                    vp['cmeans'].set_linewidth(1.5)
                means = [np.mean(n_dict[n]) for n in n_keys]
                plt.plot(n_keys, means, color=color, linestyle='-', marker='x', markersize=0, alpha=0.4)

            # legend
            handles = [plt.Line2D([0], [0], color='black', lw=6, label=baseline_line_name)]
            for line_name, color in line_to_color.items():
                handles.append(plt.Line2D([0], [0], color=color, lw=6, label=line_name))
            plt.legend(handles=handles, title="Benchmark Type", bbox_to_anchor=(1.05,1), loc='upper left')

            if log_x:
                plt.xscale("log", base=2)
            if log_y:
                plt.yscale("log", base=10)
            plt.xlabel("Matrix size N")
            plt.ylabel(ylabel)
            plt.title(f"Matrix Vector Multiplication {ylabel} (B={b})")
            plt.grid(True, which="both", ls="--", alpha=0.4)
            ax = plt.gca()
            ax.get_xaxis().set_major_formatter(ScalarFormatter())
            ax.get_yaxis().set_major_formatter(ScalarFormatter())
            plt.tight_layout()
            plt.savefig(f"{op_type}_{filename_suffix}_{b}.svg", bbox_inches='tight')
            plt.close()

# ---------- generate plots ----------
plot_violin(data_runtime, baseline_runtime, "Normalized runtime (total ns / N^2)", "normalized_runtime")
plot_violin(data_bw, baseline_bw, "Bandwidth (GB/s)", "bandwidth", log_x=True, log_y=False)
