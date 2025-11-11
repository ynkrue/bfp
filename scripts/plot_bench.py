#!/usr/bin/env python3
import argparse
import math
import re
from pathlib import Path
from typing import List, Dict, Tuple

import matplotlib.pyplot as plt


ITEMS_PER_SECOND_RE = re.compile(r"(?P<value>[0-9.]+)(?P<unit>[kMG]?)/s")


def parse_items_per_second(raw: str) -> float:
    match = ITEMS_PER_SECOND_RE.match(raw)
    if not match:
        raise ValueError(f"Unable to parse throughput string: {raw}")
    value = float(match.group("value"))
    unit = match.group("unit")
    scale = {"": 1.0, "k": 1e3, "M": 1e6, "G": 1e9}
    return value * scale.get(unit, 1.0)


def parse_line(line: str) -> Dict[str, float]:
    if not line.startswith("Tensor/") or "items_per_second=" not in line:
        return {}

    left, right = line.split("items_per_second=", maxsplit=1)
    tokens = left.strip().split()
    if len(tokens) < 6:
        return {}

    name = tokens[0]
    try:
        gpu_time_ns = float(tokens[1])
        cpu_time_ns = float(tokens[3])
        iterations = int(tokens[5])
    except ValueError:
        return {}

    throughput = parse_items_per_second(right.strip())

    segments = name.split("/")
    block_size = None
    n_value = None
    kernel_name = "/".join(segments[:4]) if len(segments) >= 4 else name

    for seg in segments:
        if seg.startswith("Block") and ":" not in seg:
            try:
                block_size = int(seg[len("Block"):])
            except ValueError:
                pass
        elif seg.startswith("N:"):
            try:
                n_value = int(seg.split(":")[1])
            except ValueError:
                pass

    if block_size is None or n_value is None:
        return {}

    return {
        "name": kernel_name,
        "block_size": block_size,
        "n": n_value,
        "gpu_time_ns": gpu_time_ns,
        "cpu_time_ns": cpu_time_ns,
        "iterations": iterations,
        "items_per_second": throughput,
    }


def load_records(path: Path) -> List[Dict[str, float]]:
    records: List[Dict[str, float]] = []
    with path.open() as fh:
        for line in fh:
            record = parse_line(line.strip())
            if record:
                records.append(record)
    if not records:
        raise RuntimeError(f"No benchmark records found in {path}")
    return records


def format_label(name: str, block_size: int) -> str:
    pretty = name.replace("Tensor/CUDA/", "")
    return f"{pretty} / Block {block_size}"


def plot(records: List[Dict[str, float]], output: Path) -> None:
    series: Dict[Tuple[str, int], List[Dict[str, float]]] = {}
    for rec in records:
        key = (rec["name"], rec["block_size"])
        series.setdefault(key, []).append(rec)

    plt.figure(figsize=(11, 6))
    for (name, block_size), recs in sorted(series.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        recs.sort(key=lambda r: r["n"])
        ns = [r["n"] for r in recs]
        throughput = [r["items_per_second"] for r in recs]
        linestyle = "--" if "FP32" in name else "-"
        plt.plot(ns, throughput, marker="o", linestyle=linestyle, label=format_label(name, block_size))

    plt.xscale("log", base=2)
    plt.yscale("log", base=10)
    plt.xlabel("Vector length (N)")
    plt.ylabel("Throughput (items/second)")
    plt.title("CUDA FP8 BlockVector Dot (manual kernel)")
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output)
    print(f"Saved plot to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CUDA benchmark throughput per block size.")
    parser.add_argument("input", type=Path, help="Path to benchmark output text.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tensor_cuda_fp8.png"),
        help="Path to save the generated plot (default: tensor_cuda_fp8.png).",
    )
    args = parser.parse_args()

    records = load_records(args.input)
    plot(records, args.output)


if __name__ == "__main__":
    main()
