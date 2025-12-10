#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt

ITEMS_PER_SECOND_RE = re.compile(r"(?P<value>[0-9.]+)(?P<unit>[kMGT]?)/s")
LINE_RE = re.compile(
    r"""
    ^(?P<name>\S+)\s+
    (?P<gpu>[0-9.]+)\s+ns\s+
    (?P<cpu>[0-9.]+)\s+ns\s+
    (?P<iters>[0-9]+)\s+
    items_per_second=(?P<ips>[0-9.]+[kMGT]?/s)
    $
    """,
    re.VERBOSE,
)
BLOCK_RE = re.compile(r"^Block:?(\d+)$")


def parse_items_per_second(raw: str) -> float:
    match = ITEMS_PER_SECOND_RE.match(raw)
    if not match:
        raise ValueError(f"Unable to parse throughput string: {raw}")
    value = float(match.group("value"))
    scale = {"": 1.0, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
    return value * scale[match.group("unit")]


def extract_kernel_name(segments: List[str]) -> str:
    for idx, seg in enumerate(segments):
        if seg.startswith("N:") or seg.isdigit() or BLOCK_RE.match(seg):
            return "/".join(segments[:idx])
    return "/".join(segments)


def extract_block_size(segments: Iterable[str]) -> Optional[int]:
    for seg in segments:
        match = BLOCK_RE.match(seg)
        if match:
            return int(match.group(1))
    return None


def extract_length(segments: Iterable[str]) -> Optional[int]:
    for seg in segments:
        if seg.startswith("N:"):
            try:
                return int(seg.split(":", 1)[1])
            except ValueError:
                continue
        if seg.isdigit():
            return int(seg)
    return None


def parse_line(line: str) -> Optional[Dict[str, float]]:
    match = LINE_RE.match(line.strip())
    if not match:
        return None

    name = match.group("name")
    segments = name.split("/")
    record = {
        "name": extract_kernel_name(segments),
        "block_size": extract_block_size(segments),
        "n": extract_length(segments),
        "gpu_time_ns": float(match.group("gpu")),
        "cpu_time_ns": float(match.group("cpu")),
        "iterations": int(match.group("iters")),
        "items_per_second": parse_items_per_second(match.group("ips")),
    }
    if record["n"] is None:
        return None
    return record


def load_records(path: Path) -> List[Dict[str, float]]:
    records: List[Dict[str, float]] = []
    with path.open() as fh:
        for line in fh:
            rec = parse_line(line)
            if rec:
                records.append(rec)
    if not records:
        raise RuntimeError(f"No benchmark records found in {path}")
    return records


def plot(records: List[Dict[str, float]], output: Path) -> None:
    block_series: Dict[Tuple[str, int], List[Dict[str, float]]] = defaultdict(list)
    baseline: List[Dict[str, float]] = []

    for rec in records:
        name = rec["name"]
        if rec["block_size"] is not None and "BlockVector" in name:
            block_series[(name, int(rec["block_size"]))].append(rec)
        elif name.endswith("CuBlas"):
            baseline.append(rec)

    if not block_series:
        raise RuntimeError("No BlockVector benchmark entries found.")

    plt.figure(figsize=(11, 6))
    for (name, block_size), recs in sorted(block_series.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        recs.sort(key=lambda r: r["n"])
        ns = [r["n"] for r in recs]
        throughput = [r["items_per_second"] for r in recs]
        label = f"{name.split('/')[-2]} (Block {block_size})"
        plt.plot(ns, throughput, marker="o", label=label)

    if baseline:
        baseline.sort(key=lambda r: r["n"])
        ns = [r["n"] for r in baseline]
        throughput = [r["items_per_second"] for r in baseline]
        plt.plot(
            ns,
            throughput,
            color="black",
            linestyle="--",
            linewidth=2,
            label="FP32 BasicVector (cuBLAS)",
        )

    plt.xscale("log", base=2)
    plt.yscale("log", base=10)
    plt.xlabel("Vector length (N)")
    plt.ylabel("Throughput (items/second)")
    plt.title("CUDA Dot Product Throughput by Block Size")
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output)
    print(f"Saved plot to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CUDA benchmark throughput per block size.")
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path("output/bench.txt"),
        help="Path to benchmark output text (default: output/bench.txt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cuda_dot.png"),
        help="Path to save the generated plot (default: cuda_dot.png).",
    )
    args = parser.parse_args()

    records = load_records(args.input)
    plot(records, args.output)


if __name__ == "__main__":
    main()
