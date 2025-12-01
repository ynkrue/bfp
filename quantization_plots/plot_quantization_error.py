import matplotlib.pyplot as plt
import numpy as np
import os
import re

def read_error_file(filepath):
    errors = []
    metadata = {}
    try:
        with open(filepath, 'r') as file:
            for line in file:
                if line.startswith("#"):
                    # Extract metadata
                    key_value = re.match(r"# (.+): (.+)", line.strip())
                    if key_value:
                        metadata[key_value.group(1)] = key_value.group(2)
                else:
                    parts = line.strip().split(",")
                    if len(parts) == 2:
                        val_str = parts[1].strip()
                        try:
                            error = float(val_str)
                            # Discard NaN/-nan and infinite values
                            if np.isfinite(error):
                                errors.append(abs(error))  # Take absolute value of the error
                            else:
                                # skip non-finite entries
                                continue
                        except ValueError:
                            continue
    except FileNotFoundError:
        # Missing file -> return empty errors so plotting can skip gracefully
        return np.array([]), metadata
    return np.array(errors), metadata

def plot_grouped_bar_chart_by_range(filepaths, labels, ranges, title, output_file):
    num_ranges = len(ranges)
    if num_ranges == 0:
        return
    import math
    cols = int(math.ceil(math.sqrt(num_ranges)))
    rows = int(math.ceil(num_ranges / cols))
    # increase subplot height: rows * 4 (was rows * 3)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if isinstance(axes, np.ndarray):
        axes_flat = axes.flatten()
    else:
        axes_flat = [axes]

    # Derive method names from labels (strip trailing " Scale" / " Scale Bias")
    method_names = []
    for lab in labels:
        m = re.sub(r' (Scale|Scale Bias)$', '', lab)
        if m not in method_names:
            method_names.append(m)

    for idx, ax in enumerate(axes_flat):
        if idx >= num_ranges:
            ax.set_visible(False)
            continue
        range_desc = ranges[idx]

        # Prepare arrays for each method: scale and scale_bias
        method_idx = {m: i for i, m in enumerate(method_names)}
        scale_vals = np.full(len(method_names), np.nan)
        scale_bias_vals = np.full(len(method_names), np.nan)

        # Fill values by reading corresponding files
        for filepath, label in zip(filepaths, labels):
            range_file = filepath.format(range=range_desc)
            errors, _ = read_error_file(range_file)
            mean_val = np.nan if errors.size == 0 else np.mean(errors)
            method = re.sub(r' (Scale|Scale Bias)$', '', label)
            mi = method_idx[method]
            if 'Scale Bias' in label:
                scale_bias_vals[mi] = mean_val
            else:
                scale_vals[mi] = mean_val

        x = np.arange(len(method_names))
        width = 0.35

        left = np.nan_to_num(scale_vals, nan=0.0)
        right = np.nan_to_num(scale_bias_vals, nan=0.0)

        ax.bar(x - width / 2, left, width, label="Scale", color="blue", alpha=0.7)
        ax.bar(x + width / 2, right, width, label="Scale Bias", color="orange", alpha=0.7)

        ax.set_title(f"{range_desc}")   # title adjusted to show descriptive token directly
        ax.set_xticks(x)
        ax.set_xticklabels(method_names, rotation=30)
        ax.set_ylabel("Mean Quantization Error")
        ax.set_yscale("log", base=2)
        # show legend only in first subplot
        if idx == 0:
            ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.6)

    plt.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_file)
    plt.show()

def plot_error_distributions_by_range(filepaths, labels, ranges, title, output_file):
    num_ranges = len(ranges)
    if num_ranges == 0:
        return
    import math
    cols = int(math.ceil(math.sqrt(num_ranges)))
    rows = int(math.ceil(num_ranges / cols))
    # increase subplot height: rows * 4 (was rows * 3)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if isinstance(axes, np.ndarray):
        axes_flat = axes.flatten()
    else:
        axes_flat = [axes]

    for idx, ax in enumerate(axes_flat):
        if idx >= num_ranges:
            ax.set_visible(False)
            continue
        range_desc = ranges[idx]
        for filepath, label in zip(filepaths, labels):
            range_file = filepath.format(range=range_desc)
            errors, metadata = read_error_file(range_file)
            if errors.size == 0:
                continue
            weights = np.ones_like(errors) / len(errors)  # Normalize the histogram
            ax.hist(errors, bins=50, histtype='step', linewidth=2,
                    label=f"{label}", weights=weights)
        ax.set_title(f"{range_desc}")   # title adjusted to show descriptive token directly
        ax.set_ylabel("Density")
        # show legend only in first subplot
        if idx == 0:
            ax.legend(frameon=True, shadow=True, fontsize="medium")
        ax.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_file)
    plt.show()

def discover_ranges(base_dir):
    """
    Discover unique descriptive tokens from filenames in base_dir matching the pattern
    '<Prefix>_<Something>Error_<token>.txt' for Prefix in (MaxAbs, L2Norm, Pow2MaxAbs).
    Returns a sorted list of tokens (lexicographic).
    """
    # match e.g. MaxAbs_ScaleError_someDescription.txt or MaxAbs_ScaleBiasError_someDescription.txt
    pattern = re.compile(r"^(?:MaxAbs|L2Norm|Pow2MaxAbs)_[^_]+Error_(.+)\.txt$")
    found = set()
    try:
        for fname in os.listdir(base_dir):
            m = pattern.match(fname)
            if m:
                found.add(m.group(1))
    except FileNotFoundError:
        found = set()

    # simple lexicographic sort for arbitrary descriptive tokens
    return sorted(found)

def main():
    base_dir = "../build"
    # Discover ranges dynamically from filenames in base_dir
    ranges = discover_ranges(base_dir)

    filepaths = [
        os.path.join(base_dir, "MaxAbs_ScaleError_{range}.txt"),
        os.path.join(base_dir, "MaxAbs_ScaleBiasError_{range}.txt"),
        os.path.join(base_dir, "L2Norm_ScaleError_{range}.txt"),
        os.path.join(base_dir, "L2Norm_ScaleBiasError_{range}.txt"),
        os.path.join(base_dir, "Pow2MaxAbs_ScaleError_{range}.txt"),
        os.path.join(base_dir, "Pow2MaxAbs_ScaleBiasError_{range}.txt"),
    ]
    labels = [
        "MaxAbs Scale",
        "MaxAbs Scale Bias",
        "L2Norm Scale",
        "L2Norm Scale Bias",
        "Pow2MaxAbs Scale",
        "Pow2MaxAbs Scale Bias",
    ]

    # Plot grouped bar chart with subplots for each range
    plot_grouped_bar_chart_by_range(
        filepaths,
        labels,
        ranges,
        "Mean Quantization Error",
        "Quantization_Error_Range.png"
    )

    # Plot error distributions with subplots for each range
    # plot_error_distributions_by_range(
    #     filepaths,
    #     labels,
    #     ranges,
    #     "Quantization Error Distributions",
    #     "Quantization_Error_Distributions.png"
    # )

if __name__ == "__main__":
    main()
