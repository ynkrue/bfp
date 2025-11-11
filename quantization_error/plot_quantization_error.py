import matplotlib.pyplot as plt
import numpy as np
import os
import re

def read_error_file(filepath):
    errors = []
    metadata = {}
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
                    error = float(parts[1])
                    errors.append(abs(error))  # Take absolute value of the error
    return np.array(errors), metadata

def plot_grouped_bar_chart_by_range(filepaths, labels, ranges, title, output_file):
    num_ranges = len(ranges)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for ax, range_desc in zip(axes.flatten(), ranges):
        x = np.arange(2)  # Two groups: MaxAbs and L2Norm
        width = 0.35  # Bar width

        means = {label: [] for label in labels}
        for filepath, label in zip(filepaths, labels):
            range_file = filepath.format(range=range_desc)
            errors, _ = read_error_file(range_file)
            means[label].append(np.mean(errors))

        ax.bar(x - width / 2, [means["MaxAbs Scale Only"][0], means["L2Norm Scale Only"][0]], width, label="Scale Only", color="blue", alpha=0.7)
        ax.bar(x + width / 2, [means["MaxAbs Scale Bias"][0], means["L2Norm Scale Bias"][0]], width, label="Scale Bias", color="orange", alpha=0.7)

        ax.set_title(f"Range: {range_desc}")
        ax.set_xticks(x)
        ax.set_xticklabels(["MaxAbs", "L2Norm"])
        ax.set_ylabel("Mean Absolute Quantization Error")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.6)

    plt.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_file)
    plt.show()

def plot_error_distributions_by_range(filepaths, labels, ranges, title, output_file):
    num_ranges = len(ranges)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for ax, range_desc in zip(axes.flatten(), ranges):
        for filepath, label in zip(filepaths, labels):
            range_file = filepath.format(range=range_desc)
            errors, metadata = read_error_file(range_file)
            weights = np.ones_like(errors) / len(errors)  # Normalize the histogram
            ax.hist(errors, bins=50, histtype='step', linewidth=2,
                    label=f"{label}", weights=weights)
        ax.set_title(f"Range: {range_desc}")
        ax.set_ylabel("Density")
        ax.legend(frameon=True, shadow=True, fontsize="medium")
        ax.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_file)
    plt.show()

def main():
    base_dir = "../build"
    ranges = ["[-1, 1]", "[-10, 10]", "[-100, 100]", "[-1000, 1000]"]
    filepaths = [
        os.path.join(base_dir, "MaxAbs_ScaleOnlyError_{range}.txt"),
        os.path.join(base_dir, "MaxAbs_ScaleBiasError_{range}.txt"),
        os.path.join(base_dir, "L2Norm_ScaleOnlyError_{range}.txt"),
        os.path.join(base_dir, "L2Norm_ScaleBiasError_{range}.txt")
    ]
    labels = [
        "MaxAbs Scale Only",
        "MaxAbs Scale Bias",
        "L2Norm Scale Only",
        "L2Norm Scale Bias"
    ]

    # Plot grouped bar chart with subplots for each range
    plot_grouped_bar_chart_by_range(
        filepaths,
        labels,
        ranges,
        "Mean Quantization Error Comparison by Range",
        "Quantization_Error_Grouped_Bar_Chart_By_Range.png"
    )

    # Plot error distributions with subplots for each range
    plot_error_distributions_by_range(
        filepaths,
        labels,
        ranges,
        "Quantization Error Distributions by Range",
        "Quantization_Error_Distributions_By_Range.png"
    )

if __name__ == "__main__":
    main()
