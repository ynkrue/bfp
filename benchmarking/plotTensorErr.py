import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# Load data
# -------------------------------
df = pd.read_csv("output/outTensorErr.csv")

block_sizes = sorted(df.BlockSize.unique())
colors = plt.cm.tab10.colors

# -------------------------------
# Plot helper
# -------------------------------
def plot_violin_for_type(df, op_type, filename):
    fig, ax = plt.subplots(figsize=(4.5, 5.8))

    for i, block in enumerate(block_sizes):
        subset = df[
            (df.Type == op_type) &
            (df.BlockSize == block)
        ].Error.values

        x_pos = i + 1

        vp = ax.violinplot(
            [subset],
            positions=[x_pos],
            widths=0.65,
            showmeans=False,
            showmedians=True,
            showextrema=False
        )

        for pc in vp["bodies"]:
            pc.set_facecolor(colors[i % len(colors)])
            pc.set_edgecolor("black")
            pc.set_alpha(0.7)

    ax.set_title(op_type, fontsize=12)
    ax.set_xticks(range(1, len(block_sizes) + 1))
    ax.set_xticklabels([f"B={b}" for b in block_sizes])
    ax.set_yscale("log")
    ax.set_ylabel("Relative L2 Error")
    ax.grid(True, ls="--", alpha=0.4)

    # Legend
    handles = [
        plt.Line2D(
            [0], [0],
            color=colors[i % len(colors)],
            lw=6,
            label=f"B={b}"
        )
        for i, b in enumerate(block_sizes)
    ]

    ax.legend(
        handles=handles,
        title="Block Size",
        frameon=False
    )

    fig.tight_layout()
    fig.savefig(filename)


# -------------------------------
# Generate figures
# -------------------------------
plot_violin_for_type(df, "Dot",    "FP8_Error_Dot.svg")
plot_violin_for_type(df, "MatVec", "FP8_Error_MatVec.svg")
