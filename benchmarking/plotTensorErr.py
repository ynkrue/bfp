import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# Load data
# -------------------------------
df = pd.read_csv("output/outTensorErr.csv")

colors = plt.cm.tab10.colors

# -------------------------------
# Plot helper
# -------------------------------
def plot_violin_by_N(df, op_type, filename, title):
    block_sizes = sorted(df[df.Type == op_type].BlockSize.unique())
    Ns = sorted(df[df.Type == op_type].N.unique())
    fig, axes = plt.subplots(
        1, len(Ns),
        figsize=(4.8 * len(Ns), 5.8),
        sharey=True
    )

    if len(Ns) == 1:
        axes = [axes]

    for ax, N in zip(axes, Ns):
        for i, block in enumerate(block_sizes):
            subset = df[
                (df.Type == op_type) &
                (df.N == N) &
                (df.BlockSize == block)
            ].Error.values
            
            if len(subset) == 0:
                continue

            x_pos = i + 1

            vp = ax.violinplot(
                [subset],
                positions=[x_pos],
                widths=0.65,
                showmeans=False,   # we will draw mean manually
                showmedians=True,
                showextrema=False
            )

            # Color the violin bodies
            for pc in vp["bodies"]:
                pc.set_facecolor(colors[i % len(colors)])
                pc.set_edgecolor("black")
                pc.set_alpha(0.7)

            # Style the median line as black
            if "cmedians" in vp:
                vp["cmedians"].set_color("black")
                vp["cmedians"].set_linewidth(2)

            # Draw the mean as a black "x"
            mean_val = np.mean(subset)
            ax.scatter(x_pos, mean_val, color="black", marker="x", s=50, zorder=3)


        
        ax.set_title(f"N = {N}", fontsize=11)
        ax.set_xticks(range(1, len(block_sizes) + 1))
        ax.set_xticklabels([f"B={b}" for b in block_sizes])
        ax.set_yscale("log")
        ax.grid(True, ls="--", alpha=0.4)

    axes[0].set_ylabel("Relative L2 Error")

    # Legend (shared)
    handles = [
        plt.Line2D(
            [0], [0],
            color=colors[i % len(colors)],
            lw=6,
            label=f"B={b}"
        )
        for i, b in enumerate(block_sizes)
    ]

    fig.legend(
        handles=handles,
        title="Block Size",
        loc="upper right",
        ncol=len(block_sizes),
        frameon=False
    )

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(filename)

# -------------------------------
# Generate figures
# -------------------------------
plot_violin_by_N(
    df,
    op_type="Dot",
    filename="FP8_Error_Dot.svg",
    title="FP8 Dot Product - Uniform(0,1) — Relative Scalar Error"
)

plot_violin_by_N(
    df,
    op_type="MatVec",
    filename="FP8_Error_MatVec.svg",
    title="FP8 Matrix–Vector Multiply - Uniform(0,1) — Relative L2 Error"
)
