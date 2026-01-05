import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load data
df = pd.read_csv("output/outTensorErr.csv", sep=";")
colors = plt.cm.tab10.colors

# styling
TITLE_SIZE = 30
AXIS_LABEL_SIZE = 28
TICK_LABEL_SIZE = 28
LEGEND_FONT_SIZE = 28

def plot_violin_by_N(df_subset, op_type, filename, title):
    block_sizes = sorted(df_subset[df_subset.Type == op_type].BlockSize.unique())
    Ns = sorted(df_subset[df_subset.Type == op_type].N.unique())
    # drop the smallest N panel to reduce clutter
    if len(Ns) > 4:
        Ns = sorted(Ns, reverse=True)
        del Ns[1]        # drop second-largest
        Ns = Ns[:4]
        Ns = sorted(Ns, reverse=False)
    fig, axes = plt.subplots(1, len(Ns), figsize=(4.8 * len(Ns), 5.8), sharey=True)
    if len(Ns) == 1:
        axes = [axes]

    for ax, N in zip(axes, Ns):
        for i, block in enumerate(block_sizes):
            subset = df_subset[
                (df_subset.Type == op_type) &
                (df_subset.N == N) &
                (df_subset.BlockSize == block)
            ].Error.values
            if len(subset) == 0:
                continue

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

            if "cmedians" in vp:
                vp["cmedians"].set_color("black")
                vp["cmedians"].set_linewidth(2)

            mean_val = np.mean(subset)
            ax.scatter(x_pos, mean_val, color="black", marker="x", s=50, zorder=3)

        ax.set_title(f"N = {N}", fontsize=TITLE_SIZE)
        ax.set_xticks(range(1, len(block_sizes) + 1))
        ax.set_xticklabels([f"B={b}" for b in block_sizes], fontsize=TICK_LABEL_SIZE)
        ax.set_yscale("log")
        ax.tick_params(
            axis="y",
            which="major",
            labelsize=TICK_LABEL_SIZE
        )

        ax.tick_params(
            axis="y",
            which="minor",
            labelsize=TICK_LABEL_SIZE
        )
        ax.grid(True, ls="--", alpha=0.3, linewidth=0.6)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)

    axes[0].set_ylabel("Relative L2 Error", fontsize=AXIS_LABEL_SIZE)

    handles = [
        plt.Line2D([0], [0], color=colors[i % len(colors)], lw=6, label=f"B={b}")
        for i, b in enumerate(block_sizes)
    ]
    fig.legend(handles=handles, title="Block Size", loc="upper right",
               ncol=len(block_sizes), frameon=False, fontsize=LEGEND_FONT_SIZE,
               title_fontsize=LEGEND_FONT_SIZE)
    fig.suptitle(
        r"$\bf{FP8\ error\ analysis}$" + f"\n{title}",
        fontsize=TITLE_SIZE,
        x=0.01,
        ha="left"
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    fig.savefig(filename)
    plt.close(fig)

# Plot one figure per distribution
for init_name, df_init in df.groupby("Initalisation"):
    plot_violin_by_N(
        df_init,
        op_type="Dot",
        filename=f"FP8_Error_Dot_{init_name}.pdf",
        title=f"FP8 Dot Product - {init_name} — Relative Scalar Error"
    )

    plot_violin_by_N(
        df_init,
        op_type="MatVec",
        filename=f"FP8_Error_MatVec_{init_name}.pdf",
        title=f"FP8 Matrix–Vector Multiply - {init_name} — Relative L2 Error"
    )
