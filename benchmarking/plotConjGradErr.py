import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# Configuration / Styling
# -------------------------------
CSV_PATH = "output/outConjGradErr.csv"
SUCCESS_THRESH = 1.0

colors = plt.cm.tab10.colors
TITLE_SIZE = 30
AXIS_LABEL_SIZE = 28
TICK_LABEL_SIZE = 28
LEGEND_FONT_SIZE = 28

YMIN_ERROR_FP8 = 1e-2
YMAX_ERROR_FP8 = 1.0

# -------------------------------
# Load data
# -------------------------------
df = pd.read_csv(CSV_PATH)
df = df[df.Kappa < 16]

fp32_df = df[df.BlockSize == -1]
other_df = df[df.BlockSize != -1]
other_block_sizes = sorted(other_df.BlockSize.unique())
kappas = sorted(other_df.Kappa.unique())

# -------------------------------
# Helper function
# -------------------------------
def compute_success_rate(errors, thresh=SUCCESS_THRESH):
    if len(errors) == 0:
        return 0.0
    return len(errors[errors < thresh]) / len(errors)

# -------------------------------
# Plot: Percentage Converged
# -------------------------------
fig_conv, axes_conv = plt.subplots(1, len(kappas), figsize=(4.8 * len(kappas), 5.8), sharey=True)
if len(kappas) == 1:
    axes_conv = [axes_conv]

for ax, kappa in zip(axes_conv, kappas):
    for i, block in enumerate(other_block_sizes):
        subset = other_df[(other_df.Kappa == kappa) & (other_df.BlockSize == block)]
        success_rate = compute_success_rate(subset.Error.values)

        ax.bar(i + 1, success_rate * 100, color=colors[i % len(colors)], alpha=0.7)


    ax.set_title(f"κ = {kappa}", fontsize=TITLE_SIZE)
    ax.set_xticks(range(1, len(other_block_sizes) + 1))
    ax.set_xticklabels([f"B={b}" for b in other_block_sizes], fontsize=TICK_LABEL_SIZE)
    ax.grid(True, ls="--", alpha=0.3, linewidth=0.6)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)

axes_conv[0].set_ylabel("Percentage [%]", fontsize=AXIS_LABEL_SIZE)

handles = [
    plt.Line2D([0], [0], color=colors[i % len(colors)], lw=6, label=f"B={b}")
    for i, b in enumerate(other_block_sizes)
]
fig_conv.legend(handles=handles, title="Block Size", loc="upper right",
                ncol=len(other_block_sizes), frameon=False,
                fontsize=LEGEND_FONT_SIZE, title_fontsize=LEGEND_FONT_SIZE)

fig_conv.suptitle(
    r"$\bf{FP8\ Conjugate\ Gradient,\ Matrix\ Size\ 512x512}$" + "\nPercentage of runs that did not diverge (relative L2 error < 1)",
    fontsize=TITLE_SIZE,
    x=0.01,
    ha="left"
)
fig_conv.tight_layout(rect=[0, 0.05, 1, 0.93])
fig_conv.savefig("FP8_CG_percentage_converged.pdf")
plt.close(fig_conv)

# -------------------------------
# Plot: Relative L2 Error
# -------------------------------
fig_err, axes_err = plt.subplots(1, len(kappas), figsize=(4.8 * len(kappas), 5.8), sharey=True)
if len(kappas) == 1:
    axes_err = [axes_err]

for ax, kappa in zip(axes_err, kappas):
    for i, block in enumerate(other_block_sizes):
        subset = other_df[(other_df.Kappa == kappa) & (other_df.BlockSize == block)]
        errors = subset.Error.values
        if len(errors) > 0:
            vp = ax.violinplot(
                [errors],
                positions=[i + 1],
                widths=0.65,
                showmeans=False,
                showmedians=True,
                showextrema=False
            )
            for pc in vp["bodies"]:
                pc.set_facecolor(colors[i % len(colors)])
                pc.set_edgecolor("black")
                pc.set_alpha(0.7)
            vp["cmedians"].set_color("black")
            vp["cmedians"].set_linewidth(2)

            mean_val = np.mean(errors)
            ax.scatter(i + 1, mean_val, color="black", marker="x", s=50, zorder=3)
        else:
            ax.violinplot([[YMIN_ERROR_FP8]], positions=[i + 1], widths=0.65,
                          showmeans=False, showmedians=False, showextrema=False)

    ax.set_title(f"κ = {kappa}", fontsize=TITLE_SIZE)
    ax.set_xticks(range(1, len(other_block_sizes) + 1))
    ax.set_xticklabels([f"B={b}" for b in other_block_sizes], fontsize=TICK_LABEL_SIZE)
    ax.set_yscale("log")
    ax.set_ylim(YMIN_ERROR_FP8, YMAX_ERROR_FP8)
    ax.grid(True, ls="--", alpha=0.3, linewidth=0.6)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)

axes_err[0].set_ylabel("Relative L2 Error", fontsize=AXIS_LABEL_SIZE)

handles = [
    plt.Line2D([0], [0], color=colors[i % len(colors)], lw=6, label=f"B={b}")
    for i, b in enumerate(other_block_sizes)
]
fig_err.legend(handles=handles, title="Block Size", loc="upper right",
               ncol=len(other_block_sizes), frameon=False,
               fontsize=LEGEND_FONT_SIZE, title_fontsize=LEGEND_FONT_SIZE)

fig_err.suptitle(
    r"$\bf{FP8\ Conjugate\ Gradient,\ Matrix\ Size\ 512x512}$" + "\nRelative L2 Error",
    fontsize=TITLE_SIZE,
    x=0.01,
    ha="left"
)
fig_err.tight_layout(rect=[0, 0.05, 1, 0.93])
fig_err.savefig("FP8_CG_error_distribution.pdf")
plt.close(fig_err)
