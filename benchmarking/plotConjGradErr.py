import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# Configuration
# -------------------------------
CSV_PATH = "output/CGerrors.csv"
SUCCESS_THRESH = 1.0   # convergence definition
YMIN = 1e-6             # small positive number for log scale
YMAX = SUCCESS_THRESH

# FP32 range
YMIN_FP32 = 1e-9
YMAX_FP32 = 1e-5

# FP8 range (other block sizes)
YMIN_FP8 = 1e-2
YMAX_FP8 = 1.0



# -------------------------------
# Load data
# -------------------------------
df = pd.read_csv(CSV_PATH)

# Treat BlockSize=0 as FP32
block_sizes = sorted(df.BlockSize.unique())
kappas = sorted(df.Kappa.unique())

# Separate FP32 and other block sizes
fp32_df = df[df.BlockSize == 0]
other_df = df[df.BlockSize != 0]
other_block_sizes = sorted(other_df.BlockSize.unique())

colors = plt.cm.tab10.colors

# -------------------------------
# Plot FP32 in a separate figure
# -------------------------------
fig_fp32, ax_fp32 = plt.subplots(figsize=(4 + len(kappas)*0.5, 5.8))

for i, kappa in enumerate(kappas):
    subset = fp32_df[fp32_df.Kappa == kappa]
    errors = subset.Error.values
    successes = errors[errors < SUCCESS_THRESH]
    success_rate = len(successes) / len(errors) if len(errors) > 0 else 0.0

    x_pos = i + 1

    if len(successes) > 0:
        vp = ax_fp32.violinplot(
            [successes],
            positions=[x_pos],
            widths=0.65,
            showmeans=False,
            showmedians=True,
            showextrema=False
        )
        for pc in vp["bodies"]:
            pc.set_facecolor(colors[0])
            pc.set_edgecolor("black")
            pc.set_alpha(0.7)
    else:
        dummy_value = 1e-3
        vp = ax_fp32.violinplot(
            [[dummy_value]],
            positions=[x_pos],
            widths=0.65,
            showmeans=False,
            showmedians=False,
            showextrema=False
        )

    success_text_y = YMIN_FP32 / 1.8 # slightly below the lowest log-scale value

    ax_fp32.text(
        x_pos,
        success_text_y,
        f"Success: {int(success_rate * 100)}%",
        ha="center",
        va="top",
        fontsize=9
    )

ax_fp32.set_title("FP32", fontsize=12)
ax_fp32.set_xticks(range(1, len(kappas) + 1))
ax_fp32.set_xticklabels([f"κ={k}" for k in kappas])
ax_fp32.set_yscale("log")
ax_fp32.set_ylim(YMIN_FP32, YMAX_FP32)
ax_fp32.set_ylabel("Relative L2 Error (successful runs only)")
ax_fp32.grid(True, ls="--", alpha=0.4)

# Save FP32 figure as a separate PNG
fig_fp32.savefig("FP32_CGerrors.png", dpi=300)

# -------------------------------
# Plot other BlockSizes in main figure
# -------------------------------
num_kappas = len(kappas)
fig, axes = plt.subplots(
    1, num_kappas,
    figsize=(3.6 * num_kappas, 5.8),
    sharey=True
)
if num_kappas == 1:
    axes = [axes]

for ax, kappa in zip(axes, kappas):
    for i, block in enumerate(other_block_sizes):
        subset = other_df[
            (other_df.Kappa == kappa) &
            (other_df.BlockSize == block)
        ]
        errors = subset.Error.values
        successes = errors[errors < SUCCESS_THRESH]
        success_rate = len(successes) / len(errors) if len(errors) > 0 else 0.0

        x_pos = i + 1

        if len(successes) > 0:
            vp = ax.violinplot(
                [successes],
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
        else:
            dummy_value = 1e-3
            vp = ax.violinplot(
                [[dummy_value]],
                positions=[x_pos],
                widths=0.65,
                showmeans=False,
                showmedians=False,
                showextrema=False
            )

        success_text_y = YMIN_FP8 / 1.3 # slightly below the lowest log-scale value

        ax.text(
            x_pos,
            success_text_y,
            f"Success: {int(success_rate * 100)}%",
            ha="center",
            va="top",
            fontsize=9
    )


    ax.set_title(f"κ = {kappa}", fontsize=11)
    ax.set_xticks(range(1, len(other_block_sizes) + 1))
    ax.set_xticklabels([f"B={b}" for b in other_block_sizes])
    ax.set_yscale("log")
    ax.set_ylim(YMIN_FP8, YMAX_FP8)    
    ax.grid(True, ls="--", alpha=0.4)


# Legend
handles = [
    plt.Line2D(
        [0], [0],
        color=colors[i % len(colors)],
        lw=6,
        label=f"B={b}"
    )
    for i, b in enumerate(other_block_sizes)
]

fig.legend(
    handles=handles,
    title="Block Size",
    loc="upper right",
    frameon=False
)

fig.suptitle(
    "FP8 Conjugate Gradient Accuracy and Stability",
    fontsize=14,
    y=0.98
)

fig.text(
    0.5, 0.92,
    f"Success = Relative L2 Error < {SUCCESS_THRESH}",
    ha="center",
    fontsize=10
)

fig.subplots_adjust(
    top=0.86,
    bottom=0.22,
    left=0.06,
    right=0.96,
    wspace=0.25
)

# Save main figure as PNG
fig.savefig("FP8_CGerrors.png", dpi=300)

plt.show()
