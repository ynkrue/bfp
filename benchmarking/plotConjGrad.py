import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# Configuration
# -------------------------------
CSV_PATH = "output/CGerrors.csv"
SUCCESS_THRESH = 1.0

# -------------------------------
# Load data
# -------------------------------
df = pd.read_csv(CSV_PATH)
kappas = sorted(df.Kappa.unique())
fp8_blocks = sorted([b for b in df.BlockSize.unique() if b != 0])
fp32_blocks = [0] if 0 in df.BlockSize.unique() else []

colors = plt.cm.tab10.colors

# -------------------------------
# Create 2-row subplots
# -------------------------------
num_kappas = len(kappas)
fig, axes = plt.subplots(
    2, num_kappas,
    figsize=(3.6 * num_kappas, 8),
    sharex=True
)

if num_kappas == 1:
    axes = axes.reshape(2,1)

# -------------------------------
# Determine shared y-limits for each row
# -------------------------------
# -------------------------------
# Determine shared y-limits for each row
# -------------------------------
# FP8 row: cap max at 10^1
fp8_errors = df[df.BlockSize != 0].Error.values
fp8_min = fp8_errors[fp8_errors > 0].min()
fp8_max = 1.0   # override to 10^0

# FP32 row
fp32_errors = df[df.BlockSize == 0].Error.values
fp32_min = fp32_errors[fp32_errors > 0].min()
fp32_max = fp32_errors.max()


# -------------------------------
# Plot FP8 (top row)
# -------------------------------
for col, kappa in enumerate(kappas):
    ax = axes[0, col]

    for i, block in enumerate(fp8_blocks):
        subset = df[(df.Kappa == kappa) & (df.BlockSize == block)]
        errors = subset.Error.values
        successes = errors[errors < SUCCESS_THRESH]
        x_pos = i + 1

        if len(successes) > 0:
            vp = ax.violinplot([successes], positions=[x_pos], widths=0.65,
                               showmeans=False, showmedians=True, showextrema=False)
            for pc in vp['bodies']:
                pc.set_facecolor(colors[i % len(colors)])
                pc.set_edgecolor("black")
                pc.set_alpha(0.7)

        # Success annotation
        success_rate = len(successes)/len(errors) if len(errors) > 0 else 0.0
        ax.text(x_pos, fp8_min*1.5, f"{int(success_rate*100)}%", ha='center', va='bottom', fontsize=9)

    # X-axis formatting
    ax.set_xticks(range(1, len(fp8_blocks)+1))
    ax.set_xticklabels([f"B={b}" for b in fp8_blocks])
    ax.set_yscale("log")
    ax.set_ylim(fp8_min*0.8, fp8_max*1.2)
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.set_title(f"κ = {kappa}", fontsize=11)
    if col == 0:
        ax.set_ylabel("Relative L2 Error (FP8)")
    else:
        ax.set_yticklabels([])  # hide y-axis numbers

# -------------------------------
# Plot FP32 (bottom row)
# -------------------------------
for col, kappa in enumerate(kappas):
    ax = axes[1, col]

    for i, block in enumerate(fp32_blocks):
        subset = df[(df.Kappa == kappa) & (df.BlockSize == block)]
        errors = subset.Error.values
        successes = errors[errors < SUCCESS_THRESH]
        x_pos = i + 1

        if len(successes) > 0:
            vp = ax.violinplot([successes], positions=[x_pos], widths=0.65,
                               showmeans=False, showmedians=True, showextrema=False)
            for pc in vp['bodies']:
                pc.set_facecolor(colors[i % len(colors)])
                pc.set_edgecolor("black")
                pc.set_alpha(0.7)

        # Success annotation
        success_rate = len(successes)/len(errors) if len(errors) > 0 else 0.0
        ax.text(x_pos, fp32_min*1.5, f"{int(success_rate*100)}%", ha='center', va='bottom', fontsize=9)

    ax.set_xticks(range(1, len(fp32_blocks)+1))
    ax.set_xticklabels(["FP32"])
    ax.set_yscale("log")
    ax.set_ylim(fp32_min*0.8, fp32_max*1.2)
    ax.grid(True, which="both", ls="--", alpha=0.4)
    if col == 0:
        ax.set_ylabel("Relative L2 Error (FP32)")
    else:
        ax.set_yticklabels([])  # hide y-axis numbers

# -------------------------------
# Legend
# -------------------------------
handles = [plt.Line2D([0],[0], color=colors[i % len(colors)], lw=6, label=f"B={b}") for i,b in enumerate(fp8_blocks)]
handles.append(plt.Line2D([0],[0], color=colors[0], lw=6, label="FP32"))
fig.legend(handles=handles, title="Block Size", loc="upper right", frameon=False)

# -------------------------------
# Titles & layout
# -------------------------------
fig.suptitle("FP8 and FP32 Conjugate Gradient Accuracy and Stability", fontsize=14, y=0.98)
fig.subplots_adjust(top=0.88, bottom=0.18, left=0.08, right=0.96, hspace=0.25)

plt.show()
