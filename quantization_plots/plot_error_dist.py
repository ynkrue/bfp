import os
import re
import numpy as np
import matplotlib.pyplot as plt


# apply a clean seaborn style for better defaults
plt.style.use('seaborn-whitegrid')
# make all text a bit larger
import matplotlib as mpl
mpl.rcParams.update({'font.size': 14})
from matplotlib.lines import Line2D


def read_error_file(path):
    """Read error values from file (second column)."""
    vals = []
    try:
        with open(path, 'r') as f:
            for line in f:
                if line.startswith('#'):
                    continue
                parts = line.strip().split(',')
                if len(parts) != 2:
                    continue
                try:
                    v = float(parts[1])
                    if np.isfinite(v):
                        vals.append(v)
                except ValueError:
                    continue
    except FileNotFoundError:
        return np.array([])
    return np.array(vals)


def discover_files_by_pattern(base_dir, pattern):
    """Discover files matching a regex pattern."""
    found = {}
    try:
        for fname in os.listdir(base_dir):
            m = pattern.match(fname)
            if m:
                quant_policy = m.group(1)
                method = m.group(2)
                range_tok = m.group(3)
                found.setdefault(range_tok, []).append(
                    (quant_policy, method, os.path.join(base_dir, fname))
                )
    except FileNotFoundError:
        pass
    return found


def plot_error_distributions(base_dir, pattern, title_prefix, xlabel, out_file, 
                            block_size=32, vector_length=32768, log_x=False):
    """Generic function to plot error distributions."""
    groups = discover_files_by_pattern(base_dir, pattern)
    if not groups:
        print(f'No files found matching pattern in {base_dir}')
        return

    n = len(groups)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes_flat = np.atleast_1d(axes).flatten()

    # collect unique legend entries (label -> (color, linestyle))
    legend_items = {}

    for i, (range_tok, files) in enumerate(sorted(groups.items())):
        # place subplots in reverse order
        ax = axes_flat[n - 1 - i]
        
        # color per quantization policy, linestyle per method
        policies = sorted({q for q, _, _ in files})
        cmap = plt.get_cmap('tab10' if len(policies) <= 10 else 'tab20')
        color_map = {p: cmap(idx % cmap.N) for idx, p in enumerate(policies)}

        for quant_policy, method, path in sorted(files):
            vals = read_error_file(path)
            if vals.size == 0:
                continue
            
            if log_x:
                vals = vals[vals > 1e-10]
                if vals.size == 0:
                    continue
            
            weights = np.ones_like(vals) / len(vals)
            method_label = 'Scale' if method == 'ScaleOnly' else 'Scale+Bias'
            label = f"{quant_policy} ({method_label})"

            color = color_map.get(quant_policy)
            linestyle = '-' if method == 'ScaleOnly' else '--'
            # register legend entry (preserve first-seen order)
            legend_items.setdefault(label, (color, linestyle))
            # reduced linewidth and slightly higher alpha for clarity
            if log_x:
                log_bins = np.logspace(np.log10(vals.min()), np.log10(vals.max()), 50)
                ax.hist(vals, bins=log_bins, weights=weights, 
                       histtype='step', linewidth=1.6, linestyle=linestyle,
                       color=color, label=label, alpha=0.9)
            else:
                ax.hist(vals, bins=50, weights=weights, 
                       histtype='step', linewidth=1.6, linestyle=linestyle,
                       color=color, label=label, alpha=0.9)
        
        ax.set_title(range_tok, fontsize=12)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        if log_x:
            ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', labelsize=10)
        # if i == 0:
        # if i - n + 1 == 0:
        #     ax.legend(fontsize=10, loc='best')

    # hide any unused subplot axes
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    # build proxies and place single legend at the right outside the subplots
    proxies = [Line2D([0], [0], color=c, linestyle=ls, linewidth=1.6) 
               for (c, ls) in legend_items.values()]
    labels = list(legend_items.keys())
    # place legend to the right outside the subplots
    fig.legend(proxies, labels, fontsize=12, loc='center right',
               bbox_to_anchor=(0.99, 0.5), bbox_transform=fig.transFigure)

    plt.suptitle(f'{title_prefix} (n={vector_length}, block={block_size})', fontsize=16)
    # leave room on the right for the external legend
    plt.tight_layout(rect=[0, 0, 0.78, 0.97])
    plt.savefig(out_file, dpi=150)
    print(f'Saved {out_file}')
    plt.show()


def plot_matvec_error_distributions(base_dir, pattern, title_prefix, xlabel, out_file,
                                   block_size=32, n_rows=2048, n_cols=2048, log_x=False):
    """Plot matrix-vector error distributions."""
    groups = discover_files_by_pattern(base_dir, pattern)
    if not groups:
        print(f'No files found matching pattern in {base_dir}')
        return

    n = len(groups)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes_flat = np.atleast_1d(axes).flatten()

    # collect unique legend entries (label -> (color, linestyle))
    legend_items = {}

    for i, (range_tok, files) in enumerate(sorted(groups.items())):
        # place subplots in reverse order
        ax = axes_flat[n - 1 - i]
        
        # color per quantization policy, linestyle per method
        policies = sorted({q for q, _, _ in files})
        cmap = plt.get_cmap('tab10' if len(policies) <= 10 else 'tab20')
        color_map = {p: cmap(idx % cmap.N) for idx, p in enumerate(policies)}

        for quant_policy, method, path in sorted(files):
            vals = read_error_file(path)
            if vals.size == 0:
                continue
            
            if log_x:
                vals = vals[vals > 1e-10]
                if vals.size == 0:
                    continue
            
            weights = np.ones_like(vals) / len(vals)
            method_label = 'Scale' if method == 'ScaleOnly' else 'Scale+Bias'
            label = f"{quant_policy} ({method_label})"

            color = color_map.get(quant_policy)
            linestyle = '-' if method == 'ScaleOnly' else '--'
            # register legend entry (preserve first-seen order)
            legend_items.setdefault(label, (color, linestyle))
            # reduced linewidth and slightly higher alpha for clarity
            if log_x:
                log_bins = np.logspace(np.log10(vals.min()), np.log10(vals.max()), 50)
                ax.hist(vals, bins=log_bins, weights=weights, 
                       histtype='step', linewidth=1.6, linestyle=linestyle,
                       color=color, label=label, alpha=0.9)
            else:
                ax.hist(vals, bins=50, weights=weights, 
                       histtype='step', linewidth=1.6, linestyle=linestyle,
                       color=color, label=label, alpha=0.9)
        
        ax.set_title(range_tok, fontsize=12)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        if log_x:
            ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', labelsize=10)
        # if i == 0:
        # if i - n + 1 == 0:
        #     ax.legend(fontsize=10, loc='best')

    # hide any unused subplot axes
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    # build proxies and place single legend at the right outside the subplots
    proxies = [Line2D([0], [0], color=c, linestyle=ls, linewidth=1.6) 
               for (c, ls) in legend_items.values()]
    labels = list(legend_items.keys())
    # place legend to the right outside the subplots
    fig.legend(proxies, labels, fontsize=12, loc='center right',
               bbox_to_anchor=(0.99, 0.5), bbox_transform=fig.transFigure)

    plt.suptitle(f'{title_prefix} (n={n_cols}, block={block_size})', fontsize=16)
    # leave room on the right for the external legend
    plt.tight_layout(rect=[0, 0, 0.78, 0.97])
    plt.savefig(out_file, dpi=150)
    print(f'Saved {out_file}')
    plt.show()


if __name__ == '__main__':
    base_dir = os.path.join(os.path.dirname(__file__), '../build')
    base_dir = os.path.normpath(base_dir)
    
    # Parameters from C++ tests
    block_size = 32
    vec_length = 2 << 14  # 32768
    n_rows = 2048
    n_cols = 2048
    
    # Patterns matching C++ output files
    quantization_pattern = re.compile(
        r'^(ScaledMaxAbs|MaxAbs|L2Norm|Pow2MaxAbs)_(ScaleOnly|ScaleBias)_(.+)\.txt$'
    )
    dot_pattern = re.compile(
        r'^(ScaledMaxAbs|MaxAbs|L2Norm|Pow2MaxAbs)_DotError_(ScaleOnly|ScaleBias)_(.+)\.txt$'
    )
    matvec_pattern = re.compile(
        r'^(ScaledMaxAbs|MaxAbs|L2Norm|Pow2MaxAbs)_MatVecError_(ScaleOnly|ScaleBias)_(.+)\.txt$'
    )
    
    # Plot quantization errors
    plot_error_distributions(
        base_dir, quantization_pattern, 'Relative Quantization Error', 'Relative L2 Error',
        'Quantization_RelL2_Distributions.png', block_size, vec_length
    )
    
    # Plot dot product errors
    plot_error_distributions(
        base_dir, dot_pattern, 'Dot Product', 'Relative L2 Error',
        'DotProduct_Error_Distributions_LogX.png', block_size, vec_length, log_x=True
    )
    # plot_error_distributions(
    #     base_dir, dot_pattern, 'Dot Product', 'Relative L2 Error',
    #     'DotProduct_Error_Distributions_LinearX.png', block_size, vec_length, log_x=False
    # )
    
    # Plot matrix-vector errors
    plot_matvec_error_distributions(
        base_dir, matvec_pattern, 'Matrix-Vector', 'Relative L2 Error',
        'MatVec_Error_Distributions_LogX.png', block_size, n_rows, n_cols, log_x=True
    )
    # plot_matvec_error_distributions(
    #     base_dir, matvec_pattern, 'Matrix-Vector', 'Relative L2 Error',
    #     'MatVec_Error_Distributions_LinearX.png', block_size, n_rows, n_cols, log_x=False
    # )
