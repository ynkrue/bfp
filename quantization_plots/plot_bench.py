#!/usr/bin/env python3
"""
Plot benchmark results from QuantizationBench output.
"""

import re
import argparse
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path


def parse_benchmark_line(line):
    """Parse a single benchmark result line."""
    # Pattern: Quantization/Algorithm/Implementation/BitWidth/Size Time CPU Iterations bytes_per_second=...
    pattern = r'Quantization/([^/]+)/([^/]+)/(\d+)/(\d+)\s+(\d+)\s+ns\s+(\d+)\s+ns\s+(\d+)\s+bytes_per_second=([0-9.]+)(Mi|Gi)/s'
    match = re.match(pattern, line)
    
    if match:
        algorithm = match.group(1)
        implementation = match.group(2)
        bit_width = int(match.group(3))
        size = int(match.group(4))
        time_ns = int(match.group(5))
        cpu_ns = int(match.group(6))
        iterations = int(match.group(7))
        throughput = float(match.group(8))
        unit = match.group(9)
        
        # Convert throughput to GB/s
        if unit == 'Mi':
            throughput_gbs = throughput / 1024.0
        else:  # Gi
            throughput_gbs = throughput
        
        return {
            'algorithm': algorithm,
            'implementation': implementation,
            'bit_width': bit_width,
            'size': size,
            'time_ns': time_ns,
            'cpu_ns': cpu_ns,
            'iterations': iterations,
            'throughput_gbs': throughput_gbs
        }
    return None


def parse_benchmark_file(filename):
    """Parse benchmark output file and return DataFrame."""
    results = []
    
    with open(filename, 'r') as f:
        for line in f:
            parsed = parse_benchmark_line(line)
            if parsed:
                results.append(parsed)
    
    return pd.DataFrame(results)


def sort_implementations(implementations):
    """Sort implementations so base methods come before bias variants."""
    # Define order for implementation types
    order = ['base', 'avx2', 'omp', 'avx2+omp', 'cu']
    sorted_impls = []
    for impl_type in order:
        if impl_type in implementations:
            sorted_impls.append(impl_type)
    # Add any remaining implementations
    for impl in implementations:
        if impl not in sorted_impls:
            sorted_impls.append(impl)
    return sorted_impls


def plot_implementation_comparison(df, output_dir):
    """Plot bar chart comparing implementations for each size."""
    sizes = sorted(df['size'].unique())  # Get all unique sizes
    
    for size in sizes:
        size_df = df[df['size'] == size]
        if len(size_df) == 0:
            continue
        
        fig, ax = plt.subplots(figsize=(16, 7))
        
        # Assign distinct color to each implementation
        impl_colors = {
            'base': np.array([0.3, 0.3, 0.3, 1.0]),      # Dark gray
            'avx2': np.array([0.2, 0.4, 0.8, 1.0]),      # Blue
            'omp': np.array([0.2, 0.7, 0.3, 1.0]),       # Green
            'avx2+omp': np.array([0.8, 0.5, 0.1, 1.0]),  # Orange
            'cu': np.array([0.8, 0.2, 0.2, 1.0])         # Red
        }
        
        bar_width = 0.4  # Width of individual bars
        pair_spacing = 0.0  # No gap between bar pairs
        impl_spacing = 0.3  # Gap between implementations
        method_spacing = 1.0  # Larger gap between methods
        
        x_pos = 0
        x_tick_positions = []  # Store positions for x-axis ticks
        x_tick_labels = []     # Store labels for x-axis ticks
        method_positions = []  # Store positions for method labels
        method_labels = []     # Store method labels
        
        # Get base methods (without Bias)
        all_algorithms = size_df['algorithm'].unique()
        base_methods = sorted(set(algo.replace('Bias', '') for algo in all_algorithms))
        
        implementations = sort_implementations(size_df['implementation'].unique())
        
        for method_idx, base_method in enumerate(base_methods):
            method_start = x_pos  # Track the start position for the method
            
            for impl_idx, impl in enumerate(implementations):
                impl_df = size_df[size_df['implementation'] == impl]
                
                # Get color for this implementation
                base_color = impl_colors.get(impl, np.array([0.5, 0.5, 0.5, 1.0]))
                bias_color = base_color.copy()
                bias_color[3] = 0.5  # Lighter (semi-transparent) for bias
                
                base_df = impl_df[impl_df['algorithm'] == base_method]
                base_throughput = base_df['throughput_gbs'].values[0] if len(base_df) > 0 else 0
                
                bias_df = impl_df[impl_df['algorithm'] == base_method + 'Bias']
                bias_throughput = bias_df['throughput_gbs'].values[0] if len(bias_df) > 0 else 0
                
                # Plot base and bias bars as a pair
                if base_throughput > 0:
                    ax.bar(x_pos, base_throughput, bar_width, color=base_color, edgecolor='white', linewidth=0.5)
                if bias_throughput > 0:
                    ax.bar(x_pos + bar_width, bias_throughput, bar_width, color=bias_color, edgecolor='white', linewidth=0.5)
                
                # Add tick position and label for each implementation
                x_tick_positions.append(x_pos + bar_width / 2)
                x_tick_labels.append(f'{impl}')
                
                # Move x_pos for the next implementation
                x_pos += bar_width * 2 + impl_spacing
            
            # Add method label position and label
            method_positions.append((method_start + x_pos - impl_spacing) / 2)
            method_labels.append(base_method)
            
            # Add larger space between methods
            x_pos += method_spacing - impl_spacing
        
        ax.set_ylabel('Throughput (GB/s)', fontsize=12)
        ax.set_yscale('log')
        ax.set_title(f'Implementation Comparison (Size=$2^{{{int(np.log2(size))}}}$)', fontsize=14)  # Size as 2^...
        
        # Add x-axis ticks for all implementations
        ax.set_xticks(x_tick_positions)
        ax.set_xticklabels(x_tick_labels, rotation=45, ha='right', fontsize=10)
        
        # Add method labels above the bars
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(method_positions)
        ax2.set_xticklabels(method_labels, fontsize=12)
        ax2.tick_params(length=0)
        
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        # Update y-axis to use 2^ notation
        ax.set_yticks([10**i for i in range(int(np.log10(ax.get_ylim()[0])), int(np.log10(ax.get_ylim()[1])) + 1)])
        ax.set_yticklabels([f'$2^{{{int(np.log2(y))}}}$' for y in ax.get_yticks()])
        
        plt.tight_layout()
        
        output_file = output_dir / f'implementation_comparison_size_2^{int(np.log2(size))}.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f'Saved: {output_file}')
        plt.close()


def plot_speedup_heatmap(df, output_dir):
    """Plot heatmap of speedup relative to base implementation in a 2x2 grid."""
    from matplotlib.colors import Normalize
    
    all_algorithms = df['algorithm'].unique()
    
    # Prefer bias versions if available
    base_algorithms = sorted(set(algo.replace('Bias', '') for algo in all_algorithms))
    
    # Collect data for all algorithms
    algo_data = []
    for base_algo in base_algorithms:
        algo = base_algo + 'Bias' if base_algo + 'Bias' in all_algorithms else base_algo
        algo_df = df[df['algorithm'] == algo]
        
        base_df = algo_df[algo_df['implementation'] == 'base']
        if len(base_df) == 0:
            continue
        
        implementations = sort_implementations([impl for impl in algo_df['implementation'].unique() if impl != 'base'])
        sizes = sorted(algo_df['size'].unique())
        
        speedup_matrix = np.zeros((len(sizes), len(implementations)))
        
        for i, size in enumerate(sizes):
            for j, impl in enumerate(implementations):
                impl_throughput = algo_df[(algo_df['implementation'] == impl) & 
                                         (algo_df['size'] == size)]['throughput_gbs'].values
                base_throughput = base_df[base_df['size'] == size]['throughput_gbs'].values
                
                if len(impl_throughput) > 0 and len(base_throughput) > 0:
                    speedup_matrix[i, j] = impl_throughput[0] / base_throughput[0]
        
        algo_data.append({
            'name': base_algo,
            'matrix': speedup_matrix,
            'implementations': implementations,
            'sizes': sizes
        })
    
    if len(algo_data) == 0:
        print("No data for speedup heatmaps")
        return
    
    # Create 2x2 grid with square subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    axes = axes.flatten()
    
    # Use log2 scale for colorbar
    vmin_log2, vmax_log2 = -1, 14  # log2(0.5) = -1, log2(16384) = 14
    
    for idx, data in enumerate(algo_data):
        if idx >= 4:
            break
        
        ax = axes[idx]
        
        # Convert to log2 for display
        log2_matrix = np.log2(np.clip(data['matrix'], 0.5, None))
        
        im = ax.imshow(log2_matrix, cmap='viridis', aspect='auto',
                      norm=Normalize(vmin=vmin_log2, vmax=vmax_log2))
        
        ax.set_xticks(np.arange(len(data['implementations'])))
        ax.set_yticks(np.arange(len(data['sizes'])))
        ax.set_xticklabels(data['implementations'], rotation=45, ha='right', fontsize=12)
        ax.set_yticklabels([f'$2^{{{int(np.log2(s))}}}$' for s in data['sizes']], fontsize=12)
        
        # Annotate cells with log2 values
        for i in range(len(data['sizes'])):
            for j in range(len(data['implementations'])):
                val = data['matrix'][i, j]
                log2_val = np.log2(val) if val > 0 else 0
                # Choose text color based on background
                text_color = 'white' if log2_val < 7 else 'black'
                ax.text(j, i, f'{log2_val:.1f}', ha="center", va="center", 
                       color=text_color, fontsize=10)
        
        ax.set_xlabel('Implementation', fontsize=14)
        ax.set_ylabel('Vector Size', fontsize=14)
        ax.set_title(f'{data["name"]}', fontsize=16)
    
    # Hide unused subplots
    for idx in range(len(algo_data), 4):
        axes[idx].axis('off')
    
    # Add single colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Speedup [$\\log_2$]', rotation=270, labelpad=25, fontsize=14)
    
    # Set colorbar ticks
    cbar_ticks = list(range(vmin_log2, vmax_log2 + 1, 2))
    cbar.set_ticks(cbar_ticks)
    cbar.set_ticklabels([f'{t}' for t in cbar_ticks])
    cbar.ax.tick_params(labelsize=12)
    
    fig.suptitle('Speedup compared to unoptimized', fontsize=18, y=0.98)
    plt.tight_layout(rect=[0, 0, 0.9, 0.96])
    
    output_file = output_dir / 'speedup_heatmap_combined.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f'Saved: {output_file}')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot quantization benchmark results')
    parser.add_argument('input', type=str, help='Input benchmark file')
    parser.add_argument('-o', '--output', type=str, default='plots', 
                       help='Output directory for plots')
    args = parser.parse_args()
    
    # Parse benchmark file
    print(f'Parsing {args.input}...')
    df = parse_benchmark_file(args.input)
    print(f'Loaded {len(df)} benchmark results')
    print(f'Algorithms: {sorted(df["algorithm"].unique())}')
    print(f'Implementations: {sorted(df["implementation"].unique())}')
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate plots
    print('\nGenerating plots...')
    plot_implementation_comparison(df, output_dir)
    plot_speedup_heatmap(df, output_dir)
    
    print(f'\nAll plots saved to {output_dir}/')


if __name__ == '__main__':
    main()
