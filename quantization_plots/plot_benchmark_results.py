import os
import re
import pandas as pd
import matplotlib.pyplot as plt

def parse_benchmark_file(file_path):
    print(f"parse {file_path}")
    """Parses a benchmark result file and returns a DataFrame."""
    with open(file_path, 'r') as file:
        lines = file.readlines()

    # Extract the benchmark data
    data = []
    for line in lines:
        # Skip header lines
        if line.startswith('-') or 'Benchmark' in line:
            continue

        match = re.match(r'(\S+/\S+/\S+)\s+(\d+\.\d+|\d+) ns\s+(\d+\.\d+|\d+) ns\s+(\d+)', line)
        if match:
            benchmark, time, cpu, iterations = match.groups()
            data.append({
                'Benchmark': benchmark,
                'Time (ns)': float(time),
                'CPU (ns)': float(cpu),
                'Iterations': int(iterations)
            })

    return pd.DataFrame(data)

def plot_methods_with_grid(dataframes, output_dir, file_names):
    """Plots grouped bar charts for each method with a grid layout for sizes."""
    combined_df = pd.concat(dataframes, keys=file_names, names=['File', 'Index'])
    combined_df.reset_index(inplace=True)

    # Extract method and size from benchmark names
    combined_df['Method'] = combined_df['Benchmark'].apply(lambda x: x.split('/')[1])
    combined_df['Size'] = combined_df['Benchmark'].apply(lambda x: x.split('/')[2])

    methods = combined_df['Method'].unique()

    for method in methods:
        method_df = combined_df[combined_df['Method'] == method]
        sizes = method_df['Size'].unique()

        num_sizes = len(sizes)
        cols = 4 # Number of columns in the grid
        rows = (num_sizes + cols - 1) // cols  # Calculate rows needed

        fig, axes = plt.subplots(rows, cols, figsize=(8, 8))
        fig.suptitle(f'CPU Timings for Method: {method}', fontsize=12)
        plt.tight_layout(pad=3.0)
        axes = axes.flatten()  # Flatten axes for easy iteration

        colors = plt.cm.tab10.colors  # Use a colormap for bar colors

        for ax, size in zip(axes, sizes):
            size_df = method_df[method_df['Size'] == size]

            cpu_times = [
                size_df[size_df['File'] == file_name]['CPU (ns)'].values[0]
                if file_name in size_df['File'].values else 0
                for file_name in file_names
            ]

            # Assign colors to bars
            bars = ax.bar(file_names, cpu_times, color=colors[:len(file_names)])
            ax.set_title(f'Size {size}', fontsize=12)
            ax.set_ylabel('CPU Time (ns)', fontsize=10)

            ax.get_xaxis().set_ticks([])
            ax.get_yaxis().set_ticks([])


            # Add legend only to the first plot
            if ax == axes[0]:
                ax.legend(bars, file_names, title="Files", fontsize=8, title_fontsize=10, loc='upper right')

        # Hide any unused subplots
        for ax in axes[num_sizes:]:
            ax.axis('off')

        # Save the plot
        output_file = os.path.join(output_dir, f'{method}_grid_cpu_timings.png')
        plt.savefig(output_file)
        plt.show()
        plt.close()

def main():
    build_dir = "../build"
    output_dir = "./"

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Find all benchmark files in the build directory
    benchmark_files = [
        os.path.join(build_dir, f) for f in os.listdir(build_dir)
        if f.startswith('bench_quant') and f.endswith('txt')
    ]


    # Parse each benchmark file
    dataframes = [parse_benchmark_file(file) for file in benchmark_files]
    # Plot the results
    file_names = [os.path.basename(file).replace('bench_quant_', '') for file in benchmark_files]
    plot_methods_with_grid(dataframes, output_dir, file_names)

if __name__ == "__main__":
    main()
