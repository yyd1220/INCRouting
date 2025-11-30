import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
import seaborn as sns

def _setup_professional_plot_style(algorithms):
    """Prepares color and marker mappings for professional-looking plots."""
    color_map = {
        'INARouting-Opt': '#d62728',  # Reddish
        'INARouting-Relax': '#1f77b4',      # Blueish
        'ARO': '#9467bd',       # Purplish
        'HINA': '#ff7f0e',      # Orangeish
        'GRID': '#2ca02c'       # Greenish
    }
    
    base_colors = sns.color_palette("muted", 10)
    other_algos = [algo for algo in algorithms if algo not in color_map]
    for i, algo in enumerate(other_algos):
        color_map[algo] = base_colors[i+3]

    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
    marker_map = {algo: markers[i % len(markers)] for i, algo in enumerate(algorithms)}
    
    return color_map, marker_map

def plot_runtime_line_chart(data_path, output_path, y_label):
    """
    Generates a professional-looking line chart for runtime with custom colors and markers.
    """
    if not os.path.exists(data_path):
        print(f"Info: Data file not found at '{data_path}'. Skipping this plot.")
        return

    try:
        df = pd.read_csv(data_path, sep='	', header=None, index_col=0)
        df.rename(index={'Ours': 'INARouting-Relax', 'Ours_opt': 'INARouting-Opt'}, inplace=True)
        
        algorithms = df.index[:-1].tolist()
        job_nums_labels = df.iloc[-1, :].values.astype(int)
        plot_data = df.iloc[:-1].astype(float)
        
        color_map, marker_map = _setup_professional_plot_style(algorithms)
        
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))

        for algo in algorithms:
            ax.plot(job_nums_labels, plot_data.loc[algo], 
                    label=algo, 
                    color=color_map.get(algo, 'gray'), 
                    marker=marker_map.get(algo),
                    linestyle='-')

        ax.set_xlabel('Number of Jobs', fontsize=20)
        ax.set_ylabel(y_label, fontsize=20)
        ax.set_xticks(job_nums_labels)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02),
                  ncol=3, frameon=True, fancybox=False, edgecolor='black', fontsize=16)
        ax.grid(True, which='both', linestyle='--', alpha=0.7)
        ax.tick_params(axis='both', which='major', labelsize=14)
        
        # Use a log scale for y-axis as data spans several orders of magnitude
        ax.set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(output_path, format='pdf')
        print(f"Successfully generated and saved line chart to '{output_path}'")
        plt.close()

    except Exception as e:
        print(f"An error occurred while processing {data_path} for line chart: {e}")

if __name__ == '__main__':
    # Ensure the script runs in its own directory context
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # A list of data file prefixes to process
    data_prefixes = [
        'fat_tree_pod16_servers512',
        'spine32_leaf32_servers512'
    ]

    title_names = [
        'Large-Scale Fat-Tree',
        'Large-Scale Spine-Leaf'
    ]

    # Process each configuration
    for i, prefix in enumerate(data_prefixes):
        print(f"\nProcessing {prefix}")
        
        runtime_data_path = f"{prefix}_runtime.txt"
        output_pdf_path = f"{prefix}_runtime.pdf"

        plot_runtime_line_chart(
            data_path=runtime_data_path,
            output_path=output_pdf_path,
            y_label='Runtime (s)'
        )
