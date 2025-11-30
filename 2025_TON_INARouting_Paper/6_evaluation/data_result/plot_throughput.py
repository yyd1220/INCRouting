import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
import seaborn as sns
import matplotlib.ticker as mticker

def _setup_professional_plot_style(algorithms):
    """Prepares color and hatch mappings for professional-looking plots."""
    base_colors = sns.color_palette("muted", 10)
    color_map = {
        'INARouting-Opt': '#d62728',  # Reddish
        'INARouting-Relax': '#1f77b4',      # Blueish
        'ARO': '#9467bd',       # Purplish
        'HINA': '#ff7f0e',      # Orangeish
        'GRID': '#2ca02c'       # Greenish
    }
    
    # Assign colors to any algorithms not in the custom map
    other_algos = [algo for algo in algorithms if algo not in color_map]
    for i, algo in enumerate(other_algos):
        color_map[algo] = base_colors[i+3] # Use other colors from the palette

    hatches = ['/', '\\', 'x', '+', '*']
    hatch_map = {algo: hatches[i % len(hatches)] for i, algo in enumerate(algorithms)}
    
    return color_map, hatch_map

def plot_total_throughput_bar_chart(data_path, output_path, y_label):
    """
    Generates a professional-looking bar chart for total throughput with custom colors.
    """
    if not os.path.exists(data_path):
        print(f"Info: Data file not found at '{data_path}'. Skipping this plot.")
        return

    try:
        df = pd.read_csv(data_path, sep='\t', header=None, index_col=0)
        df.rename(index={'Ours': 'INARouting-Relax', 'Ours_opt': 'INARouting-Opt'}, inplace=True)
        
        algorithms = df.index[:-1].tolist()
        job_nums_labels = df.iloc[-1, :].values.astype(int)  # 转换为整数
        x_indices = np.arange(len(job_nums_labels))
        plot_data = df.iloc[:-1].astype(float)
        
        color_map, hatch_map = _setup_professional_plot_style(algorithms)
        
        n_algos = len(algorithms)
        width = 0.8 / n_algos
        
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))

        for i, algo in enumerate(algorithms):
            offset = width * (i - n_algos / 2) + width / 2
            ax.bar(x_indices + offset, plot_data.loc[algo], width=width, label=algo, 
                   color=color_map.get(algo, 'gray'), 
                   hatch=hatch_map.get(algo), 
                   edgecolor='white')

        ax.set_xlabel('Number of Jobs', fontsize=24)
        ax.set_ylabel(y_label, fontsize=24)
        ax.set_xticks(x_indices)
        ax.set_xticklabels(job_nums_labels)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02),
                  ncol=len(algorithms), frameon=True, fancybox=False, edgecolor='black', fontsize=16)
        ax.grid(True, axis='y', linestyle='--', alpha=0.7)
        ax.tick_params(axis='both', which='major', labelsize=24)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
        
        plt.tight_layout()
        plt.savefig(output_path, format='pdf')
        print(f"Successfully generated and saved bar chart to '{output_path}'")
        plt.close()

    except Exception as e:
        print(f"An error occurred while processing {data_path} for bar chart: {e}")

def plot_normalized_total_throughput_bar_chart(data_path, output_path, y_label):
    """
    Generates a professional-looking normalized bar chart for total throughput, relative to INARouting-Opt.
    """
    if not os.path.exists(data_path):
        print(f"Info: Data file not found at '{data_path}'. Skipping this plot.")
        return

    try:
        df = pd.read_csv(data_path, sep='	', header=None, index_col=0)
        df.rename(index={'Ours': 'INARouting-Relax', 'Ours_opt': 'INARouting-Opt'}, inplace=True)
        
        algorithms = df.index[:-1].tolist()
        baseline_algo = 'INARouting-Opt'
        if baseline_algo not in algorithms:
            print(f"Error: Baseline algorithm '{baseline_algo}' not found in data for '{data_path}'. Skipping this plot.")
            return
            
        job_nums_labels = df.iloc[-1, :].values.astype(int)
        x_indices = np.arange(len(job_nums_labels))
        plot_data = df.iloc[:-1].astype(float)
        
        color_map, hatch_map = _setup_professional_plot_style(algorithms)

        # Normalize data with respect to the baseline algorithm (INARouting-Opt)
        baseline_data = plot_data.loc[baseline_algo]
        normalized_data = plot_data.div(baseline_data, axis='columns')

        n_algos = len(algorithms)
        width = 0.8 / n_algos
        
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))

        for i, algo in enumerate(algorithms):
            offset = width * (i - n_algos / 2) + width / 2
            ax.bar(x_indices + offset, normalized_data.loc[algo], width=width, label=algo, 
                   color=color_map.get(algo, 'gray'), 
                   hatch=hatch_map.get(algo), 
                   edgecolor='white')

        ax.set_xlabel('Number of Jobs', fontsize=24)
        ax.set_ylabel(y_label, fontsize=18)
        ax.set_xticks(x_indices)
        ax.set_xticklabels(job_nums_labels)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02),
                  ncol=len(algorithms), frameon=True, fancybox=False, edgecolor='black', fontsize=16)
        ax.grid(True, axis='y', linestyle='--', alpha=0.7)
        ax.tick_params(axis='both', which='major', labelsize=24)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
        
        plt.tight_layout()
        plt.savefig(output_path, format='pdf')
        print(f"Successfully generated and saved normalized bar chart to '{output_path}'")
        plt.close()

    except Exception as e:
        print(f"An error occurred while processing {data_path} for normalized bar chart: {e}")

def plot_normalized_std_dev_bar_chart(data_path, output_path, y_label):
    """
    Generates a normalized bar chart for fairness, adding markers for zero values.
    """
    if not os.path.exists(data_path):
        print(f"Info: Data file not found at '{data_path}'. Skipping this plot.")
        return

    try:
        df = pd.read_csv(data_path, sep='\t', header=None, index_col=0)
        df.rename(index={'Ours': 'INARouting-Relax', 'Ours_opt': 'INARouting-Opt'}, inplace=True)
        
        algorithms = df.index[:-1].tolist()
        job_nums_labels = df.iloc[-1, :].values.astype(int)  # 转换为整数
        x_indices = np.arange(len(job_nums_labels))
        plot_data = df.iloc[:-1].astype(float)
        
        color_map, hatch_map = _setup_professional_plot_style(algorithms)

        normalized_data = plot_data.copy()
        for col in plot_data.columns:
            min_val, max_val = plot_data[col].min(), plot_data[col].max()
            if max_val - min_val > 0:
                normalized_data[col] = (plot_data[col] - min_val) / (max_val - min_val)
            else:
                normalized_data[col] = 1

        n_algos = len(algorithms)
        width = 0.8 / n_algos
        
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))

        for i, algo in enumerate(algorithms):
            offset = width * (i - n_algos / 2) + width / 2
            values = normalized_data.loc[algo]
            ax.bar(x_indices + offset, values, width=width, label=algo,
                   color=color_map.get(algo, 'gray'), 
                   hatch=hatch_map.get(algo), 
                   edgecolor='white')
            
            # Add markers for zero values
            for j, value in enumerate(values):
                if np.isclose(value, 0):
                    ax.plot(x_indices[j] + offset, 0, '*', markersize=12, color='black', zorder=3, alpha=0.8)

        ax.set_xlabel('Number of Jobs', fontsize=24)
        ax.set_ylabel(y_label, fontsize=24)
        ax.set_xticks(x_indices)
        ax.set_xticklabels(job_nums_labels)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02),
                  ncol=len(algorithms), frameon=True, fancybox=False, edgecolor='black', fontsize=16)
        ax.grid(True, axis='y', linestyle='--', alpha=0.7)
        ax.tick_params(axis='both', which='major', labelsize=24)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
        
        plt.tight_layout()
        plt.savefig(output_path, format='pdf')
        print(f"Successfully generated and saved normalized bar chart to '{output_path}'")
        plt.close()

    except Exception as e:
        print(f"An error occurred while processing {data_path} for normalized bar chart: {e}")


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # 定义所有需要处理的网络配置
    network_configs = [
        ('small_scale_network', ['spine8_leaf8_servers64', 'fat_tree_pod4_servers64']),
        ('medium_scale_network', ['spine8_leaf8_servers128', 'fat_tree_pod8_servers128']), 
        ('large_scale_network', ['spine32_leaf32_servers512', 'fat_tree_pod16_servers512'])
    ]

    # 遍历所有配置
    for dir_path, data_names in network_configs:
        for data_name in data_names:
            print(f"\nProcessing {dir_path}/{data_name}")
            
            throughput_data_path = os.path.join(dir_path, data_name + '_throughput.txt')
            throughput_std_data_path = os.path.join(dir_path, data_name + '_throughput_std.txt')

            # 生成吞吐量图表
            #plot_total_throughput_bar_chart(
            #    data_path=throughput_data_path,
            #    output_path=os.path.join(dir_path, data_name + '_throughput.pdf'),
            #    y_label='Total Aggregation Throughput (Gbps)'
            #)
            
            # 生成标准化吞吐量图表
            plot_normalized_total_throughput_bar_chart(
                data_path=throughput_data_path,
                output_path=os.path.join(dir_path, data_name + '_throughput_normalized.pdf'),
                y_label='Normalized Total Aggregation Throughput'
            )

            # 生成标准化吞吐量标准差图表
            #plot_normalized_std_dev_bar_chart(
            #    data_path=throughput_std_data_path,
            #    output_path=os.path.join(dir_path, data_name + '_throughput_std.pdf'),
            #    y_label='Normalized Throughput Standard Deviation'
            #)