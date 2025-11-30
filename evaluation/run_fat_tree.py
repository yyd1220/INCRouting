import json
import os
import numpy as np
from collections import defaultdict
from utils import load_json_file, calculate_job_throughput_fat_tree, water_filling_fat_tree

# Main execution block
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.dirname(script_dir)
    
    # --- Configuration ---
    # You can switch between different network configurations by uncommenting the desired line.
    #network_data_filename = "fat_tree_pod4_servers64_jobs8_seed42.json"
    #network_data_filename = "fat_tree_pod8_servers128_jobs16_seed42.json"
    network_data_filename = "fat_tree_pod16_servers512_jobs56_seed42.json"

    baseline_names = ['grid', 'hina', 'aro', 'ours', 'ours_opt']
    #baseline_names = ['grid', 'hina', 'ours']
    baseline_total_throughputs = {}
    baseline_throughput_std_devs = {}

    print(f"--- Running evaluation for: {network_data_filename} ---")

    for baseline_name in baseline_names:
        results_filename = network_data_filename.replace('.json', f'_{baseline_name}.json')

        network_data_filepath = os.path.join(workspace_root, "generated_data", network_data_filename)
        results_filepath = os.path.join(workspace_root, "routing_results", results_filename)

        network_config = load_json_file(network_data_filepath)
        results = load_json_file(results_filepath)

        if not network_config:
            print(f"Error: Could not load network data file: {network_data_filepath}")
            continue
        if not results:
            print(f"Warning: Could not load results file for baseline '{baseline_name}': {results_filepath}")
            baseline_total_throughputs[baseline_name] = 0
            baseline_throughput_std_devs[baseline_name] = 0
            continue

        # Use the water_filling_fat_tree function to calculate throughput
        job_throughputs = water_filling_fat_tree(network_config, results)
        
        if job_throughputs and 0.0 in job_throughputs.values():
            print(f"Error: Job with zero throughput found for baseline '{baseline_name}'")
            total_max_throughput = 0
            throughput_std_dev = 0.0
        else:
            total_max_throughput = sum(job_throughputs.values())
            throughput_std_dev = np.std(list(job_throughputs.values()))

        baseline_total_throughputs[baseline_name] = total_max_throughput
        baseline_throughput_std_devs[baseline_name] = throughput_std_dev
    
    total_throughput_list = []
    std_dev_list = []
    print("\n--- Evaluation Summary ---")
    # Print out the total throughput and standard deviation for each baseline
    for baseline_name in baseline_names:
        total_throughput = baseline_total_throughputs.get(baseline_name, 'N/A')
        std_dev = baseline_throughput_std_devs.get(baseline_name, 'N/A')
        total_throughput_list.append(total_throughput)
        std_dev_list.append(std_dev)
        if isinstance(total_throughput, (int, float)):
            print(f"Baseline: {baseline_name:<8} | Total Throughput: {total_throughput:<12.2f} | Throughput Std Dev: {std_dev:.2f}")
        else:
            print(f"Baseline: {baseline_name:<8} | Data not available")

    print(' '.join([f'{x:.2f}' for x in total_throughput_list]))
    print(' '.join([f'{x:.2f}' for x in std_dev_list]))