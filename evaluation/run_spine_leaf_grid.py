import json
import os
from collections import defaultdict
from utils import load_json_file, calculate_job_throughput_spine_leaf, water_filling_spine_leaf

# Main execution block
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.dirname(script_dir) 

    #network_data_filename = "spine8_leaf8_servers64_jobs4_seed42.json"
    #grid_results_filename = "spine8_leaf8_servers64_jobs4_seed42_grid.json"
    #network_data_filename = "spine8_leaf8_servers128_jobs16_seed42.json"
    #grid_results_filename = "spine8_leaf8_servers128_jobs16_seed42_grid.json"
    #network_data_filename = "spine16_leaf16_servers128_jobs16_seed42.json"
    #grid_results_filename = "spine16_leaf16_servers128_jobs16_seed42_grid.json"
    network_data_filename = "spine32_leaf32_servers512_jobs56_seed42.json"
    grid_results_filename = "spine32_leaf32_servers512_jobs56_seed42_grid.json"

    network_data_filepath = os.path.join(workspace_root, "generated_data", network_data_filename)
    grid_results_filepath = os.path.join(workspace_root, "routing_results", grid_results_filename)

    network_config = load_json_file(network_data_filepath)
    grid_results = load_json_file(grid_results_filepath)

    total_max_throughput = 0
    if network_config and grid_results:
        #job_throughputs = calculate_job_throughput_spine_leaf(network_config, grid_results)
        job_throughputs = water_filling_spine_leaf(network_config, grid_results)
        print("Calculated Job Throughputs:")
        for job_id, throughput in sorted(job_throughputs.items()):
            print(f"  Job {job_id}: {throughput:.2f}")
            total_max_throughput += throughput
        print("Total max throughput: ", total_max_throughput)
    else:
        print("Failed to load necessary data files. Exiting.")
