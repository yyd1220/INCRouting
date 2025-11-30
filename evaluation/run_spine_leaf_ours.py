import json
import os
from collections import defaultdict
from utils import load_json_file, calculate_job_throughput_spine_leaf, water_filling_spine_leaf

# Main execution block
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.dirname(script_dir) 

    #network_data_filename = "spine8_leaf8_servers64_jobs8_seed42.json"
    #results_filename = "spine8_leaf8_servers64_jobs8_seed42_ours.json"
    #network_data_filename = "spine8_leaf8_servers128_jobs12_seed42.json"
    #results_filename = "spine8_leaf8_servers128_jobs12_seed42_ours.json"
    network_data_filename = "spine32_leaf32_servers512_jobs40_seed42.json"
    results_filename = "spine32_leaf32_servers512_jobs40_seed42_ours.json"
    #results_filename = "/home/njl/2025_TON_HARouting/evaluation/spine32_leaf32_servers512_jobs24_seed42_ours_test.json"

    print(f"--- Running evaluation for: {results_filename} ---")

    network_data_filepath = os.path.join(workspace_root, "generated_data", network_data_filename)
    results_filepath = os.path.join(workspace_root, "routing_results", results_filename)

    network_config = load_json_file(network_data_filepath)
    results = load_json_file(results_filepath)

    total_max_throughput = 0
    if network_config and results:
        #job_throughputs = calculate_job_throughput_spine_leaf(network_config, results)
        job_throughputs = water_filling_spine_leaf(network_config, results)
        print("Calculated Job Throughputs:")
        for job_id, throughput in sorted(job_throughputs.items()):
            print(f"  Job {job_id}: {throughput:.2f}")
            total_max_throughput += throughput
        print("Total max throughput: ", total_max_throughput)
    else:
        print("Failed to load necessary data files. Exiting.")
    
    #print("Total max throughput: ", total_max_throughput)
