import os
from utils import load_json_file, water_filling_fat_tree

# Main execution block
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.dirname(script_dir) 

    #network_data_filename = "fat_tree_pod4_servers64_jobs2_seed42.json"
    #results_filename = "fat_tree_pod4_servers64_jobs2_seed42_hina.json"
    #network_data_filename = "fat_tree_pod8_servers128_jobs16_seed42.json"
    #results_filename = "fat_tree_pod8_servers128_jobs16_seed42_hina.json"
    network_data_filename = "fat_tree_pod16_servers512_jobs56_seed42.json"
    results_filename = "fat_tree_pod16_servers512_jobs56_seed42_hina.json"

    network_data_filepath = os.path.join(workspace_root, "generated_data", network_data_filename)
    results_filepath = os.path.join(workspace_root, "routing_results", results_filename)

    network_config = load_json_file(network_data_filepath)
    results = load_json_file(results_filepath)

    total_max_throughput = 0

    if network_config and results:
        #job_throughputs = calculate_job_throughput_fat_tree(network_config, results)
        job_throughputs = water_filling_fat_tree(network_config, results)
        
        print("Calculated Job Throughputs for Fat-Tree:")
        for job_id, throughput in sorted(job_throughputs.items()):
            print(f"  Job {job_id}: {throughput:.2f}")
            total_max_throughput += throughput
        print("Total max throughput: ", total_max_throughput)
    else:
        print("Failed to load necessary data files. Exiting.")
