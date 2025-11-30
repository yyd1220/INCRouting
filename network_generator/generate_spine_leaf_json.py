import sys
import os

# --- Path Setup ---
current_script_path = os.path.abspath(__file__)
current_script_dir = os.path.dirname(current_script_path)
project_root = os.path.dirname(current_script_dir) # This is your 2025_TON_HARouting directory

if project_root not in sys.path:
    sys.path.insert(0, project_root)

from spine_leaf_network import SpineLeafNetwork, spine_leaf_jobs_placement, generate_spine_leaf_jobs_json

# --- Main Execution ---
if __name__ == "__main__":
    my_seed = 42 # Example seed, already present

    # --- Create Network Topology ---
    spine_leaf_network = SpineLeafNetwork(leaf_switch_num = 32, spine_switch_num = 32, servers_per_leaf = 16, random_seed=my_seed) # 64 servers, pass seed

    network_json = spine_leaf_network.network_json

    # --- Job Specifications ---
    job_specifications = [{'num_workers': 7} for _ in range(56)]
    
    jobs = spine_leaf_jobs_placement(spine_leaf_network, job_specifications, random_seed=my_seed)

    # --- Generate Network and Jobs JSON File ---
    output_dir = os.path.join(project_root, "generated_data")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    generate_spine_leaf_jobs_json(output_dir, spine_leaf_network, jobs, my_seed)
