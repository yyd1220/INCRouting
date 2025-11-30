import sys
import os
import json
import time

# --- Path Setup ---
current_script_path = os.path.abspath(__file__)
current_script_dir = os.path.dirname(current_script_path)
project_root = os.path.dirname(current_script_dir) # This is your 2025_TON_HARouting directory

if project_root not in sys.path:
    sys.path.insert(0, project_root)

from network_generator.spine_leaf_network import SpineLeafNetwork, spine_leaf_jobs_placement
from algorithms.ours.solve_spine_leaf import *
#from algorithms.ours.solve_spine_leaf import solve_spine_leaf, convert_lp_to_int_solution, convert_lp_to_int_solution_score, get_lp_solution, get_int_solution_json_file, generate_job_links_json, score_search

def convert_solution_format(int_solution):
    """
    Convert the solution format to match the ARO format.
    Takes the int_solution dictionary and returns a new dictionary with only selected_links
    and job numbers starting from 0.
    """
    converted = {}
    for job_num, job_data in int_solution.items():
        # Convert 1-based to 0-based indexing
        new_job_num = str(int(job_num) - 1)
        converted[new_job_num] = job_data['selected_links']
    return converted

# --- Main Execution ---
if __name__ == "__main__":
    # --- Load Network and Jobs from JSON ---
    #json_filename = "spine8_leaf8_servers64_jobs2_seed42.json"
    #json_filename = "spine8_leaf8_servers128_jobs12_seed42.json"
    json_filename = "spine32_leaf32_servers512_jobs40_seed42.json"
    json_file_path = os.path.join(project_root, "generated_data", json_filename)

    with open(json_file_path, 'r') as f:
        data = json.load(f)

    network_json = data['network_json']
    jobs_json = data['jobs_json']

    my_seed = network_json['metadata']['random_seed']

    # --- Create Network Topology from JSON ---
    # Create a placeholder network object; it will be re-initialized from the JSON data.
    spine_leaf_network = SpineLeafNetwork(network_json = network_json)

    # --- Initialize jobs from JSON ---
    # The 'workers' in the original jobs list was a set. JSON loads it as a list.
    # To maintain consistency, we convert it back to a set.
    jobs = jobs_json
    for job in jobs:
        job['workers'] = set(job['workers'])

    # --- Solve Spine Leaf Problem By Ours Method ---
    gurobi_params = {
        'OutputFlag': 1,
        'NonConvex': 0,
        'Seed': my_seed,
        'TimeLimit': 1200,
        'MIPFocus': 1,  # Focus on finding feasible solutions quickly
        'Heuristics': 0.1 # Spend 10% of time on heuristics
    }
    start_time = time.time()
    solution = solve_spine_leaf(spine_leaf_network, jobs, gurobi_params=gurobi_params)
    end_time = time.time()
    print(f"Total execution time: {end_time - start_time:.2f} seconds")

    '''
    # --- Save Result to Json File ---
    print(f"\n--- Final Result ---")

    # LP Solution and Integer Solution file to path: ours_relax_routing/
    output_dir = os.path.join(project_root, "ours_results")
    
    # LP solution
    lp_solution_filename = f"{json_filename.split('.')[0]}_ours_lp.json"
    lp_solution_filepath = os.path.join(output_dir, lp_solution_filename)
    lp_solution = get_lp_solution(solution, verbose=False, output_json=False, output_filepath = lp_solution_filepath)

    # Integer solution
    int_solution_filename = f"{json_filename.split('.')[0]}_ours_int.json"
    int_solution_filepath = os.path.join(output_dir, int_solution_filename)
    job_selected_links, jobs_routing_result = score_search(spine_leaf_network, jobs, lp_solution)
    get_int_solution_json_file(jobs_routing_result, output_json=False, output_filepath=int_solution_filepath)
    
    # 将job_selected_links转化成json文件，存入routing_result/文件夹下
    routing_result_dir = os.path.join(project_root, "routing_results")
    routing_result_filename = f"{json_filename.split('.')[0]}_ours.json"
    routing_result_filepath = os.path.join(routing_result_dir, routing_result_filename)
    generate_job_links_json(job_selected_links, routing_result_filepath)

    # --- Print Result ---
    print(f"LP Solution saved to {lp_solution_filepath}")
    print(f"Integer Solution saved to {int_solution_filepath}")
    print(f"Routing format solution saved to {routing_result_filepath}")
    '''