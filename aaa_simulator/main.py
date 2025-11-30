import os
from .loader import load_simulation_data
from .simulator import Simulator

def main():
    """
    Main entry point for the simulation.
    """
    # --- Configuration ---
    # The user's request mentioned 'jobs6', but the provided files are for 'jobs8'.
    # We will proceed using the available 'jobs8' files.
    #network_jobs_file_name = 'spine8_leaf8_servers64_jobs8_seed42.json'
    #network_jobs_file_name = 'spine8_leaf8_servers128_jobs16_seed42.json'
    #network_jobs_file_name = 'spine32_leaf32_servers512_jobs56_seed42.json'

    #network_jobs_file_name = 'fat_tree_pod4_servers64_jobs6_seed42.json'
    #network_jobs_file_name = 'fat_tree_pod8_servers128_jobs16_seed42.json'
    network_jobs_file_name = 'fat_tree_pod16_servers512_jobs56_seed42.json'

    print(network_jobs_file_name)
    
    baseline_names = ['grid', 'hina', 'aro', 'ours', 'ours_opt']
    #baseline_names = ['grid', 'hina', 'ours']
    average_job_completion_time_results = {}
    std_dev_job_completion_time_results = {}
    
    for baseline_name in baseline_names:
        routing_file_name = network_jobs_file_name.replace('.json', f'_{baseline_name}.json')
        #print("-" * 20)
        #print(f"Running simulation for {baseline_name}...")

        computation_time =  5.52 # All jobs have the same computation time
        communication_volume = 138 * 32  # All jobs have the same communication volume

        network_jobs_file_path = os.path.join('aaa_simulator', 'generated_data', network_jobs_file_name)
        routing_file_path = os.path.join('aaa_simulator', 'routing_results', routing_file_name)

        # --- Simulation ---
        #print("--- Initializing Simulator ---")
        #print(f"Network/Jobs file: {network_jobs_file_path}")
        #print(f"Routing file: {routing_file_path}")
        #print(f"Computation Time per Job: {computation_time}")
        #print(f"Communication Volume per Job: {communication_volume}")

        # 1. Load data and create objects
        try:
            network, jobs = load_simulation_data(
                network_jobs_file_path,
                routing_file_path,
                computation_time,
                communication_volume
            )
        except FileNotFoundError as e:
            print(f"\nError: Could not find a required file: {e.filename}")
            print("Please ensure the script is run from the root directory of the '2025_TON_HARouting' project,")
            print("and the specified data files exist.")
            return
            
        # 2. Create and run the simulator
        sim = Simulator(network, jobs)
    
        sim.run()
        
        # 3. Report results
        #sim.report_results()
        average_job_completion_time_results[baseline_name] = sim.average_job_completion_time
        std_dev_job_completion_time_results[baseline_name] = sim.std_dev_job_completion_time
    
    for baseline_name in baseline_names:
        average_job_completion_time = average_job_completion_time_results.get(baseline_name, 'N/A')
        std_dev_job_completion_time = std_dev_job_completion_time_results.get(baseline_name, 'N/A')
        if isinstance(average_job_completion_time, (int, float)):
            print(f"Baseline: {baseline_name:<8} | Average Job Completion Time: {average_job_completion_time:<12.2f} | Std Dev JCT: {std_dev_job_completion_time:.2f}")
        else:
            print(f"Baseline: {baseline_name:<8} | Data not available")
    
    print(' '.join([f'{x:.2f}' for x in average_job_completion_time_results.values()]))
    print(' '.join([f'{x:.2f}' for x in std_dev_job_completion_time_results.values()]))

if __name__ == "__main__":
    main() 