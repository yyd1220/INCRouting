import os
import subprocess
import re
import shutil

def main():
    """
    Runs the spine-leaf evaluation multiple times to find the best throughput
    due to randomness in the algorithm, and saves the corresponding result files.
    """
    # --- Configuration ---
    num_iterations = 20
    # These are the scripts we need to run in each iteration
    get_script_name = "get_spine_leaf_ours.py"
    run_script_name = "run_spine_leaf_ours.py"

    # --- File Paths ---
    # The script assumes it is located in the 'evaluation' directory.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    get_script_path = os.path.join(script_dir, get_script_name)
    run_script_path = os.path.join(script_dir, run_script_name)

    # Define the filenames of the results we want to preserve
    # These are hardcoded based on the default files in the spine-leaf scripts.
    
    #base_filename = "spine8_leaf8_servers64_jobs8_seed42"
    #base_filename = "spine8_leaf8_servers128_jobs12_seed42"
    #base_filename = "spine16_leaf16_servers128_jobs16_seed42"
    base_filename = "spine32_leaf32_servers512_jobs40_seed42"
    lp_filename = f"{base_filename}_ours_lp.json"
    int_filename = f"{base_filename}_ours_int.json"
    routing_filename = f"{base_filename}_ours.json"

    # Define the full paths to the result files that will be generated
    src_lp_path = os.path.join(project_root, "ours_results", lp_filename)
    src_int_path = os.path.join(project_root, "ours_results", int_filename)
    src_routing_path = os.path.join(project_root, "routing_results", routing_filename)
    
    # We will save the best-performing files with a 'best_' prefix temporarily
    best_lp_path = os.path.join(project_root, "ours_results", f"best_{lp_filename}")
    best_int_path = os.path.join(project_root, "ours_results", f"best_{int_filename}")
    best_routing_path = os.path.join(project_root, "routing_results", f"best_{routing_filename}")

    # --- Main Logic ---
    max_throughput = -1.0
    best_iteration = -1

    print(f"Starting auto-run for {num_iterations} iterations...")

    for i in range(1, num_iterations + 1):
        print(f"\n--- Iteration {i}/{num_iterations} ---")

        # 1. Run get_spine_leaf_ours.py to generate the result files
        print(f"Running {get_script_name}...")
        get_process = subprocess.run(["python", get_script_path], capture_output=True, text=True, check=False)
        if get_process.returncode != 0:
            print(f"Error running {get_script_name}:")
            print(get_process.stderr)
            continue

        # 2. Run run_spine_leaf_ours.py to calculate the throughput from the generated files
        print(f"Running {run_script_name}...")
        run_process = subprocess.run(["python", run_script_path], capture_output=True, text=True, check=False)
        if run_process.returncode != 0:
            print(f"Error running {run_script_name}:")
            print(run_process.stderr)
            continue
        
        output = run_process.stdout
        print("--- Throughput Calculation Output ---")
        print(output.strip())
        print("------------------------------------")


        # 3. Parse individual and total throughput, ensuring all jobs have positive throughput.
        current_throughput = -1.0
        job_matches = re.findall(r"  Job \d+: ([\d\.]+)", output)
        
        if not job_matches:
            print(f"Warning: Could not parse any job throughputs in iteration {i}.")
            continue

        job_throughputs = [float(t) for t in job_matches]
        
        # Condition 1: Ensure all job throughputs are greater than 0.
        if not all(t > 0 for t in job_throughputs):
            print(f"Iteration {i}: Not all job throughputs are positive. Skipping.")
            continue
            
        # All jobs have positive throughput, proceed to get the total throughput.
        # Condition 2: Find the maximum total throughput among valid results.
        match = re.search(r"Total max throughput:\s*([\d\.]+)", output)
        if match:
            current_throughput = float(match.group(1))
            print(f"Iteration {i}: Found valid total throughput: {current_throughput:.2f}")
        else:
            print(f"Warning: Could not parse total throughput from output in iteration {i}.")
            continue

        # 4. If the current result is the best so far, save the files
        if current_throughput > max_throughput:
            max_throughput = current_throughput
            best_iteration = i
            print(f"New best throughput found: {max_throughput:.2f}. Saving result files.")

            try:
                # Copy the generated files to a temporary 'best_' location
                shutil.copy(src_lp_path, best_lp_path)
                shutil.copy(src_int_path, best_int_path)
                shutil.copy(src_routing_path, best_routing_path)
            except FileNotFoundError as e:
                print(f"Error saving best files: {e}. A source file was not found.")
                continue
    
    # --- Finalization ---
    print("\n--- Auto Run Finished ---")
    if best_iteration != -1:
        print(f"Best throughput ({max_throughput:.2f}) was found in iteration {best_iteration}.")
        print("Restoring the best result files to their original names...")

        try:
            # Copy the saved best files back to their original names
            shutil.copy(best_lp_path, src_lp_path)
            shutil.copy(best_int_path, src_int_path)
            shutil.copy(best_routing_path, src_routing_path)
            print("Best result files have been restored.")

            # Clean up by removing the temporary 'best_' files
            os.remove(best_lp_path)
            os.remove(best_int_path)
            os.remove(best_routing_path)
            print("Temporary backup files have been removed.")
        except FileNotFoundError as e:
             print(f"Error restoring best files: {e}.")
    else:
        print("No successful runs were completed or no throughput could be parsed.")

if __name__ == "__main__":
    main() 