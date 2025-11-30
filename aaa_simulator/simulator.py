import sys
from typing import List, Dict, Set
from .data_models import Network, Job
import numpy as np

class Simulator:
    """
    Runs the simulation to determine job completion times.
    """
    def __init__(self, network: Network, jobs: List[Job]):
        self.network = network
        self.jobs = jobs
        self.simulation_time: float = 0.0

        self.total_execution_time = 0.0
        self.average_job_completion_time = 0.0
        self.std_dev_job_completion_time = 0.0

    def _water_filling(self, active_jobs: List[Job]) -> Dict[int, float]:
        """
        Implements the water-filling algorithm to calculate the rate for each active job.
        """
        # A dictionary to hold the calculated rate for each job
        job_rates: Dict[int, float] = {job.id: 0.0 for job in active_jobs}
        
        # Keep track of jobs that have been assigned a rate in this iteration
        frozen_jobs: Set[int] = set()

        # Get the current available capacities for this round of water-filling
        # These are copies, so we can modify them freely
        link_capacities = {link_tuple: link.initial_bandwidth for link_tuple, link in self.network.links.items()}
        switch_capacities = {name: switch.initial_capacity for name, switch in self.network.switches.items()}

        # Continue until all active jobs for this round are frozen
        while len(frozen_jobs) < len(active_jobs):
            
            # --- 1. Calculate current load on resources by UNFROZEN jobs ---
            link_loads: Dict[tuple, int] = {link: 0 for link in self.network.links}
            switch_loads: Dict[str, int] = {switch: 0 for switch in self.network.switches}

            for job in active_jobs:
                if job.id not in frozen_jobs:
                    for link in job.routing_links:
                        if link in link_loads:
                            link_loads[link] += 1
                    for switch in job.aggregation_points:
                        if switch in switch_loads:
                            switch_loads[switch] += 1
            
            # --- 2. Find the bottleneck rate ---
            min_rate = float('inf')
            bottleneck_resource = None

            # Check link bottlenecks
            for link, load in link_loads.items():
                if load > 0:
                    rate = link_capacities[link] / load
                    if rate < min_rate:
                        min_rate = rate
                        bottleneck_resource = ('link', link)
            
            # Check switch bottlenecks
            for switch, load in switch_loads.items():
                if load > 0:
                    rate = switch_capacities[switch] / load
                    if rate < min_rate:
                        min_rate = rate
                        bottleneck_resource = ('switch', switch)

            # If no bottleneck is found (e.g., no loads), break the loop
            if min_rate == float('inf') or bottleneck_resource is None:
                break

            # --- 3. Freeze jobs on the bottleneck and update capacities ---
            jobs_to_freeze_this_step: Set[int] = set()
            resource_type, resource_name = bottleneck_resource
            
            for job in active_jobs:
                if job.id not in frozen_jobs:
                    is_on_bottleneck = False
                    if resource_type == 'link' and resource_name in job.routing_links:
                        is_on_bottleneck = True
                    elif resource_type == 'switch' and resource_name in job.aggregation_points:
                        is_on_bottleneck = True
                    
                    if is_on_bottleneck:
                        job_rates[job.id] = min_rate
                        jobs_to_freeze_this_step.add(job.id)
            
            # Update available capacities by subtracting the capacity used by newly frozen jobs
            for job_id in jobs_to_freeze_this_step:
                # Find the job object
                frozen_job = next((j for j in active_jobs if j.id == job_id), None)
                if frozen_job:
                    rate = job_rates[job_id]
                    for link in frozen_job.routing_links:
                        if link in link_capacities:
                            link_capacities[link] -= rate
                    for switch in frozen_job.aggregation_points:
                        if switch in switch_capacities:
                            switch_capacities[switch] -= rate
            
            frozen_jobs.update(jobs_to_freeze_this_step)

        return job_rates


    def run(self):
        """
        Runs the main simulation loop using the time_step mechanism.
        """
        #print("\n--- Starting Simulation ---")

        while any(job.status == 'active' for job in self.jobs):
            active_jobs = [job for job in self.jobs if job.status == 'active']
            if not active_jobs:
                break

            # 1. Calculate rates for all currently active jobs
            rates = self._water_filling(active_jobs)
            for job in active_jobs:
                job.current_rate = rates.get(job.id, 0)

            # 2. Find the minimum time to the next event (a job finishing)
            min_time_to_finish = float('inf')
            for job in active_jobs:
                if job.current_rate > 1e-9: # Avoid division by zero
                    time = job.remaining_comm_volume / job.current_rate
                    if time < min_time_to_finish:
                        min_time_to_finish = time
            
            time_step = min_time_to_finish
            
            #placement()
            #routing()
            #PARING()
            
            # If no job can make progress, break to avoid infinite loop
            if time_step == float('inf'):
                print("Warning: No active job can make progress. Halting simulation.")
                for job in active_jobs:
                    job.status = 'finished' # Mark as finished to exit loop
                    job.finish_time = float('inf') # Indicate failure
                break
            
            # 3. Advance simulation time
            self.simulation_time += time_step

            # 4. Update all active jobs
            for job in active_jobs:
                communicated_volume = job.current_rate * time_step
                job.remaining_comm_volume -= communicated_volume
                
                # 5. Check for finished jobs
                if job.remaining_comm_volume < 1e-9: # Use tolerance for float comparison
                    job.status = 'finished'
                    job.finish_time = self.simulation_time + job.computation_time
                    #print(f"Time {self.simulation_time:.2f}: Job {job.id} finished. Total time: {job.finish_time:.2f}")

        # 6. Calculate Metrics
        finished_jobs_times = [job.finish_time for job in self.jobs]
        if float('inf') in finished_jobs_times:
            print("Warning: Some jobs did not finish.")
            self.average_job_completion_time = 0
            self.std_dev_job_completion_time = 0
        else:
            self.average_job_completion_time = sum(finished_jobs_times) / len(finished_jobs_times)
            self.std_dev_job_completion_time = np.std(finished_jobs_times)

        #print("--- Simulation Finished ---")


    def report_results(self):
        """
        Prints a summary of the simulation results.
        """
        print("\n--- Final Results ---")
        total_execution_time = 0
        makespan = 0 # The time when the last job finishes
        
        finished_jobs = [job for job in self.jobs if job.finish_time != float('inf')]
        
        if not finished_jobs:
            print("No jobs finished successfully.")
            return

        for job in sorted(self.jobs, key=lambda j: j.id):
            print(f"Job {job.id}: Execution Time = {job.finish_time:.2f}")
            if job.finish_time != float('inf'):
                total_execution_time += job.finish_time
                if job.finish_time > makespan:
                    makespan = job.finish_time
        
        average_execution_time = total_execution_time / len(finished_jobs)
        self.avg_jct = average_execution_time

        print("\n--- Summary ---")
        print(f"Makespan (Total Simulation Time): {makespan:.2f}")
        print(f"Average Job Execution Time: {average_execution_time:.2f}") 