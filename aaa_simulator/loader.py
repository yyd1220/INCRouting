import json
from typing import List, Tuple, Dict
from .data_models import Network, Job, Switch, Link

def load_simulation_data(
    network_jobs_file_path: str,
    routing_file_path: str,
    computation_time: float,
    communication_volume: float
) -> Tuple[Network, List[Job]]:
    """
    Loads network topology, job definitions, and routing results from JSON files,
    and returns initialized Network and Job objects.
    """
    # 1. Read the combined network and jobs file
    with open(network_jobs_file_path, 'r') as f:
        data = json.load(f)
    
    network_data = data['network_json']
    jobs_data = data['jobs_json']

    # 2. Create Network object by inspecting the network type
    switches = {}
    links = {}
    network_type = network_data.get('metadata', {}).get('type')

    if network_type == 'FatTreeNetwork':
        # --- Handle Fat-Tree Topology ---
        # Create switches from core, aggregation, and edge lists
        switch_names = (
            network_data['nodes'].get('core_switches', []) +
            network_data['nodes'].get('agg_switches', []) +
            network_data['nodes'].get('edge_switches', [])
        )
        for switch_name in switch_names:
            capacity = network_data['switch_processing_capacities'].get(switch_name, 0)
            switches[switch_name] = Switch(name=switch_name, capacity=capacity)

        # Create links from the specific path for Fat-Tree
        for link_data in network_data['links']['potential_links_with_bandwidth']:
            source, target = link_data['source'], link_data['target']
            bandwidth = link_data.get('bandwidth', 0)
            links[(source, target)] = Link(source, target, bandwidth)

    else:  # Default to Spine-Leaf or if type is not specified
        # --- Handle Spine-Leaf Topology (original behavior) ---
        # Create switches
        for switch_name in network_data['nodes']['leaf_switches']:
            capacity = network_data['switch_processing_capacities'].get(switch_name, 0)
            switches[switch_name] = Switch(name=switch_name, capacity=capacity)
        for switch_name in network_data['nodes']['spine_switches']:
            capacity = network_data['switch_processing_capacities'].get(switch_name, 0)
            switches[switch_name] = Switch(name=switch_name, capacity=capacity)

        # Create links
        for link_data in network_data['links']:
            source, target = link_data['source'], link_data['target']
            bandwidth = link_data.get('bandwidth', 0)
            # The data model assumes directed links, so we add the link
            links[(source, target)] = Link(source, target, bandwidth)

    network = Network(switches=switches, links=links)

    # 3. Create Job objects
    jobs_map: Dict[int, Job] = {}
    for job_data in jobs_data:
        job_id = job_data['id']
        job = Job(
            job_id=job_id,
            workers=set(job_data['workers']),
            ps=job_data['ps']
        )
        jobs_map[job_id] = job

    # 4. Read routing file and assign routes to jobs
    with open(routing_file_path, 'r') as f:
        routing_data = json.load(f)
    
    for job_id_str, job_links in routing_data.items():
        job_id = int(job_id_str)
        if job_id in jobs_map:
            # The routing links are stored as a list of [source, target]
            jobs_map[job_id].routing_links = {tuple(link) for link in job_links}

    # 5. Finalize job initialization
    jobs = []
    for job_id, job in sorted(jobs_map.items()):
        job.computation_time = computation_time
        job.initial_comm_volume = communication_volume
        job.remaining_comm_volume = communication_volume
        job.find_aggregation_points(network.switches)
        jobs.append(job)

    #print(f"Loaded {len(network.switches)} switches, {len(network.links)} directed links.")
    #print(f"Loaded {len(jobs)} jobs and their routes.")
    
    return network, jobs 