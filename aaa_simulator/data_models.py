from typing import List, Set, Dict, Tuple

class Link:
    """Represents a network link."""
    def __init__(self, source: str, target: str, bandwidth: float):
        self.source = source
        self.target = target
        self.initial_bandwidth = bandwidth

    def __repr__(self) -> str:
        return f"Link({self.source} -> {self.target}, BW: {self.initial_bandwidth})"

class Switch:
    """Represents a switch."""
    def __init__(self, name: str, capacity: float):
        self.name = name
        self.initial_capacity = capacity

    def __repr__(self) -> str:
        return f"Switch({self.name}, Cap: {self.initial_capacity})"

class Job:
    """Stores the state and information for a single job."""
    def __init__(self, job_id: int, workers: Set[str], ps: str):
        self.id = job_id
        self.workers = workers
        self.ps = ps
        
        # To be filled by loader
        self.routing_links: Set[Tuple[str, str]] = set()
        self.aggregation_points: Set[str] = set()
        
        # To be filled by main
        self.computation_time: float = 0.0
        self.initial_comm_volume: float = 0.0
        self.remaining_comm_volume: float = 0.0
        
        # Simulation state
        self.status: str = 'active'  # 'active' or 'finished'
        self.current_rate: float = 0.0
        self.finish_time: float = 0.0

    def find_aggregation_points(self, switches: Dict[str, Switch]):
        """
        Determines the aggregation points for this job based on its routing paths.
        An aggregation point is a switch where at least two incoming flows for this job merge.
        """
        incoming_flows_per_switch = {switch_name: 0 for switch_name in switches}
        
        for u, v in self.routing_links:
            # We only care about flows *into* a switch
            if v in incoming_flows_per_switch:
                incoming_flows_per_switch[v] += 1
        
        for switch_name, flow_count in incoming_flows_per_switch.items():
            if flow_count >= 2:
                self.aggregation_points.add(switch_name)

    def __repr__(self) -> str:
        return (f"Job(ID: {self.id}, Status: {self.status}, "
                f"Rate: {self.current_rate:.2f}, Finish: {self.finish_time:.2f})")

class Network:
    """Represents the entire network topology."""
    def __init__(self, switches: Dict[str, Switch], links: Dict[Tuple[str, str], Link]):
        self.switches = switches
        self.links = links

    def __repr__(self) -> str:
        return (f"Network(Switches: {len(self.switches)}, Links: {len(self.links)})") 