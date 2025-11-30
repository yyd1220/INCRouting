import random
import gurobipy as gp
from gurobipy import GRB
from collections import deque
import re
import json

# --- Constants for Gurobi Model ---
OBJECTIVE_WEIGHT_W = 0.01  # 您可以根据需要调整此权重
DEFAULT_MAX_RATE_GBPS = 1000  # Gurobi模型中用作某些约束的大M值


class Switch:
    """表示一个网络交换机。"""

    def __init__(self, id, switch_type, processing_capacity_gbps=1000):
        self.id = id
        self.switch_type = switch_type
        self.initial_processing_capacity_gbps = processing_capacity_gbps  # Store initial
        self.processing_capacity_gbps = processing_capacity_gbps
        self.connections = []  # 用于BFS，可以存储邻接的设备对象

    def __repr__(self):
        return f"Switch(id='{self.id}', type='{self.switch_type}', capacity={self.processing_capacity_gbps:.2f}/{self.initial_processing_capacity_gbps:.2f}Gbps)"

    def reset_capacity(self):
        self.processing_capacity_gbps = self.initial_processing_capacity_gbps


class Server:
    """表示一个服务器。"""

    def __init__(self, id):
        self.id = id
        self.connected_to = None  # Switch object
        self.is_occupied = False
        self.job_id = None

    def assign_job(self, job_name):
        self.is_occupied = True
        self.job_id = job_name

    def release_job(self):
        self.is_occupied = False
        self.job_id = None

    def __repr__(self):
        return f"Server(id='{self.id}', occupied={self.is_occupied}, job_id='{self.job_id}')"


class Link:
    """表示一个网络链路。"""

    def __init__(self, device1, device2, bandwidth_gbps=100):
        self.device1 = device1  # Server or Switch object
        self.device2 = device2  # Server or Switch object
        self.initial_bandwidth_gbps = bandwidth_gbps  # Store initial
        self.bandwidth_gbps = bandwidth_gbps

    def __repr__(self):
        d1_id = self.device1.id if hasattr(self.device1, 'id') else str(self.device1)
        d2_id = self.device2.id if hasattr(self.device2, 'id') else str(self.device2)
        return f"Link({d1_id} <-> {d2_id}, bandwidth={self.bandwidth_gbps:.2f}/{self.initial_bandwidth_gbps:.2f}Gbps)"

    def reset_bandwidth(self):
        self.bandwidth_gbps = self.initial_bandwidth_gbps


class NetworkTopology:
    def get_all_switches(self):
        raise NotImplementedError

    def get_all_nodes_for_bfs(self):
        """为BFS准备节点和邻接表 (使用节点ID作为键)。"""
        nodes = self.servers + self.get_all_switches()  # List of Server/Switch objects
        adj = {str(node.id): [] for node in nodes}  # Adjacency list: node_id_str -> [neighbor_id_str]

        for link in self.links:
            d1_id_str = str(link.device1.id)
            d2_id_str = str(link.device2.id)

            if d1_id_str not in adj: adj[d1_id_str] = []
            if d2_id_str not in adj: adj[d2_id_str] = []

            adj[d1_id_str].append(d2_id_str)
            adj[d2_id_str].append(d1_id_str)
        return nodes, adj

    def get_distances_bfs(self):
        """计算所有节点对之间的跳数距离 (使用节点ID作为键)。"""
        nodes, adj = self.get_all_nodes_for_bfs()
        distances = {}

        for start_node_obj in nodes:
            start_node_id_str = str(start_node_obj.id)
            distances[start_node_id_str] = {str(n.id): float('inf') for n in nodes}
            distances[start_node_id_str][start_node_id_str] = 0

            queue = deque([start_node_id_str])
            visited_bfs = {start_node_id_str}

            while queue:
                u_id_str = queue.popleft()
                for v_id_str in adj.get(u_id_str, []):
                    if v_id_str not in visited_bfs:
                        visited_bfs.add(v_id_str)
                        distances[start_node_id_str][v_id_str] = distances[start_node_id_str][u_id_str] + 1
                        queue.append(v_id_str)
        return distances

    def get_ps_node(self, random_selection=True):
        all_sw = self.get_all_switches()
        if not all_sw: return None
        if random_selection:
            return random.choice(all_sw)
        else:
            if hasattr(self, 'core_switches') and self.core_switches:
                return self.core_switches[0]
            if hasattr(self, 'spine_switches') and self.spine_switches:
                return self.spine_switches[0]
            return all_sw[0]

    def reset_network_resources(self):
        for link in self.links:
            link.reset_bandwidth()
        for switch in self.get_all_switches():
            switch.reset_capacity()


class SpineLeafNetwork(NetworkTopology):
    def __init__(self, num_spine_switches=8, num_leaf_switches=8, servers_per_leaf=8,
                 link_bandwidth_gbps=100, switch_processing_capacity_gbps=1000, _build_from_constructor=True):
        self.num_spine_switches = num_spine_switches
        self.num_leaf_switches = num_leaf_switches
        self.servers_per_leaf = servers_per_leaf
        self.link_bandwidth_gbps = link_bandwidth_gbps
        self.switch_processing_capacity_gbps = switch_processing_capacity_gbps

        self.spine_switches = []
        self.leaf_switches = []
        self.servers = []
        self.links = []
        
        if _build_from_constructor:
            self._build_topology()

    def _build_topology(self):
        for i in range(self.num_spine_switches):
            self.spine_switches.append(Switch(id=f"spine{i + 1}", switch_type="spine",
                                              processing_capacity_gbps=self.switch_processing_capacity_gbps))
        server_id_counter = 1
        for i in range(self.num_leaf_switches):
            leaf_switch = Switch(id=f"leaf{i + 1}", switch_type="leaf",
                                 processing_capacity_gbps=self.switch_processing_capacity_gbps)
            self.leaf_switches.append(leaf_switch)
            for spine_switch in self.spine_switches:
                link = Link(leaf_switch, spine_switch, self.link_bandwidth_gbps)
                self.links.append(link)
                leaf_switch.connections.append(spine_switch)
                spine_switch.connections.append(leaf_switch)
            for _ in range(self.servers_per_leaf):
                server = Server(id=f"server{server_id_counter}")
                server_id_counter += 1
                self.servers.append(server)
                server.connected_to = leaf_switch
                link = Link(leaf_switch, server, self.link_bandwidth_gbps)
                self.links.append(link)
                leaf_switch.connections.append(server)

    def get_total_servers(self):
        return len(self.servers)

    def get_all_switches(self):
        return self.spine_switches + self.leaf_switches

    def __repr__(self):
        return (f"SpineLeafNetwork(Spines: {self.num_spine_switches}, Leafs: {self.num_leaf_switches}, "
                f"Servers/Leaf: {self.servers_per_leaf}, Total Servers: {self.get_total_servers()})")

    @classmethod
    def from_json_data(cls, network_json):
        meta = network_json.get("metadata", {})
        # Determine initial parameters for cls constructor, can be overridden by JSON content
        num_spine_from_json = len(network_json.get("nodes", {}).get("spine_switches", []))
        num_leaf_from_json = len(network_json.get("nodes", {}).get("leaf_switches", []))
        
        # Use a default link_bandwidth_gbps and switch_processing_capacity_gbps from class if not in JSON
        # These are more like placeholders when loading detailed JSON.
        instance = cls(num_spine_switches=num_spine_from_json, 
                       num_leaf_switches=num_leaf_from_json, 
                       servers_per_leaf=0, # Will be calculated or implicitly defined by connections
                       _build_from_constructor=False)

        all_nodes_map = {} # Maps ID string to object

        # Create Switches
        sw_capacities = network_json.get("switch_processing_capacities", {})
        default_sw_cap = instance.switch_processing_capacity_gbps

        for sw_id in network_json["nodes"]["spine_switches"]:
            cap = sw_capacities.get(sw_id, default_sw_cap)
            sw = Switch(id=sw_id, switch_type="spine", processing_capacity_gbps=cap)
            instance.spine_switches.append(sw)
            all_nodes_map[sw_id] = sw
        for sw_id in network_json["nodes"]["leaf_switches"]:
            cap = sw_capacities.get(sw_id, default_sw_cap)
            sw = Switch(id=sw_id, switch_type="leaf", processing_capacity_gbps=cap)
            instance.leaf_switches.append(sw)
            all_nodes_map[sw_id] = sw

        # Create Servers
        server_to_leaf_map = network_json.get("server_to_leaf_map", {})
        for server_id in network_json["nodes"]["all_servers"]:
            server = Server(id=server_id)
            instance.servers.append(server)
            all_nodes_map[server_id] = server
            if server_id in server_to_leaf_map:
                leaf_id = server_to_leaf_map[server_id]
                if leaf_id in all_nodes_map and isinstance(all_nodes_map[leaf_id], Switch):
                    server.connected_to = all_nodes_map[leaf_id]
        
        # Create Links
        default_link_bw = instance.link_bandwidth_gbps
        for link_data in network_json.get("links", {}):
            dev1_id = link_data["source"]
            dev2_id = link_data["target"]
            bandwidth = link_data.get("bandwidth", default_link_bw)

            if dev1_id in all_nodes_map and dev2_id in all_nodes_map:
                dev1_obj = all_nodes_map[dev1_id]
                dev2_obj = all_nodes_map[dev2_id]
                link = Link(dev1_obj, dev2_obj, bandwidth_gbps=bandwidth)
                instance.links.append(link)
                # Switch.connections is not strictly used by BFS in get_distances_bfs as it builds adj from links
                # but populating for consistency if other code relies on it.
                if isinstance(dev1_obj, Switch):
                    dev1_obj.connections.append(dev2_obj)
                if isinstance(dev2_obj, Switch):
                    dev2_obj.connections.append(dev1_obj)
            # else:
                # print(f"Warning: Could not find nodes for link {dev1_id} <-> {dev2_id}")
        
        # Update descriptive attributes
        instance.num_spine_switches = len(instance.spine_switches)
        instance.num_leaf_switches = len(instance.leaf_switches)
        if instance.num_leaf_switches > 0:
            instance.servers_per_leaf = len(instance.servers) // instance.num_leaf_switches
        else:
            instance.servers_per_leaf = 0
            
        return instance


class FatTreeNetwork(NetworkTopology):
    def __init__(self, k=4, servers_per_edge_switch=8, link_bandwidth_gbps=100, switch_processing_capacity_gbps=1000):
        if k % 2 != 0: raise ValueError("k 必须是偶数")
        self.k = k
        self.servers_per_edge_switch = servers_per_edge_switch
        self.link_bandwidth_gbps = link_bandwidth_gbps
        self.switch_processing_capacity_gbps = switch_processing_capacity_gbps

        self.core_switches = []
        self.aggregation_switches = []
        self.edge_switches = []
        self.servers = []
        self.links = []
        self._build_topology()

    def _build_topology(self):
        num_pods = self.k
        num_core_switches = (self.k // 2) ** 2
        switches_per_pod_layer = self.k // 2

        core_sw_counter = 1
        for _ in range(num_core_switches):
            self.core_switches.append(Switch(id=f"core{core_sw_counter}", switch_type="core",
                                             processing_capacity_gbps=self.switch_processing_capacity_gbps))
            core_sw_counter += 1

        agg_sw_counter = 1
        edge_sw_counter = 1
        server_id_counter = 1
        all_pods_agg_switches = []
        all_pods_edge_switches = []

        for p_idx in range(num_pods):
            current_pod_agg_switches = []
            for _ in range(switches_per_pod_layer):
                agg_sw = Switch(id=f"agg{agg_sw_counter}", switch_type="aggregation",
                                processing_capacity_gbps=self.switch_processing_capacity_gbps)
                self.aggregation_switches.append(agg_sw)
                current_pod_agg_switches.append(agg_sw)
                agg_sw_counter += 1
            all_pods_agg_switches.append(current_pod_agg_switches)

            current_pod_edge_switches = []
            for _ in range(switches_per_pod_layer):
                edge_sw = Switch(id=f"edge{edge_sw_counter}", switch_type="edge",
                                 processing_capacity_gbps=self.switch_processing_capacity_gbps)
                self.edge_switches.append(edge_sw)
                current_pod_edge_switches.append(edge_sw)
                edge_sw_counter += 1
            all_pods_edge_switches.append(current_pod_edge_switches)

        for p_idx in range(num_pods):
            pod_agg_sws = all_pods_agg_switches[p_idx]
            pod_edge_sws = all_pods_edge_switches[p_idx]
            for edge_sw in pod_edge_sws:
                for agg_sw in pod_agg_sws:
                    link = Link(edge_sw, agg_sw, self.link_bandwidth_gbps)
                    self.links.append(link)
                    edge_sw.connections.append(agg_sw)
                    agg_sw.connections.append(edge_sw)

        for edge_sw in self.edge_switches:
            for _ in range(self.servers_per_edge_switch):
                server = Server(id=f"server{server_id_counter}")
                self.servers.append(server)
                server.connected_to = edge_sw
                link = Link(edge_sw, server, self.link_bandwidth_gbps)
                self.links.append(link)
                edge_sw.connections.append(server)
                server_id_counter += 1

        for p_idx in range(num_pods):
            pod_agg_sws_for_this_pod = all_pods_agg_switches[p_idx]
            for j_agg_idx_in_pod in range(switches_per_pod_layer):
                agg_sw = pod_agg_sws_for_this_pod[j_agg_idx_in_pod]
                for g_core_group_offset in range(switches_per_pod_layer):
                    core_sw_index = (j_agg_idx_in_pod * (self.k // 2)) + g_core_group_offset
                    if core_sw_index < len(self.core_switches):
                        core_sw = self.core_switches[core_sw_index]
                        link = Link(agg_sw, core_sw, self.link_bandwidth_gbps)
                        self.links.append(link)
                        agg_sw.connections.append(core_sw)
                        core_sw.connections.append(agg_sw)
                    else:
                        print(f"Warning: Core switch index {core_sw_index} out of bounds for agg {agg_sw.id}")

    def get_all_switches(self):
        return self.core_switches + self.aggregation_switches + self.edge_switches

    def get_total_servers(self):
        return len(self.servers)

    def __repr__(self):
        return (f"FatTreeNetwork(k={self.k}, Servers/Edge: {self.servers_per_edge_switch}, "
                f"Total Servers: {self.get_total_servers()})")


def optimize_hina_for_fixed_workers(network, job_name, worker_ids_for_this_job, all_distances_str_keys, ps_node_obj):
    if not worker_ids_for_this_job:
        return [], None, []

    model = gp.Model(f"HINAOptimize_{job_name}")
    model.setParam('OutputFlag', 0)
    model.setParam('TimeLimit', 60)  # 设置60秒的求解时间限制

    all_switches_obj_list = network.get_all_switches()
    switch_ids_str = [str(sw.id) for sw in all_switches_obj_list]
    ps_node_id_str = str(ps_node_obj.id)
    aggregation_node_ids_str = list(set(switch_ids_str + [ps_node_id_str]))
    worker_ids_str_list = [str(w_id) for w_id in worker_ids_for_this_job]

    x = model.addVars(worker_ids_str_list, aggregation_node_ids_str, vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="x")
    y = model.addVars(switch_ids_str, aggregation_node_ids_str, vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="y")
    z = model.addVars(switch_ids_str, vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="z")
    bw_vars = model.addVars(worker_ids_str_list, aggregation_node_ids_str, vtype=GRB.CONTINUOUS, lb=0.0, name="bw")
    bs_vars = model.addVars(switch_ids_str, aggregation_node_ids_str, vtype=GRB.CONTINUOUS, lb=0.0, name="bs")
    lambda_rate = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="lambda_rate")
    beta_traffic = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="beta_traffic")

    for s_id in worker_ids_str_list:
        model.addConstr(gp.quicksum(x[s_id, agg_id] for agg_id in aggregation_node_ids_str) == 1, f"C1_{s_id}")
        model.addConstr(gp.quicksum(bw_vars[s_id, agg_id] for agg_id in aggregation_node_ids_str) >= lambda_rate, f"C7_{s_id}")
        server_obj = next((s for s in network.servers if str(s.id) == s_id), None)
        actual_server_link_bw = network.link_bandwidth_gbps
        if server_obj and server_obj.connected_to:
            for link_obj in network.links:
                if (str(link_obj.device1.id) == s_id and str(link_obj.device2.id) == str(server_obj.connected_to.id)) or \
                   (str(link_obj.device2.id) == s_id and str(link_obj.device1.id) == str(server_obj.connected_to.id)):
                    actual_server_link_bw = link_obj.bandwidth_gbps
                    break
        model.addConstr(gp.quicksum(bw_vars[s_id, agg_id] for agg_id in aggregation_node_ids_str) <= actual_server_link_bw, f"C89_MaxServ_{s_id}")
        for agg_id in aggregation_node_ids_str:
            model.addConstr(bw_vars[s_id, agg_id] <= actual_server_link_bw * x[s_id, agg_id], f"LinkBwX_{s_id}_{agg_id}")

    for sw_id in switch_ids_str:
        valid_next_hops_for_y = [nid for nid in aggregation_node_ids_str if nid != sw_id]
        model.addConstr(gp.quicksum(y[sw_id, next_agg_id] for next_agg_id in valid_next_hops_for_y) == z[sw_id], f"C23_{sw_id}")
        if sw_id != ps_node_id_str:
            for s_id_iter in worker_ids_str_list:
                model.addConstr(x[s_id_iter, sw_id] <= z[sw_id], f"C4_{s_id_iter}_{sw_id}")
            for prev_sw_id_iter in switch_ids_str:
                if sw_id != prev_sw_id_iter:
                    model.addConstr(y[prev_sw_id_iter, sw_id] <= z[sw_id], f"C5_{prev_sw_id_iter}_{sw_id}")
            incoming_x_to_sw_id = gp.quicksum(x[s_id_iter, sw_id] for s_id_iter in worker_ids_str_list)
            incoming_y_to_sw_id = gp.quicksum(y[prev_sw_id, sw_id] for prev_sw_id in switch_ids_str if prev_sw_id != sw_id)
            model.addConstr(incoming_x_to_sw_id + incoming_y_to_sw_id >= 2 * z[sw_id], f"C6_{sw_id}")

        for next_agg_id in valid_next_hops_for_y:
            actual_link_capacity_sw_next = network.link_bandwidth_gbps
            link_found_y = False
            for link_obj in network.links:
                if (str(link_obj.device1.id) == sw_id and str(link_obj.device2.id) == next_agg_id) or \
                   (str(link_obj.device2.id) == sw_id and str(link_obj.device1.id) == next_agg_id):
                    actual_link_capacity_sw_next = link_obj.bandwidth_gbps
                    link_found_y = True
                    break
            if link_found_y:
                model.addConstr(bs_vars[sw_id, next_agg_id] <= actual_link_capacity_sw_next * y[sw_id, next_agg_id], f"LinkBsY_{sw_id}_{next_agg_id}")
            else:
                if next_agg_id in switch_ids_str: # Check if next_agg_id is actually a switch
                     model.addConstr(y[sw_id, next_agg_id] == 0, f"ForceY0_NoDirectLink_Switch_{sw_id}_{next_agg_id}")
                # Ensure bs is 0 if y is 0
                model.addConstr(bs_vars[sw_id, next_agg_id] <= DEFAULT_MAX_RATE_GBPS * y[sw_id, next_agg_id], f"LinkBsY_General_{sw_id}_{next_agg_id}")

        if sw_id != ps_node_id_str:
            for s_id_worker in worker_ids_str_list:
                model.addConstr(bw_vars[s_id_worker, sw_id] <= gp.quicksum(bs_vars[sw_id, next_agg] for next_agg in valid_next_hops_for_y) + DEFAULT_MAX_RATE_GBPS * (1 - x[s_id_worker, sw_id]), f"C11_RateProp_w_sw_{s_id_worker}_{sw_id}")
            for prev_sw_id_iter in switch_ids_str:
                if sw_id != prev_sw_id_iter:
                    model.addConstr(bs_vars[prev_sw_id_iter, sw_id] <= gp.quicksum(bs_vars[sw_id, next_agg] for next_agg in valid_next_hops_for_y) + DEFAULT_MAX_RATE_GBPS * (1 - y[prev_sw_id_iter, sw_id]), f"C12_RateProp_sw_sw_{prev_sw_id_iter}_{sw_id}")

        current_switch_obj = next((s_obj for s_obj in all_switches_obj_list if str(s_obj.id) == sw_id), None)
        C_d_val = current_switch_obj.processing_capacity_gbps if current_switch_obj else DEFAULT_MAX_RATE_GBPS
        sum_incoming_bw_to_sw = gp.quicksum(bw_vars[s_id_iter, sw_id] for s_id_iter in worker_ids_str_list)
        sum_incoming_bs_to_sw = gp.quicksum(bs_vars[prev_sw, sw_id] for prev_sw in switch_ids_str if prev_sw != sw_id)
        if sw_id != ps_node_id_str:
            model.addConstr(sum_incoming_bw_to_sw + sum_incoming_bs_to_sw <= C_d_val * z[sw_id], f"C13_SwitchProcCap_{sw_id}")

    C_alpha_val = ps_node_obj.processing_capacity_gbps if hasattr(ps_node_obj, 'processing_capacity_gbps') else DEFAULT_MAX_RATE_GBPS * 10
    sum_incoming_bw_to_ps = gp.quicksum(bw_vars[s_id, ps_node_id_str] for s_id in worker_ids_str_list)
    sum_incoming_bs_to_ps = gp.quicksum(bs_vars[sw_iter, ps_node_id_str] for sw_iter in switch_ids_str if sw_iter != ps_node_id_str)
    model.addConstr(sum_incoming_bw_to_ps + sum_incoming_bs_to_ps <= C_alpha_val, "C14_PSProcCap")

    traffic_terms = []
    for s_id_key in worker_ids_str_list:
        for agg_id_key in aggregation_node_ids_str:
            dist_s_agg = all_distances_str_keys.get(s_id_key, {}).get(agg_id_key, 1000)
            traffic_terms.append(bw_vars[s_id_key, agg_id_key] * dist_s_agg)
    for sw1_id_key in switch_ids_str:
        for next_agg_id_key in aggregation_node_ids_str:
            if sw1_id_key == next_agg_id_key: continue
            dist_sw_next = all_distances_str_keys.get(sw1_id_key, {}).get(next_agg_id_key, 1000)
            traffic_terms.append(bs_vars[sw1_id_key, next_agg_id_key] * dist_sw_next)
    model.addConstr(beta_traffic == gp.quicksum(traffic_terms), "C15_BetaTrafficDef")

    model.setObjective(lambda_rate - OBJECTIVE_WEIGHT_W * beta_traffic, GRB.MAXIMIZE)

    try:
        model.optimize()
    except gp.GurobiError as e:
        print(f"Gurobi error during HINA optimization for job {job_name}: {e}")
        return [], None, []

    job_route_links_with_throughput = []
    solved_lambda_gbps = None
    active_switch_ids_in_job_strs = []

    if model.status == GRB.OPTIMAL or model.status == GRB.SUBOPTIMAL:
        try:
            solved_lambda_gbps = lambda_rate.X
            if solved_lambda_gbps < 1e-6:
                return [], None, []
            for s_id_k in worker_ids_str_list:
                for agg_id_k in aggregation_node_ids_str:
                    if x[s_id_k, agg_id_k].X > 0.5 and bw_vars[s_id_k, agg_id_k].X > 1e-6:
                        throughput = bw_vars[s_id_k, agg_id_k].X
                        job_route_links_with_throughput.append((s_id_k, agg_id_k, throughput))
            for sw1_id_k in switch_ids_str:
                if z[sw1_id_k].X > 0.5:
                    active_switch_ids_in_job_strs.append(sw1_id_k)
                for next_agg_id_k in aggregation_node_ids_str:
                    if next_agg_id_k != sw1_id_k and y[sw1_id_k, next_agg_id_k].X > 0.5 and bs_vars[sw1_id_k, next_agg_id_k].X > 1e-6:
                        throughput = bs_vars[sw1_id_k, next_agg_id_k].X
                        job_route_links_with_throughput.append((sw1_id_k, next_agg_id_k, throughput))
            if not job_route_links_with_throughput and solved_lambda_gbps > 1e-6:
                return [], None, []
            return job_route_links_with_throughput, solved_lambda_gbps, active_switch_ids_in_job_strs
        except (gp.GurobiError, AttributeError) as ge_sol:
            return [], None, []
    else:
        return [], None, []


_default_job_counter = 0 # This global variable will track the next job number

# MODIFIED function to start job names from job0
def generate_default_job_name():
    global _default_job_counter
    name = f"job{_default_job_counter}" # Use current counter value for the name
    _default_job_counter += 1          # Increment for the next job
    # print(f"Generated job name: {name}") # Optional: for debugging
    return name


def sort_key_alpha_numeric(item_id_str):
    match = re.fullmatch(r'([a-zA-Z_]+)(\d+)', item_id_str)
    if match:
        text_part, num_part = match.groups()
        type_order = {"server": 0, "edge": 1, "leaf": 1, "agg": 2, "aggregation": 2, "spine": 3, "core": 4, "job": 5, "ps": -1}
        return (type_order.get(text_part.lower(), 99), int(num_part))
    return (str(item_id_str).lower(), 0)


def run_placement_simulation(network_topology_name_str, network_instance_obj, jobs_definitions_list, use_hina_flag=False):
    print(f"\n===== {network_topology_name_str} 网络作业放置模拟 ({'HINA' if use_hina_flag else 'Random'}) =====")
    network_instance_obj.reset_network_resources()
    for s_obj_server in network_instance_obj.servers: s_obj_server.release_job()

    print(f"网络类型: {network_instance_obj}")
    print(f"总服务器数: {network_instance_obj.get_total_servers()}")
    print("-" * 60)

    global _default_job_counter
    _default_job_counter = 0 # Reset counter at the beginning of each simulation run

    total_hina_throughput_accumulator = 0.0
    successfully_placed_jobs_count = 0
    all_distances_for_hina = None
    ps_node_for_hina_obj = None

    if use_hina_flag:
        print("Calculating distances for HINA...")
        all_distances_for_hina = network_instance_obj.get_distances_bfs()
        ps_node_for_hina_obj = network_instance_obj.get_ps_node(random_selection=True)
        if ps_node_for_hina_obj is None:
            print("错误：HINA需要一个PS节点，但未能从拓扑中选择!")
            return 0, 0
        print(f"HINA PS Node designated as: {ps_node_for_hina_obj.id}")

    for job_idx, (job_name_spec, num_servers_required) in enumerate(jobs_definitions_list):
        current_job_actual_name = job_name_spec if job_name_spec is not None else generate_default_job_name()
        selected_server_objects_for_job = []
        final_job_route_links_with_throughput = []
        achieved_lambda_for_job = None
        placement_successful_this_job = False

        if use_hina_flag:
            if ps_node_for_hina_obj is None or all_distances_for_hina is None:
                print(f"{current_job_actual_name}: HINA prerequisites not met. Job skipped.")
                continue

            available_server_objects = [s for s in network_instance_obj.servers if not s.is_occupied]
            if len(available_server_objects) < num_servers_required:
                print(f"{current_job_actual_name}: Not enough available servers (Need {num_servers_required}, Have {len(available_server_objects)}). Job skipped.")
            else:
                selected_server_objects_for_job = random.sample(available_server_objects, num_servers_required)
                worker_ids_for_hina_strs = [str(s.id) for s in selected_server_objects_for_job]

                hina_route_links_tp, hina_lambda, active_sw_ids_for_job = optimize_hina_for_fixed_workers(
                    network_instance_obj, current_job_actual_name, worker_ids_for_hina_strs,
                    all_distances_for_hina, ps_node_for_hina_obj
                )

                if hina_lambda is not None and hina_lambda > 1e-6 and hina_route_links_tp:
                    for s_obj in selected_server_objects_for_job: s_obj.assign_job(current_job_actual_name)
                    final_job_route_links_with_throughput = hina_route_links_tp
                    achieved_lambda_for_job = hina_lambda
                    total_hina_throughput_accumulator += achieved_lambda_for_job
                    successfully_placed_jobs_count += 1
                    placement_successful_this_job = True

                    # Update Network Resources based on HINA solution (Bandwidth reduction on links)
                    for u_id_str_route, v_id_str_route, segment_throughput in final_job_route_links_with_throughput:
                        if segment_throughput > 1e-6:
                            link_found_for_update = False
                            for link_obj_net in network_instance_obj.links:
                                l_dev1_id = str(link_obj_net.device1.id)
                                l_dev2_id = str(link_obj_net.device2.id)
                                if (l_dev1_id == u_id_str_route and l_dev2_id == v_id_str_route) or \
                                   (l_dev1_id == v_id_str_route and l_dev2_id == u_id_str_route):
                                    link_obj_net.bandwidth_gbps = max(0, link_obj_net.bandwidth_gbps - segment_throughput)
                                    link_found_for_update = True
                                    break
                            # if not link_found_for_update:
                            #     print(f"Warning: Job {current_job_actual_name} - Link {u_id_str_route}<->{v_id_str_route} ... not found for update.")

                    # Processing capacity reduction on active aggregation switches
                    for active_sw_id_str in active_sw_ids_for_job:
                        if active_sw_id_str == str(ps_node_for_hina_obj.id):
                            continue
                        sw_obj_to_update = next((sw for sw in network_instance_obj.get_all_switches() if str(sw.id) == active_sw_id_str), None)
                        if sw_obj_to_update:
                            sw_obj_to_update.processing_capacity_gbps = max(0, sw_obj_to_update.processing_capacity_gbps - achieved_lambda_for_job)

                    # Processing capacity reduction on the PS node
                    if hasattr(ps_node_for_hina_obj, 'processing_capacity_gbps'):
                        total_traffic_to_ps_for_this_job = num_servers_required * achieved_lambda_for_job
                        ps_node_for_hina_obj.processing_capacity_gbps = max(0, ps_node_for_hina_obj.processing_capacity_gbps - total_traffic_to_ps_for_this_job)
                else:
                    selected_server_objects_for_job = [] # Release servers if HINA failed
        else: # Basic Random Placement
            available_server_objects_rnd = [s for s in network_instance_obj.servers if not s.is_occupied]
            if len(available_server_objects_rnd) >= num_servers_required:
                selected_server_objects_for_job = random.sample(available_server_objects_rnd, num_servers_required)
                for s_obj in selected_server_objects_for_job: s_obj.assign_job(current_job_actual_name)
                successfully_placed_jobs_count += 1
                placement_successful_this_job = True

        if placement_successful_this_job:
            worker_server_ids_str_sorted = sorted([str(s.id) for s in selected_server_objects_for_job], key=sort_key_alpha_numeric)
            print(f"{current_job_actual_name}: {worker_server_ids_str_sorted}")
            if use_hina_flag and achieved_lambda_for_job is not None:
                print(f"{current_job_actual_name} 总吞吐量 (lambda_rate): {achieved_lambda_for_job:.2f} Gbps")
                if final_job_route_links_with_throughput:
                    # MODIFICATION START
                    display_route_links_tp = sorted(final_job_route_links_with_throughput,
                                                    key=lambda x_link: (sort_key_alpha_numeric(str(x_link[0])), sort_key_alpha_numeric(str(x_link[1]))))
                    num_links = len(display_route_links_tp)
                    # Create list of tuples (u, v) without throughput for the new output format
                    link_tuples_for_output = [(u_str, v_str) for u_str, v_str, _ in display_route_links_tp]
                    print(f"{current_job_actual_name}({num_links} links):{link_tuples_for_output}")
                    # MODIFICATION END
        elif use_hina_flag: # HINA was used but failed
            print(f"{current_job_actual_name}: HINA 未能成功放置。")

    print("-" * 60)
    if use_hina_flag:
        print(f"本次模拟HINA作业总吞吐量 (所有成功作业的lambda_rate之和): {total_hina_throughput_accumulator:.2f} Gbps")
        print(f"成功放置的HINA作业数量: {successfully_placed_jobs_count}")
    else:
        print(f"Total jobs successfully placed (Random): {successfully_placed_jobs_count}")
    print("=" * 60)
    return total_hina_throughput_accumulator, successfully_placed_jobs_count


if __name__ == "__main__":
    random.seed(42)

    input_json_path = "generated_data/spine8_leaf8_servers64_seed42.json"
    output_json_path = "routing_results/spine8_leaf8_servers64_seed42_hina.json"

    try:
        with open(input_json_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Input file not found at {input_json_path}")
        exit(1)
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {input_json_path}")
        exit(1)
    
    network_json_data = data.get("network_json")
    jobs_json_data = data.get("jobs_json")

    if not network_json_data or not jobs_json_data:
        print("Error: JSON file must contain 'network_json' and 'jobs_json' keys.")
        exit(1)

    network_instance = SpineLeafNetwork.from_json_data(network_json_data)
    all_distances_for_hina = network_instance.get_distances_bfs()
    all_jobs_results_hina_format = {}

    all_node_objects_map = {str(s.id): s for s in network_instance.servers}
    all_node_objects_map.update({str(sw.id): sw for sw in network_instance.get_all_switches()})

    for job_idx, job_data in enumerate(jobs_json_data):
        job_id_from_json = job_data.get('id', job_idx) # Use 'id' field or fallback to index
        job_name_for_model = f"job{job_id_from_json}"
        
        worker_ids_for_hina_strs = [str(w_id) for w_id in job_data.get("workers", [])]
        if not worker_ids_for_hina_strs:
            # print(f"Job {job_name_for_model}: No workers specified. Skipping job.")
            all_jobs_results_hina_format[str(job_idx)] = []
            continue

        ps_switch_id = job_data.get("ps_leaf")
        if not ps_switch_id:
            # print(f"Job {job_name_for_model}: 'ps_leaf' not specified. Skipping job.")
            all_jobs_results_hina_format[str(job_idx)] = []
            continue
            
        if ps_switch_id not in all_node_objects_map or not isinstance(all_node_objects_map[ps_switch_id], Switch):
            # print(f"Job {job_name_for_model}: PS switch '{ps_switch_id}' not found or not a switch. Skipping job.")
            all_jobs_results_hina_format[str(job_idx)] = []
            continue
        
        ps_node_for_hina_obj = all_node_objects_map[ps_switch_id]
        num_servers_for_job = len(worker_ids_for_hina_strs)

        hina_route_links_tp, hina_lambda, active_sw_ids_for_job = optimize_hina_for_fixed_workers(
            network_instance, job_name_for_model, worker_ids_for_hina_strs,
            all_distances_for_hina, ps_node_for_hina_obj
        )

        current_job_links_output = []
        if hina_lambda is not None and hina_lambda > 1e-6 and hina_route_links_tp:
            for u_id_str_route, v_id_str_route, segment_throughput in hina_route_links_tp:
                current_job_links_output.append([u_id_str_route, v_id_str_route])

                if segment_throughput > 1e-6:
                    link_found_for_update = False
                    for link_obj_net in network_instance.links:
                        l_dev1_id = str(link_obj_net.device1.id)
                        l_dev2_id = str(link_obj_net.device2.id)
                        if (l_dev1_id == u_id_str_route and l_dev2_id == v_id_str_route) or \
                           (l_dev1_id == v_id_str_route and l_dev2_id == u_id_str_route):
                            link_obj_net.bandwidth_gbps = max(0, link_obj_net.bandwidth_gbps - segment_throughput)
                            link_found_for_update = True
                            break
            
            for active_sw_id_str in active_sw_ids_for_job:
                if active_sw_id_str == str(ps_node_for_hina_obj.id):
                    continue
                if active_sw_id_str in all_node_objects_map and isinstance(all_node_objects_map[active_sw_id_str], Switch):
                    sw_obj_to_update = all_node_objects_map[active_sw_id_str]
                    sw_obj_to_update.processing_capacity_gbps = max(0, sw_obj_to_update.processing_capacity_gbps - hina_lambda)

            if hasattr(ps_node_for_hina_obj, 'processing_capacity_gbps'):
                total_traffic_to_ps_for_this_job = num_servers_for_job * hina_lambda
                ps_node_for_hina_obj.processing_capacity_gbps = max(0, ps_node_for_hina_obj.processing_capacity_gbps - total_traffic_to_ps_for_this_job)
            
            current_job_links_output.sort(key=lambda x_link: (sort_key_alpha_numeric(str(x_link[0])), sort_key_alpha_numeric(str(x_link[1]))))
            all_jobs_results_hina_format[str(job_idx)] = current_job_links_output
        else:
            all_jobs_results_hina_format[str(job_idx)] = []
            
    try:
        with open(output_json_path, 'w') as outfile:
            json.dump(all_jobs_results_hina_format, outfile, indent=4)
        # print(f"Results successfully saved to {output_json_path}")
    except IOError:
        print(f"Error: Could not write results to {output_json_path}")

    # spine_leaf_params = {
    #     "num_spine_switches": 8, "num_leaf_switches": 8, "servers_per_leaf": 8,
    #     "link_bandwidth_gbps": 100, "switch_processing_capacity_gbps": 1000
    # }
    # spine_leaf_net_hina = SpineLeafNetwork(**spine_leaf_params)
    # run_placement_simulation("Spine-Leaf (HINA)", spine_leaf_net_hina, job_definitions_sequence, use_hina_flag=True)

    # ft_k_val = 4
    # ft_servers_per_edge_val = 8
    # fat_tree_net_hina = FatTreeNetwork(k=ft_k_val, servers_per_edge_switch=ft_servers_per_edge_val,
    #                                    link_bandwidth_gbps=100, switch_processing_capacity_gbps=1000)
    # run_placement_simulation("Fat-Tree (HINA)", fat_tree_net_hina, job_definitions_sequence, use_hina_flag=True)