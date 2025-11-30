import random
import gurobipy as gp
from gurobipy import GRB
from collections import deque
import re
import json
from typing import Optional
import os
import time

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
    # ... (这部分类定义与原文件完全相同，为简洁起见省略)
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
            return rng.choice(all_sw)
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
    # ... (这部分类定义与原文件完全相同，为简洁起见省略)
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
                if isinstance(dev1_obj, Switch):
                    dev1_obj.connections.append(dev2_obj)
                if isinstance(dev2_obj, Switch):
                    dev2_obj.connections.append(dev1_obj)
        
        # Update descriptive attributes
        instance.num_spine_switches = len(instance.spine_switches)
        instance.num_leaf_switches = len(instance.leaf_switches)
        if instance.num_leaf_switches > 0:
            instance.servers_per_leaf = len(instance.servers) // instance.num_leaf_switches
        else:
            instance.servers_per_leaf = 0
            
        return instance


class FatTreeNetwork(NetworkTopology):
    # ... (这部分类定义与原文件完全相同，为简洁起见省略)
    def __init__(self, k=4, servers_per_edge_switch=8, link_bandwidth_gbps=100, switch_processing_capacity_gbps=1000, _build_from_constructor=True):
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
        if _build_from_constructor:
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

    @classmethod
    def from_json_data(cls, network_json):
        meta = network_json.get("metadata", {})
        k = meta.get("k", 4)
        servers_per_edge = meta.get("servers_per_edge", 8)

        # We create an empty instance and populate it from json.
        instance = cls(k=k, servers_per_edge_switch=servers_per_edge, _build_from_constructor=False)

        all_nodes_map = {}  # Maps ID string to object

        # Create Switches from JSON
        sw_capacities = network_json.get("switch_processing_capacities", {})
        default_sw_cap = instance.switch_processing_capacity_gbps

        # Core, Aggregation, Edge switches
        for sw_type_key, sw_list, sw_type_name in [
            ("core_switches", instance.core_switches, "core"),
            ("agg_switches", instance.aggregation_switches, "aggregation"),
            ("edge_switches", instance.edge_switches, "edge"),
        ]:
            for sw_id in network_json["nodes"][sw_type_key]:
                cap = sw_capacities.get(sw_id, default_sw_cap)
                sw = Switch(id=sw_id, switch_type=sw_type_name, processing_capacity_gbps=cap)
                sw_list.append(sw)
                all_nodes_map[sw_id] = sw

        # Create Servers and map to edge switches
        edge_to_server_map = network_json.get("edge_to_server_map", {})
        server_to_edge_map = {}
        for edge_id, server_list in edge_to_server_map.items():
            for server_id in server_list:
                server_to_edge_map[server_id] = edge_id

        for server_id in network_json["nodes"]["all_servers"]:
            server = Server(id=server_id)
            instance.servers.append(server)
            all_nodes_map[server_id] = server
            if server_id in server_to_edge_map:
                edge_id = server_to_edge_map[server_id]
                if edge_id in all_nodes_map and isinstance(all_nodes_map[edge_id], Switch):
                    server.connected_to = all_nodes_map[edge_id]

        # Create Links
        default_link_bw = instance.link_bandwidth_gbps
        links_data = network_json.get("links", {}).get("potential_links_with_bandwidth", [])
        
        for link_data in links_data:
            dev1_id = link_data["source"]
            dev2_id = link_data["target"]
            bandwidth = link_data.get("bandwidth", default_link_bw)

            if dev1_id in all_nodes_map and dev2_id in all_nodes_map:
                dev1_obj = all_nodes_map[dev1_id]
                dev2_obj = all_nodes_map[dev2_id]
                link = Link(dev1_obj, dev2_obj, bandwidth_gbps=bandwidth)
                instance.links.append(link)
                # Populate connections for BFS
                if isinstance(dev1_obj, Switch):
                    dev1_obj.connections.append(dev2_obj)
                if isinstance(dev2_obj, Switch):
                    dev2_obj.connections.append(dev1_obj)

        instance.k = meta.get("k", instance.k)
        if len(instance.edge_switches) > 0:
            instance.servers_per_edge_switch = meta.get("servers_per_edge", 0)
        else:
            instance.servers_per_edge_switch = 0
            
        return instance


# #############################################################################
# ##########               函数修改的核心区域 STARTS HERE                ##########
# #############################################################################

def solve_hina_relaxation(network, job_name, worker_ids_for_this_job, all_distances_str_keys, ps_node_obj):
    """
    Sets up and solves the HINA linear programming relaxation problem.
    Returns the raw solution variables if successful.
    """
    if not worker_ids_for_this_job:
        return None, {}

    model = gp.Model(f"HINAOptimize_{job_name}")
    model.setParam('OutputFlag', 0)
    model.setParam('NonConvex', 2)
    model.setParam('TimeLimit', 600)  # 将求解时间限制减少到10分钟

    all_switches_obj_list = network.get_all_switches()
    all_switch_ids_str_set = {str(sw.id) for sw in all_switches_obj_list}
    ps_node_id_str = str(ps_node_obj.id)

    # --- Heuristic to Prune Potential Aggregation Nodes ---
    # Instead of all switches, we only consider switches in worker pods, the PS pod, 
    # and core switches as potential aggregation points. This dramatically reduces the problem size for Gurobi.
    def get_pod_from_switch_id(sw_id):
        if 'pod' not in str(sw_id): return None
        try:
            return int(str(sw_id).split('_')[0].replace('pod', ''))
        except (ValueError, IndexError):
            return None

    worker_server_objs = [s for s in network.servers if str(s.id) in worker_ids_for_this_job]
    worker_edge_sw_ids = {str(s.connected_to.id) for s in worker_server_objs if s.connected_to}
    worker_pods = {get_pod_from_switch_id(sw_id) for sw_id in worker_edge_sw_ids}
    worker_pods.discard(None)
    ps_pod = get_pod_from_switch_id(ps_node_id_str)

    pruned_agg_switch_ids = set()
    for sw_id in all_switch_ids_str_set:
        if 'core' in sw_id:
            pruned_agg_switch_ids.add(sw_id)
            continue
        sw_pod = get_pod_from_switch_id(sw_id)
        if sw_pod is not None and (sw_pod in worker_pods or sw_pod == ps_pod):
            pruned_agg_switch_ids.add(sw_id)
    
    # The PS node itself is always a potential aggregator
    pruned_agg_switch_ids.add(ps_node_id_str)
    
    aggregation_node_ids_str = sorted(list(pruned_agg_switch_ids))
    switch_ids_str = sorted(list(all_switch_ids_str_set))
    # --- End of Heuristic Pruning ---
    
    worker_ids_str_list = [str(w_id) for w_id in worker_ids_for_this_job]

    # --- 1. 求解松弛问题 (这部分与原代码完全相同) ---
    x = model.addVars(worker_ids_str_list, aggregation_node_ids_str, vtype=GRB.CONTINUOUS,lb = 0.0,ub = 1.0, name="x")
    y = model.addVars(switch_ids_str, aggregation_node_ids_str, vtype=GRB.CONTINUOUS,lb = 0.0,ub = 1.0, name="y")
    z = model.addVars(switch_ids_str, vtype=GRB.CONTINUOUS,lb = 0.0,ub = 1.0, name="z")
    bw_vars = model.addVars(worker_ids_str_list, aggregation_node_ids_str, vtype=GRB.CONTINUOUS, lb=0.0, name="bw")
    bs_vars = model.addVars(switch_ids_str, aggregation_node_ids_str, vtype=GRB.CONTINUOUS, lb=0.0, name="bs")
    lambda_rate = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="lambda_rate")
    beta_traffic = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="beta_traffic")

    # (所有约束都与原代码相同)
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
            # Constraints C4, C5, C6 are only valid for switches that are potential aggregation points
            if sw_id in aggregation_node_ids_str:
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
            # Constraints C11 and C12 are only valid for switches that are potential aggregation points
            if sw_id in aggregation_node_ids_str:
                for s_id_worker in worker_ids_str_list:
                    model.addConstr(bw_vars[s_id_worker, sw_id] <= gp.quicksum(bs_vars[sw_id, next_agg] for next_agg in valid_next_hops_for_y) + DEFAULT_MAX_RATE_GBPS * (1 - x[s_id_worker, sw_id]), f"C11_RateProp_w_sw_{s_id_worker}_{sw_id}")
                for prev_sw_id_iter in switch_ids_str:
                    if sw_id != prev_sw_id_iter:
                        model.addConstr(bs_vars[prev_sw_id_iter, sw_id] <= gp.quicksum(bs_vars[sw_id, next_agg] for next_agg in valid_next_hops_for_y) + DEFAULT_MAX_RATE_GBPS * (1 - y[prev_sw_id_iter, sw_id]), f"C12_RateProp_sw_sw_{prev_sw_id_iter}_{sw_id}")

        current_switch_obj = next((s_obj for s_obj in all_switches_obj_list if str(s_obj.id) == sw_id), None)
        C_d_val = current_switch_obj.processing_capacity_gbps if current_switch_obj else DEFAULT_MAX_RATE_GBPS
        sum_incoming_bw_to_sw = gp.quicksum(bw_vars[s_id_iter, sw_id] for s_id_iter in worker_ids_str_list if sw_id in aggregation_node_ids_str)
        sum_incoming_bs_to_sw = gp.quicksum(bs_vars[prev_sw, sw_id] for prev_sw in switch_ids_str if prev_sw != sw_id and sw_id in aggregation_node_ids_str)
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
        print(f"Gurobi error during HINA relaxation for job {job_name}: {e}")
        return model.status, {}

    if model.status in [GRB.OPTIMAL, GRB.SUBOPTIMAL]:
        try:
            solution = {
                'x_sol': model.getAttr('X', x),
                'y_sol': model.getAttr('X', y),
                'bw_sol': model.getAttr('X', bw_vars),
                'bs_sol': model.getAttr('X', bs_vars),
                'lambda_gbps': lambda_rate.X,
                'worker_ids_str_list': worker_ids_str_list,
                'aggregation_node_ids_str': aggregation_node_ids_str,
                'ps_node_id_str': ps_node_id_str
            }
            return model.status, solution
        except (gp.GurobiError, AttributeError) as ge_sol:
            print(f"Error extracting Gurobi solution for {job_name}: {ge_sol}")
            return model.status, {}
    else:
        return model.status, {}


def randomized_rounding_hina(solution: dict, all_paths: dict, ps: str, my_seed: Optional[int] = 42):
    """
    Performs randomized rounding on a HINA relaxation solution to produce a final routing.
    """
    x_sol = solution['x_sol']
    # y_sol is not used in this new routing logic
    # y_sol = solution['y_sol'] 
    solved_lambda_gbps = solution['lambda_gbps']
    worker_ids_str_list = solution['worker_ids_str_list']
    aggregation_node_ids_str = solution['aggregation_node_ids_str']
    ps_node_id_str = solution['ps_node_id_str']

    if solved_lambda_gbps < 1e-6:
        return [], [], None

    rng = random.Random(my_seed)
    
    job_route_links = set()
    active_switch_ids_in_job_strs = set()
    
    for s_id in worker_ids_str_list:
        population_agg = [agg_id for agg_id in aggregation_node_ids_str if x_sol.get((s_id, agg_id), 0) > 1e-6]
        weights_agg = [x_sol.get((s_id, agg_id), 0) for agg_id in population_agg]

        if not population_agg or sum(weights_agg) < 1e-6:
            # Fallback for workers that couldn't be assigned a probabilistic path
            path = all_paths.get((s_id, ps_node_id_str), [])
            for i in range(len(path) - 1):
                job_route_links.add((path[i], path[i+1]))
                if not path[i].startswith('server'): active_switch_ids_in_job_strs.add(path[i])
                if not path[i+1].startswith('server'): active_switch_ids_in_job_strs.add(path[i+1])
            continue

        next_hop = rng.choices(population_agg, weights=weights_agg, k=1)[0]
        
        # Construct path from worker to aggregator
        worker_agg_path = all_paths.get((s_id, next_hop), [])
        for i in range(len(worker_agg_path) - 1):
            job_route_links.add((worker_agg_path[i], worker_agg_path[i+1]))
            if not worker_agg_path[i].startswith('server'): active_switch_ids_in_job_strs.add(worker_agg_path[i])
            if not worker_agg_path[i+1].startswith('server'): active_switch_ids_in_job_strs.add(worker_agg_path[i+1])
        
        # Construct path from aggregator to PS
        agg_ps_path = all_paths.get((next_hop, ps), [])
        for i in range(len(agg_ps_path) - 1):
            job_route_links.add((agg_ps_path[i], agg_ps_path[i+1]))
            if not agg_ps_path[i].startswith('server'): active_switch_ids_in_job_strs.add(agg_ps_path[i])
            if not agg_ps_path[i+1].startswith('server'): active_switch_ids_in_job_strs.add(agg_ps_path[i+1])

    if ps_node_id_str in active_switch_ids_in_job_strs:
        active_switch_ids_in_job_strs.remove(ps_node_id_str)
    
    if not job_route_links:
        return [], [], None

    return list(job_route_links), list(active_switch_ids_in_job_strs), solved_lambda_gbps

# #############################################################################
# ##########                函数修改的核心区域 ENDS HERE                 ##########
# #############################################################################

_default_job_counter = 0

def generate_default_job_name():
    global _default_job_counter
    name = f"job{_default_job_counter}"
    _default_job_counter += 1
    return name


def sort_key_alpha_numeric(s):
    """
    Sorts strings in a 'natural' way, handling numbers correctly.
    e.g., 'item2' comes before 'item10'.
    """
    # Splits the string into text and number parts
    # e.g., "pod1_agg2" -> ['pod', 1, '_agg', 2, '']
    parts = re.split('([0-9]+)', str(s))
    # Convert numeric parts to int for proper sorting
    # This ensures that list elements are comparable (str vs str, int vs int)
    parts[1::2] = map(int, parts[1::2])
    return parts


def run_placement_simulation(network_topology_name_str, network_instance_obj, jobs_definitions_list, use_hina_flag=False):
    # ... (这部分与原文件完全相同)
    print(f"\n===== {network_topology_name_str} 网络作业放置模拟 ({'HINA' if use_hina_flag else 'Random'}) =====")
    network_instance_obj.reset_network_resources()
    for s_obj_server in network_instance_obj.servers: s_obj_server.release_job()

    print(f"网络类型: {network_topology_name_str}")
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
                selected_server_objects_for_job = rng.sample(available_server_objects, num_servers_required)
                worker_ids_for_hina_strs = [str(s.id) for s in selected_server_objects_for_job]

                # **** 调用修改后的函数 ****
                status, solution = solve_hina_relaxation(
                    network_instance_obj, current_job_actual_name, worker_ids_for_hina_strs,
                    all_distances_for_hina, ps_node_for_hina_obj
                )

                if status in [GRB.OPTIMAL, GRB.SUBOPTIMAL] and solution.get('lambda_gbps', 0) > 1e-6:
                    for s_obj in selected_server_objects_for_job: s_obj.assign_job(current_job_actual_name)
                    final_job_route_links_with_throughput, active_sw_ids_for_job, achieved_lambda_for_job = randomized_rounding_hina(
                        solution=solution,
                        all_paths=all_paths_cache,
                        ps=str(ps_node_for_hina_obj.id),
                        my_seed=42
                    )
                    total_hina_throughput_accumulator += achieved_lambda_for_job
                    successfully_placed_jobs_count += 1
                    placement_successful_this_job = True

                    # Update Network Resources based on HINA solution (Bandwidth reduction on links)
                    for u_id_str_route, v_id_str_route in final_job_route_links_with_throughput:
                        if u_id_str_route in active_sw_ids_for_job:
                            link_found_for_update = False
                            for link_obj_net in network_instance_obj.links:
                                l_dev1_id = str(link_obj_net.device1.id)
                                l_dev2_id = str(link_obj_net.device2.id)
                                if (l_dev1_id == u_id_str_route and l_dev2_id == v_id_str_route) or \
                                   (l_dev1_id == v_id_str_route and l_dev2_id == u_id_str_route):
                                    link_obj_net.bandwidth_gbps = max(0, link_obj_net.bandwidth_gbps - achieved_lambda_for_job)
                                    link_found_for_update = True
                                    break

                    # Processing capacity reduction on active aggregation switches
                    for active_sw_id_str in active_sw_ids_for_job:
                        if active_sw_id_str == str(ps_node_for_hina_obj.id):
                            continue
                        sw_obj_to_update = next((sw for sw in network_instance_obj.get_all_switches() if str(sw.id) == active_sw_id_str), None)
                        if sw_obj_to_update:
                            sw_obj_to_update.processing_capacity_gbps = max(0, sw_obj_to_update.processing_capacity_gbps - achieved_lambda_for_job)

                    # Processing capacity reduction on the PS node
                    if hasattr(ps_node_for_hina_obj, 'processing_capacity_gbps'):
                        total_traffic_to_ps_for_this_job = len(worker_ids_for_hina_strs) * achieved_lambda_for_job
                        ps_node_for_hina_obj.processing_capacity_gbps = max(0, ps_node_for_hina_obj.processing_capacity_gbps - total_traffic_to_ps_for_this_job)
                else:
                    selected_server_objects_for_job = [] # Release servers if HINA failed
        else: # Basic Random Placement
            available_server_objects_rnd = [s for s in network_instance_obj.servers if not s.is_occupied]
            if len(available_server_objects_rnd) >= num_servers_required:
                selected_server_objects_for_job = rng.sample(available_server_objects_rnd, num_servers_required)
                for s_obj in selected_server_objects_for_job: s_obj.assign_job(current_job_actual_name)
                successfully_placed_jobs_count += 1
                placement_successful_this_job = True

        if placement_successful_this_job:
            worker_server_ids_str_sorted = sorted([str(s.id) for s in selected_server_objects_for_job], key=sort_key_alpha_numeric)
            print(f"{current_job_actual_name}: {worker_server_ids_str_sorted}")
            if use_hina_flag and achieved_lambda_for_job is not None:
                print(f"{current_job_actual_name} 总吞吐量 (lambda_rate): {achieved_lambda_for_job:.2f} Gbps")
                if final_job_route_links_with_throughput:
                    display_route_links_tp = sorted(final_job_route_links_with_throughput,
                                                    key=lambda x_link: (sort_key_alpha_numeric(str(x_link[0])), sort_key_alpha_numeric(str(x_link[1]))))
                    num_links = len(display_route_links_tp)
                    link_tuples_for_output = [(u_str, v_str) for u_str, v_str in display_route_links_tp]
                    print(f"{current_job_actual_name}({num_links} links):{link_tuples_for_output}")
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


def generate_job_links_json(job_links, output_filepath):
    serializable_job_links = {}
    for job_id, links in job_links.items():
        # Convert each set of links to a sorted list of tuples
        serializable_job_links[str(job_id)] = sorted(list(links))

    try:
        output_dir = os.path.dirname(output_filepath)
        os.makedirs(output_dir, exist_ok=True)
        with open(output_filepath, 'w') as f:
            json.dump(serializable_job_links, f, indent=4, sort_keys=True)
        print(f"\nSuccessfully wrote job links to: {output_filepath}")
    except IOError as e:
        print(f"\nError writing to file {output_filepath}: {e}")
    except TypeError as e:
        print(f"\nError serializing data to JSON: {e}. Check data structures in job_links.")

def get_all_shortest_paths(network_matrix):
    """
    计算给定网络矩阵的所有节点对之间的最短路径。
    该函数对每个节点运行一次广度优先搜索（BFS），以找到到所有其他可达节点的最短路径。

    Args:
        network_matrix (dict): 以字典形式表示的网络邻接矩阵。

    Returns:
        dict: 一个字典，其中键是 `(source, target)` 元组，值是表示最短路径的节点列表。
    """
    all_paths = {}
    nodes = list(network_matrix.keys())
    
    for source_node in nodes:
        # 从 source_node 运行BFS以找到到所有其他节点的最短路径
        queue = deque([source_node])
        # prev 字典用于重建路径
        prev = {node: None for node in nodes}
        visited = {source_node}

        while queue:
            current_node = queue.popleft()
            
            # 遍历邻居节点
            # 按排序顺序遍历以确保确定性
            sorted_neighbors = sorted(network_matrix[current_node].keys(), key=sort_key_alpha_numeric)
            for neighbor in sorted_neighbors:
                if network_matrix[current_node][neighbor] == 1 and neighbor not in visited:
                    visited.add(neighbor)
                    prev[neighbor] = current_node
                    queue.append(neighbor)
        
        # 从 source_node 重建到所有已访问节点的路劲
        for target_node in visited:
            # 如果路径已存在（例如从 target_node -> source_node 计算过），则跳过
            if (source_node, target_node) in all_paths:
                continue

            path = []
            curr = target_node
            while curr is not None:
                path.append(curr)
                curr = prev[curr]
            
            # 存储正向和反向路径
            forward_path = path[::-1]
            all_paths[(source_node, target_node)] = forward_path
            all_paths[(target_node, source_node)] = forward_path[::-1]
            
    return all_paths


def get_all_shortest_paths_floyd(network_matrix):
    """
    使用Floyd-Warshall算法计算给定网络矩阵的所有节点对之间的最短路径。
    该算法的时间复杂度为O(V³)，对于稠密图比BFS更高效。

    Args:
        network_matrix (dict): 以字典形式表示的网络邻接矩阵。

    Returns:
        dict: 一个字典，其中键是 `(source, target)` 元组，值是表示最短路径的节点列表。
    """
    nodes = list(network_matrix.keys())
    n = len(nodes)
    
    # 初始化距离矩阵和前驱矩阵
    dist = {}
    next_node = {}
    
    for i in nodes:
        dist[i] = {}
        next_node[i] = {}
        for j in nodes:
            if i == j:
                dist[i][j] = 0
                next_node[i][j] = None
            elif network_matrix[i][j] == 1:
                dist[i][j] = 1
                next_node[i][j] = j
            else:
                dist[i][j] = float('inf')
                next_node[i][j] = None
    
    # Floyd-Warshall主循环
    for k in nodes:
        for i in nodes:
            for j in nodes:
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]
                    next_node[i][j] = next_node[i][k]
    
    # 重建所有路径
    all_paths = {}
    for source in nodes:
        for target in nodes:
            if dist[source][target] == float('inf'):
                continue
                
            # 重建路径
            path = []
            current = source
            while current is not None and current != target:
                path.append(current)
                current = next_node[current][target]
            
            if current == target:
                path.append(target)
                all_paths[(source, target)] = path
                
                # 对于无向图，也存储反向路径
                if (target, source) not in all_paths:
                    all_paths[(target, source)] = path[::-1]
    
    return all_paths


def shortest_path(network_matrix, source, target):
    """
    使用广度优先搜索 (BFS) 算法找到从source到target的最短路径。
    该实现比Bellman-Ford在无权图上更高效。
    
    Args:
        network_matrix: 邻接矩阵（以字典形式），表示网络连接关系
        source: 源节点
        target: 目标节点
        
    Returns:
        list: 从source到target的最短路径上的节点列表
    """
    if source == target:
        return [source]

    nodes = list(network_matrix.keys())
    if source not in nodes or target not in nodes:
        return []

    queue = deque([source])
    # prev字典用于重建路径, key是节点, value是其前驱节点
    prev = {node: None for node in nodes}
    visited = {source}

    path_found = False
    while queue:
        current_node = queue.popleft()
        
        if current_node == target:
            path_found = True
            break

        # 遍历邻居
        for neighbor, connected in network_matrix[current_node].items():
            if connected == 1 and neighbor not in visited:
                visited.add(neighbor)
                prev[neighbor] = current_node
                queue.append(neighbor)
    
    if not path_found:
        return [] # 找不到路径

    # 重建路径
    path = []
    curr = target
    while curr is not None:
        path.append(curr)
        curr = prev[curr]
    
    return path[::-1]  # 反转路径，从source到target

def shortest_path_BellmanFord(network_matrix, source, target):
    """
    使用Bellman-Ford算法找到从source到target的最短路径
    
    Args:
        network_matrix: 邻接矩阵，表示网络连接关系
        source: 源节点
        target: 目标节点
        
    Returns:
        list: 从source到target的最短路径上的节点列表
    """
    # 获取所有节点
    nodes = list(network_matrix.keys())
    n = len(nodes)
    
    # 初始化距离和前驱节点
    dist = {node: float('inf') for node in nodes}
    prev = {node: None for node in nodes}
    dist[source] = 0
    
    # Bellman-Ford主循环
    for _ in range(n-1):
        for u in nodes:
            for v in nodes:
                # 如果存在边u->v且可以松弛
                if network_matrix[u][v] == 1 and dist[u] != float('inf'):
                    if dist[u] + 1 < dist[v]:  # 权重都是1
                        dist[v] = dist[u] + 1
                        prev[v] = u
    
    # 如果无法到达目标节点
    if dist[target] == float('inf'):
        return []
    
    # 重建路径
    path = []
    current = target
    while current is not None:
        path.append(current)
        current = prev[current]
    
    return path[::-1]  # 反转路径，从source到target

def build_network_matrix_from_instance(network_instance):
    """
    从NetworkTopology对象构建用于最短路径计算的邻接矩阵。
    """
    nodes = network_instance.servers + network_instance.get_all_switches()
    all_node_ids = [str(node.id) for node in nodes]
    
    network_matrix = {node_id: {other_node_id: 0 for other_node_id in all_node_ids} for node_id in all_node_ids}

    for link in network_instance.links:
        u_id = str(link.device1.id)
        v_id = str(link.device2.id)
        if u_id in all_node_ids and v_id in all_node_ids:
            network_matrix[u_id][v_id] = 1
            network_matrix[v_id][u_id] = 1
            
    return network_matrix


def workers_to_ps_shortest_path(worker_ids, ps_node_id, all_paths):
    """
    为每个worker找到到PS节点的最短路径，并返回所有路径上的链路集合。

    Args:
        worker_ids (list): worker ID字符串列表。
        ps_node_id (str): PS节点的ID字符串。
        all_paths (dict): 网络的邻接矩阵表示。

    Returns:
        set: 包含所有最短路径中链路元组 `(u, v)` 的集合。
    """
    job_selected_links = set()
    for worker_id in worker_ids:
        # 查找从 worker 到 PS 节点的最短路径
        path = all_paths.get((worker_id, ps_node_id), [])
        
        # 将路径中的所有链路添加到集合中
        for i in range(len(path) - 1):
            job_selected_links.add((path[i], path[i+1]))
            
    return job_selected_links

if __name__ == "__main__":
    my_seed = 42
    #input_filename = "fat_tree_pod4_servers64_jobs8_seed42.json"
    #input_filename = "fat_tree_pod8_servers128_jobs16_seed42.json"
    input_filename = "fat_tree_pod16_servers512_jobs24_seed42.json"
    input_json_path = "generated_data/" + input_filename

    output_filename = f"{input_filename.split('.')[0]}_hina.json"
    output_filepath = os.path.join("routing_results", output_filename)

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

    network_instance = FatTreeNetwork.from_json_data(network_json_data)
    all_distances_for_hina = network_instance.get_distances_bfs()
    all_jobs_results_hina_format = {}

    # 为最短路径计算构建一次邻接矩阵
    network_matrix_for_pathfinding = build_network_matrix_from_instance(network_instance)

    # 预先计算所有最短路径并存入缓存
    print("Pre-computing all-pairs shortest paths for HINA Fat-Tree...")
    # Using the more efficient BFS-based approach instead of Floyd-Warshall (O(V^3))
    all_paths_cache = get_all_shortest_paths_floyd(network_matrix_for_pathfinding)
    print("Finished pre-computing shortest paths.")

    start_time = time.time()

    all_node_objects_map = {str(s.id): s for s in network_instance.servers}
    all_node_objects_map.update({str(sw.id): sw for sw in network_instance.get_all_switches()})

    for job_idx, job_data in enumerate(jobs_json_data):
        job_id_from_json = job_data.get('id', job_idx + 1) # Use 'id' field or fallback to index
        job_name_for_model = f"job{job_id_from_json}"
        
        worker_ids_for_hina_strs = [str(w_id) for w_id in job_data.get("workers", [])]
        if not worker_ids_for_hina_strs:
            all_jobs_results_hina_format[str(job_id_from_json)] = []
            continue

        # For Fat-Tree, the JSON uses "ps_edge" to define the switch connected to the PS.
        ps_switch_id = job_data.get("ps_edge")
        if not ps_switch_id or ps_switch_id not in all_node_objects_map or not isinstance(all_node_objects_map[ps_switch_id], Switch):
            print(f"Job {job_id_from_json}: Could not find a valid PS switch ('{ps_switch_id}'). Skipping.")
            all_jobs_results_hina_format[str(job_id_from_json)] = []
            continue
        
        ps_node_for_hina_obj = all_node_objects_map[ps_switch_id]
        ps = job_data.get("ps")
        
        # --- This function call is the core of the HINA algorithm ---
        status, solution = solve_hina_relaxation(
            network_instance, job_name_for_model, worker_ids_for_hina_strs,
            all_distances_for_hina, ps_node_for_hina_obj
        )
        
        hina_lambda = solution.get('lambda_gbps', 0) if solution else 0
        hina_route_links = []
        active_sw_ids_for_job = []

        if status in [GRB.OPTIMAL, GRB.SUBOPTIMAL] and hina_lambda > 1e-6:
            hina_route_links, active_sw_ids_for_job, hina_lambda = randomized_rounding_hina(
                solution=solution,
                all_paths=all_paths_cache,
                ps=ps,
                my_seed=my_seed
            )

        if hina_lambda is not None and hina_lambda > 1e-6 and hina_route_links:
            # Resource reduction logic based on HINA results
            for u_id_str_route, v_id_str_route in hina_route_links:
                for link_obj_net in network_instance.links:
                    l_dev1_id = str(link_obj_net.device1.id)
                    l_dev2_id = str(link_obj_net.device2.id)
                    if (l_dev1_id == u_id_str_route and l_dev2_id == v_id_str_route) or \
                        (l_dev1_id == v_id_str_route and l_dev2_id == u_id_str_route):
                        link_obj_net.bandwidth_gbps = max(0, link_obj_net.bandwidth_gbps - hina_lambda)
                        break
            
            for active_sw_id_str in active_sw_ids_for_job:
                if active_sw_id_str in all_node_objects_map and isinstance(all_node_objects_map[active_sw_id_str], Switch):
                    sw_obj_to_update = all_node_objects_map[active_sw_id_str]
                    sw_obj_to_update.processing_capacity_gbps = max(0, sw_obj_to_update.processing_capacity_gbps - hina_lambda)

            if hasattr(ps_node_for_hina_obj, 'processing_capacity_gbps'):
                total_traffic_to_ps_for_this_job = len(worker_ids_for_hina_strs) * hina_lambda
                ps_node_for_hina_obj.processing_capacity_gbps = max(0, ps_node_for_hina_obj.processing_capacity_gbps - total_traffic_to_ps_for_this_job)
            
            all_jobs_results_hina_format[str(job_id_from_json)] = hina_route_links
        else:
            # HINA算法失败或吞吐量为0，为该job的workers寻找直达PS的最短路径作为备用路由
            print(f"HINA failed for job {job_id_from_json} or throughput is zero. Finding shortest path to PS.")
            job_selected_links = workers_to_ps_shortest_path(
                worker_ids=worker_ids_for_hina_strs,
                ps_node_id=ps_switch_id,
                all_paths=all_paths_cache
            )
            all_jobs_results_hina_format[str(job_id_from_json)] = list(job_selected_links)
            
    generate_job_links_json(all_jobs_results_hina_format, output_filepath)
    end_time = time.time()
    print(f"Total execution time: {end_time - start_time:.2f} seconds")