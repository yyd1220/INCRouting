import gurobipy as gb
import re
import time
import json
import os

class AROFatTreeNetwork:
    def __init__(self, network_json, jobs_json, band_w, band_ps):
        # Fat-tree specific parsing
        self.k = network_json['metadata']['k']
        self.core_switches = network_json['nodes']['core_switches']
        self.agg_switches = network_json['nodes']['agg_switches']
        self.edge_switches = network_json['nodes']['edge_switches']
        self.switches = sorted(self.core_switches + self.agg_switches + self.edge_switches)
        self.switch_num = len(self.switches)

        self.servers = sorted(network_json['nodes']['all_servers'])
        self.nodes = self.servers + self.switches
        self.node_num = len(self.nodes)

        edge_to_server_map = network_json.get('edge_to_server_map', {})
        if not edge_to_server_map: # Backwards compatibility for server_to_edge_map
            self.server_to_edge_map = network_json['server_to_edge_map']
        else:
            self.server_to_edge_map = {}
            for edge, servers in edge_to_server_map.items():
                for server in servers:
                    self.server_to_edge_map[server] = edge

        self.band_w = band_w
        self.band_ps = band_ps

        self.link_bandwidth = {}
        # Note the change in path to links
        for link in network_json['links']['potential_links_with_bandwidth']:
            self.link_bandwidth[(link['source'], link['target'])] = link['bandwidth']
        self.link_num = len(self.link_bandwidth)

        # Job info parsing
        self.job_num = len(jobs_json)
        self.job_ids = []
        self.ps_list = []
        self.workers_per_job = {}
        self.ps_per_job = {}
        self.ps_edge_per_job = {} # Changed from ps_leaf_per_job
        for job_id in range(self.job_num):
            job_data = jobs_json[job_id]
            self.job_ids.append(job_id)
            self.workers_per_job[job_id] = job_data['workers']
            self.ps_per_job[job_id] = job_data['ps']
            self.ps_edge_per_job[job_id] = job_data['ps_edge'] # Changed from ps_leaf
            self.ps_list.append(self.ps_per_job[job_id])
        
        # 基于最短路径定义job_links
        self.define_job_links()

    def get_pod_from_node(self, node_name):
        target_node = node_name
        if node_name in self.servers:
            target_node = self.server_to_edge_map.get(node_name)
        
        if not target_node: return None

        match = re.match(r'pod(\d+)_', target_node)
        if match:
            return int(match.group(1))
        return None

    def get_agg_switches_for_pod(self, pod_num):
        if pod_num is None: return []
        return [sw for sw in self.agg_switches if self.get_pod_from_node(sw) == pod_num]

    def define_job_links(self):
        self.job_links = {job_id: {} for job_id in self.job_ids}
        for job_id in self.job_ids:
            for u in self.nodes:
                for v in self.nodes:
                    self.job_links[job_id][(u, v)] = 0

        for job_id in self.job_ids:
            ps = self.ps_per_job[job_id]
            ps_edge = self.ps_edge_per_job[job_id]
            ps_pod = self.get_pod_from_node(ps)

            # 1. PS_Edge -> PS Server link
            if (ps_edge, ps) in self.link_bandwidth:
                self.job_links[job_id][(ps_edge, ps)] = 1

            for worker in self.workers_per_job[job_id]:
                worker_edge = self.server_to_edge_map[worker]
                worker_pod = self.get_pod_from_node(worker)

                # 2. Worker -> Worker_Edge link
                if (worker, worker_edge) in self.link_bandwidth:
                    self.job_links[job_id][(worker, worker_edge)] = 1

                if worker_edge == ps_edge:
                    continue

                # Upstream from worker: worker_edge -> agg
                worker_pod_aggs = self.get_agg_switches_for_pod(worker_pod)
                for agg in worker_pod_aggs:
                    if (worker_edge, agg) in self.link_bandwidth:
                        self.job_links[job_id][(worker_edge, agg)] = 1
                
                if worker_pod == ps_pod:
                    # Intra-pod: agg -> ps_edge
                    for agg in worker_pod_aggs:
                        if (agg, ps_edge) in self.link_bandwidth:
                            self.job_links[job_id][(agg, ps_edge)] = 1
                else:
                    # Inter-pod: worker_agg -> core -> ps_agg -> ps_edge
                    # worker_agg -> core
                    for agg in worker_pod_aggs:
                        for core in self.core_switches:
                            if (agg, core) in self.link_bandwidth:
                                self.job_links[job_id][(agg, core)] = 1
                    
                    ps_pod_aggs = self.get_agg_switches_for_pod(ps_pod)
                    # core -> ps_agg
                    for core in self.core_switches:
                        for ps_agg in ps_pod_aggs:
                            if (core, ps_agg) in self.link_bandwidth:
                                self.job_links[job_id][(core, ps_agg)] = 1

                    # ps_agg -> ps_edge
                    for ps_agg in ps_pod_aggs:
                        if (ps_agg, ps_edge) in self.link_bandwidth:
                            self.job_links[job_id][(ps_agg, ps_edge)] = 1

class ARO:
    def __init__(self, network):
        self.network = network
        self.model = gb.Model()
        self.model.Params.outputFlag = 0
    
    def Variable(self):
        # job的速率 (rw[t] is total throughput for task t)
        self.rw = self.model.addVars(self.network.job_ids, lb=0, vtype=gb.GRB.CONTINUOUS, name = 'r_w')
        # 入口pipeline的发送速率
        self.xagg = self.model.addVars(self.network.job_ids, self.network.switches, vtype = gb.GRB.BINARY, name = 'agg_indicator') # RENAMED for clarity
        self.ywagg = self.model.addVars(self.network.job_ids, self.network.servers, self.network.switches, vtype = gb.GRB.BINARY, name = 'ywagg')
        self.yaggagg = self.model.addVars(self.network.job_ids, self.network.switches, self.network.switches, vtype = gb.GRB.INTEGER, name = 'yaggagg')
        self.yaggps = self.model.addVars(self.network.job_ids, self.network.switches, self.network.servers, vtype = gb.GRB.INTEGER, name = 'yaggps')
        
        # Variable for the minimum throughput among tasks
        self.min_total_throughput = self.model.addVar(lb=0, vtype=gb.GRB.CONTINUOUS, name='min_total_throughput')
        
        # Objective function to maximize the minimum total throughput
        self.model.setObjective(self.min_total_throughput, gb.GRB.MAXIMIZE)
    
    def Constrs(self):
        self.Constr1()
        self.Constr2()
        
    def Constr1(self):
        # 最短路径约束 and 流约束
        # 1. 约束每个job的worker都会流出一条流
        # 强制ywagg[job_id, worker, edge_switch] = 1，而其余ywagg[job_id, server, switch] = 0
        for job_id in self.network.job_ids:
            job_workers = self.network.workers_per_job[job_id]
            for worker in job_workers:
                edge_switch = self.network.server_to_edge_map[worker]
                self.model.addConstr(self.ywagg[job_id, worker, edge_switch] == 1)
                for switch in self.network.switches:
                    if switch != edge_switch:
                        self.model.addConstr(self.ywagg[job_id, worker, switch] == 0)
            for server in self.network.servers:
                if server not in job_workers:
                    for switch in self.network.switches:
                        self.model.addConstr(self.ywagg[job_id, server, switch] == 0)
        
        # 2. 约束switch之间的流
        # 如果switch u和switch v之间没有路径，那么yaggagg[job_id, u, v] = 0
        for job_id in self.network.job_ids:
            for u in self.network.switches:
                for v in self.network.switches:
                    if self.network.job_links[job_id][(u, v)] == 0:
                        self.model.addConstr(self.yaggagg[job_id, u, v] == 0)

        # 3 约束 switch 与 作为ps server的流
        # 只允许 yaggps[job_id, ps_edge, ps] = 1，强制其余的yaggps[job_id, switch, server] = 0
        for job_id in self.network.job_ids:
            ps_edge_switch = self.network.ps_edge_per_job[job_id]
            ps_server = self.network.ps_per_job[job_id]
            self.model.addConstr(self.yaggps[job_id, ps_edge_switch, ps_server] == 1)
            for switch in self.network.switches:
                for server in self.network.servers:
                    if switch != ps_edge_switch or server != ps_server:
                        self.model.addConstr(self.yaggps[job_id, switch, server] == 0)
    
        # 4. 交换机与交换机链路上的聚合约束
        M = self.network.node_num
        for job_id in self.network.job_ids:
            for cur_switch in self.network.switches:
                # 输入流包括：1. worker到v的流 2. 其他switch到当前switch的流
                total_input_flow = gb.quicksum([self.ywagg[job_id, worker, cur_switch] for worker in self.network.workers_per_job[job_id]] +
                                                [self.yaggagg[job_id, other_switch, cur_switch] for other_switch in self.network.switches])
                self.model.addConstr(M * self.xagg[job_id, cur_switch] >= total_input_flow)
                self.model.addConstr(self.xagg[job_id, cur_switch] <= total_input_flow)
                
                # 输出流包括：1. 当前switch到其他switch的流 2. 当前switch到ps server的流
                total_output_flow = gb.quicksum([self.yaggagg[job_id, cur_switch, other_switch] for other_switch in self.network.switches]+
                                                [self.yaggps[job_id, cur_switch, server] for server in self.network.servers])
                self.model.addConstr(self.xagg[job_id, cur_switch] == total_output_flow)

    def Constr2(self):
        # 这里是多个job，每个worker只能用于1个job
        # 每个job的rw[job_id] <= band_w, band_ps
        # 我们做实验时认为，band_w = band_ps
        
        # 对于rw的约束，每个job的rw[job_id] <= band_w, band_ps
        # job所用的worker互不重叠
        for job_id in self.network.job_ids:
            self.model.addConstr(self.rw[job_id] <= self.network.band_w)
            self.model.addConstr(self.rw[job_id] <= self.network.band_ps)
        
        # 交换机之间的带宽
        for u in self.network.switches:
            for v in self.network.switches:
                if (u, v) in self.network.link_bandwidth:
                    self.model.addConstr(gb.quicksum(self.yaggagg[job_id,u,v]*self.rw[job_id]for job_id in self.network.job_ids) <= self.network.link_bandwidth[(u, v)])

        # min_total_throughput <= rw[job_id]
        for job_id in self.network.job_ids:
            self.model.addConstr(self.min_total_throughput <= self.rw[job_id])

    def get_result(self):
        results = [0]*self.network.job_num
        for v in self.model.getVars():
            if v.x > 0 and v.varName.startswith('r_w'):
                digit = re.findall('\d+', v.varName)
                job = int(digit[0])
                results[job] = v.x
        return results

    def get_solved_y_values(self):
        self.solved_ywagg = {}
        self.solved_yaggagg = {}
        self.solved_yaggps = {}
        self.solved_xagg = {}

        for job_id in self.network.job_ids:
            for u_node in self.network.servers: # For ywagg sources (workers)
                for v_node in self.network.switches: # For ywagg targets (switches)
                    if (job_id, u_node, v_node) in self.ywagg:
                        val = self.ywagg[job_id, u_node, v_node].X
                        if val > 0.5: # For binary variables
                           self.solved_ywagg[(job_id, u_node, v_node)] = 1 # Store as 1 if used

            for u_node in self.network.switches: # For yaggagg sources
                for v_node in self.network.switches: # For yaggagg targets
                     if (job_id, u_node, v_node) in self.yaggagg:
                        val = self.yaggagg[job_id, u_node, v_node].X
                        if val > 0.5: # For integer variables, store the count
                            self.solved_yaggagg[(job_id, u_node, v_node)] = int(round(val))
                # For xagg
                if (job_id, u_node) in self.xagg:
                    val = self.xagg[job_id, u_node].X
                    if val > 0.5:
                        self.solved_xagg[(job_id, u_node)] = 1

            for u_node in self.network.switches: # For yaggps sources
                for v_node in self.network.servers: # For yaggps targets (PS servers)
                    if (job_id, u_node, v_node) in self.yaggps:
                        val = self.yaggps[job_id, u_node, v_node].X
                        if val > 0.5: # For integer variables
                            self.solved_yaggps[(job_id, u_node, v_node)] = int(round(val))
    
    def generate_routes_for_job(self, job_id):
        # 从 self.solved_y... 获取当前job_id的流分配信息
        # 注意：需要对 solved_y... 进行拷贝，因为算法会修改它们的值
        current_ywagg = {k:v for k,v in self.solved_ywagg.items() if k[0] == job_id}
        current_yaggagg = {k:v for k,v in self.solved_yaggagg.items() if k[0] == job_id}
        current_yaggps = {k:v for k,v in self.solved_yaggps.items() if k[0] == job_id}
        
        # 论文中的 N[i]_inp，在您的代码中，可以认为是 xagg[job_id, switch] == 1 的交换机
        # aggregation_switches = {sw for (j_id, sw), val in self.solved_xagg.items() if j_id == job_id and val > 0.5}
        # 或者，更简单地，任何交换机都可以是聚合点，路径复用可以基于任何中间交换机
        
        ps_server = self.network.ps_per_job[job_id]
        workers = self.network.workers_per_job[job_id]
        
        # R[u] 存储从节点 u 到 PS 的路径
        R = {} 
        R[ps_server] = [ps_server] # Line 1 of Algorithm 1

        # 初始化 R[u] 为 None (或空列表，根据您的偏好) for all relevant nodes
        # (Algorithm 1 uses nil)
        all_involved_nodes = set(workers) | set(self.network.switches) | {ps_server}
        for node in all_involved_nodes:
            if node not in R:
                R[node] = None 
                
        job_routes = {} # 存储这个job_id下每个worker的路径

        for worker_s in workers: # Line 5
            current_path_nodes = [] # Line 6: l <- []
            current_node_u = worker_s # Line 7: u <- s
            
            # 暂存需要被消耗的流，以避免在一次DFS中过早消耗导致其他worker找不到路
            # 真正的消耗应该在路径确定后。或者，如果 y 值代表容量/计数，则可以递减。
            # 为了简化，我们这里只检查是否存在路径 (y > 0)，并且不立即修改全局的 solved_y

            temp_yaggagg = current_yaggagg.copy() # Create a mutable copy for this worker's path finding
            temp_yaggps = current_yaggps.copy()
            temp_ywagg = current_ywagg.copy()


            while R.get(current_node_u) is None: # Line 8: while R[u] = nil
                current_path_nodes.append(current_node_u) # Line 9
                
                found_next_hop = False
                next_node_v = None

                # 1. 从 Worker (current_node_u) 到 Edge Switch
                if current_node_u in self.network.servers and current_node_u not in self.network.switches and current_node_u != ps_server:
                    # current_node_u is a worker
                    edge_switch_for_worker = self.network.server_to_edge_map[current_node_u]
                    if temp_ywagg.get((job_id, current_node_u, edge_switch_for_worker), 0) > 0:
                        next_node_v = edge_switch_for_worker
                        # temp_ywagg[(job_id, current_node_u, edge_switch_for_worker)] -= 1 # Line 11 (conceptual)
                        found_next_hop = True
                
                # 2. 从 Switch (current_node_u) 到其他 Switch
                if not found_next_hop and current_node_u in self.network.switches:
                    # Simplified approach: Iterate over all switches and let the constraints filter.
                    # This is less efficient but more robust to topology changes.
                    for potential_next_switch in self.network.switches:
                        if self.network.job_links[job_id].get((current_node_u, potential_next_switch), 0) == 1 and \
                           temp_yaggagg.get((job_id, current_node_u, potential_next_switch), 0) > 0:
                            next_node_v = potential_next_switch
                            temp_yaggagg[(job_id, current_node_u, potential_next_switch)] -=1 # Line 11
                            found_next_hop = True
                            break
                
                # 3. 从 Switch (current_node_u) 到 PS Server (通常是 PS_Edge -> PS)
                if not found_next_hop and current_node_u in self.network.switches:
                    ps_edge = self.network.ps_edge_per_job[job_id]
                    target_ps = self.network.ps_per_job[job_id]
                    if current_node_u == ps_edge: # Only ps_edge connects to PS
                         if self.network.job_links[job_id].get((current_node_u, target_ps), 0) == 1 and \
                            temp_yaggps.get((job_id, current_node_u, target_ps), 0) > 0:
                            next_node_v = target_ps
                            temp_yaggps[(job_id, current_node_u, target_ps)] -= 1 # Line 11
                            found_next_hop = True

                if not found_next_hop or next_node_v is None:
                    # print(f"Warning: Path broken for job {job_id}, worker {worker_s} at node {current_node_u}")
                    # This might happen if y values are exhausted or model is infeasible/misconfigured for path finding
                    break # Exit while loop for this worker

                current_node_u = next_node_v # Line 12

            # End of while R.get(current_node_u) is None:
            if R.get(current_node_u): # Path to PS from current_node_u is known
                current_path_nodes.extend(R[current_node_u]) # Line 14
                job_routes[worker_s] = current_path_nodes # Line 15
                
                # Cache paths from intermediate switches (acting like INPs)
                # Line 17-21: Caching for INPs. Here, any switch can be an "INP" if xagg is 1.
                # For simplicity, we can cache from any switch encountered.
                path_len_n = len(current_path_nodes)
                for j_idx in range(path_len_n - 1): # Iterate up to the node before PS
                    node_in_path = current_path_nodes[j_idx]
                    # if node_in_path in self.network.switches and R.get(node_in_path) is None: # If it's a switch and path not cached
                    # Simplified: always try to cache if it's a switch.
                    # More aligned with paper: check if self.solved_xagg.get((job_id, node_in_path), 0) == 1
                    # if node_in_path in self.network.switches and R.get(node_in_path) is None and self.solved_xagg.get((job_id, node_in_path),0) > 0.5 :

                    if node_in_path in self.network.switches and R.get(node_in_path) is None:
                        if self.solved_xagg.get((job_id, node_in_path),0) > 0.5 : # Check if this switch is an active aggregator for this job
                             R[node_in_path] = current_path_nodes[j_idx:] # Cache sub-path
            else:
                print(f"Error: Could not complete path for job {job_id}, worker {worker_s}. Stopped at {current_node_u}")
                job_routes[worker_s] = current_path_nodes # Store partial path if any

        return job_routes

    def solve(self):
        self.Variable()
        self.Constrs()
        self.model.Params.NonConvex = 2
        # self.model.Params.TimeLimit = 600 # Moved time limit after optimize for it to be effective if optimize() takes long
        self.model.optimize()
        self.model.Params.TimeLimit = 600 # Setting TimeLimit *after* optimize() is usually for subsequent solves, not the first one.

        if self.model.status == gb.GRB.Status.OPTIMAL or self.model.status == gb.GRB.Status.SUBOPTIMAL:
            # Extract y values only if a solution is found
            self.get_solved_y_values() # Call this to populate solved_y... dictionaries
            
            throughput_results = [0]*self.network.job_num
            for v_var in self.model.getVars():
                if v_var.x > 1e-6 and v_var.varName.startswith('r_w'): # Use a small tolerance for float comparison
                    digit = re.findall('\d+', v_var.varName)
                    if digit:
                        job = int(digit[0])
                        throughput_results[job] = v_var.X
            
            all_job_routes = {}
            for job_id in self.network.job_ids:
                # print(f"Generating routes for job {job_id}...")
                all_job_routes[job_id] = self.generate_routes_for_job(job_id)
            
            return throughput_results, all_job_routes
        else:
            print(f"Optimization was stopped with status {self.model.status}")
            return [0]*self.network.job_num, {}


    def solve_for_job_throughput(self):
        self.Variable()
        self.Constrs()
        self.model.Params.NonConvex = 2
        self.model.optimize()
        self.model.Params.TimeLimit = 1800 
        return self.get_result()

def read_json_file(file_path):
    """
    读取并解析JSON文件。

    Args:
        file_path (str): JSON文件的路径。

    Returns:
        dict or list: 解析后的JSON数据。
        None: 如果文件未找到或JSON解析失败。
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        network_json = data.get('network_json', {})
        jobs_json = data.get('jobs_json', [])

        return network_json, jobs_json
    except FileNotFoundError:
        print(f"错误：文件 '{file_path}' 未找到。")
        return None
    except json.JSONDecodeError:
        print(f"错误：文件 '{file_path}' 不是有效的JSON格式。")
        return None

def convert_all_job_routes_to_job_links(all_job_routes):
    job_links = {}
    for job_id, worker_routes in all_job_routes.items():
        job_links[job_id] = set()
        for worker, route in worker_routes.items():
            for i in range(len(route)-1):
                job_links[job_id].add((route[i], route[i+1]))
    return job_links

def generate_job_links_json(job_links, network_file_name):
    output_dir = '/home/njl/2025_TON_HARouting/routing_results/'
    output_filename = f"{network_file_name.split('.')[0]}_aro.json"
    output_filepath = os.path.join(output_dir, output_filename)

    # Convert sets to sorted lists for consistent JSON serialization
    serializable_job_links = {}
    for job_id, links in job_links.items():
        # Convert each set of links to a sorted list of tuples
        serializable_job_links[str(job_id+1)] = sorted(list(links))

    try:
        with open(output_filepath, 'w') as f:
            json.dump(serializable_job_links, f, indent=4, sort_keys=True)
        print(f"\nSuccessfully wrote job links to: {output_filepath}")
    except IOError as e:
        print(f"\nError writing to file {output_filepath}: {e}")
    except TypeError as e:
        print(f"\nError serializing data to JSON: {e}. Check data structures in job_links.")

if __name__ == "__main__":
    data_file_path = '/home/njl/2025_TON_HARouting/generated_data/'
    #network_file_name = 'fat_tree_pod4_servers64_jobs8_seed42.json'
    #network_file_name = 'fat_tree_pod8_servers128_jobs16_seed42.json'
    network_file_name = 'fat_tree_pod16_servers512_jobs56_seed42.json'
    file_path = os.path.join(data_file_path, network_file_name)

    network_json, jobs_json = read_json_file(file_path)

    if network_json and jobs_json:
        band_w = 600
        band_ps = 600
        fat_tree_network = AROFatTreeNetwork(network_json, jobs_json, band_w, band_ps)
        
        start = time.time()                    
        m1 = ARO(network = fat_tree_network)
        job_throughput_result, all_job_routes = m1.solve()
        end = time.time()
        
        # Convert all_job_routes to job_id: set of links format
        job_links = convert_all_job_routes_to_job_links(all_job_routes)
        generate_job_links_json(job_links, network_file_name)

        print('time:', end - start)
        print('job_throughput_result: ', job_throughput_result)
        # print('all_job_routes: ', all_job_routes)
    else:
        print("Failed to read network or jobs data.")
    
    