import gurobipy as gp
from gurobipy import GRB
import random
import math
import re
import numpy as np # 用于随机选择
import json
import os
import networkx as nx
import sys
from collections import deque
import time

# --- Path Setup ---
current_script_path = os.path.abspath(__file__)
current_script_dir = os.path.dirname(current_script_path)
project_root = os.path.dirname(os.path.dirname(current_script_dir)) # Go up two levels to get to 2025_TON_HARouting

if project_root not in sys.path:
    sys.path.insert(0, project_root)

def read_spine_leaf_json_file(file_path):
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

class GRIDSpineLeafNetwork:
    def __init__(self, network_json):
        self.workers = set()
        self.ps = ""
        self.ps_leaf = ""
        self.switches = set()
        self.agg_nodes = set()
        self.T = 0
        self.initial_switch_capacity = {}
        self.switch_capacity = {}

        self.switches = set(network_json['nodes']['leaf_switches'] + network_json['nodes']['spine_switches'])
        for switch in self.switches:
            self.initial_switch_capacity[switch] = network_json['switch_processing_capacities'][switch]
            self.switch_capacity[switch] = self.initial_switch_capacity[switch]
    
    def get_job_data(self, network_json, jobs, job_id):
        self.workers = set(jobs[job_id]['workers'])
        self.ps = jobs[job_id]['ps']
        self.ps_leaf = jobs[job_id]['ps_leaf']

        # switches = leaf_switches + spine_switches, agg_nodes = switches + ps
        self.agg_nodes = self.switches.union(set([self.ps]))

        # T为ps_leaf和ps的链路带宽
        for link in network_json['links']:
            if link['source'] == self.ps_leaf and link['target'] == self.ps:
                self.T = link['bandwidth']
                break

    def update_switch_capacity(self, switches, used_capacity):
        for switch in switches:
            self.switch_capacity[switch] -= used_capacity
            if self.switch_capacity[switch] < 0:
                self.switch_capacity[switch] = 0

def GRIA(model, network):
    # 添加决策变量
    # x[n,s] = 1 如果工人 n 的梯度由节点 s 聚合, 0 否则 (在松弛问题中为 0 到 1)
    # r[n,s] = 工人 n 发送到聚合节点 s 的速率
    # y[s] = 可编程交换机 s 发送到 PS 的速率
    # lambda_val = 所有工人中的最小发送速率
    x = model.addVars(network.workers, network.agg_nodes, vtype = GRB.CONTINUOUS, lb = 0, ub = 1, name="x")
    r = model.addVars(network.workers, network.agg_nodes, vtype = GRB.CONTINUOUS, lb=0, name="r") # 速率非负
    y = model.addVars(network.switches, vtype = GRB.CONTINUOUS, lb=0, name="y") # 速率非负
    lambda_val = model.addVar(name="lambda", vtype = GRB.CONTINUOUS, lb=0)

    # 对于松弛问题 (R-GRIA 步骤 1)，设置 x 的界限为 [0,1]
    for worker_node in network.workers:
        for agg_node in network.agg_nodes:
            x[worker_node, agg_node].lb = 0
            x[worker_node, agg_node].ub = 1

    # 约束条件
    # 1. 聚合约束: 每个工人的梯度在一个节点聚合
    for worker_node in network.workers:
        model.addConstr(gp.quicksum(x[worker_node, agg_node] for agg_node in network.agg_nodes) == 1, name=f"agg_constr_{worker_node}")

    # 2. 发送速率约束: 工人 n 到节点 s 的速率 r_n^s <= x_n^s * T
    for worker_node in network.workers:
        for agg_node in network.agg_nodes:
            model.addConstr(r[worker_node, agg_node] <= x[worker_node, agg_node] * network.T, name=f"send_rate_constr_{worker_node}_{agg_node}")

    # 3. 聚合节点约束: 工人 n 到交换机 sw 的速率 r_n^sw <= y_sw (交换机 sw 的出速率)
    for worker_node in network.workers:
        for sw_node in network.switches:
            model.addConstr(r[worker_node, sw_node] <= y[sw_node], name=f"agg_node_constr_{worker_node}_{sw_node}")

    # 4. 最小发送速率定义: lambda <= sum(r_n^s for s in S) for each worker n
    for worker_node in network.workers:
        model.addConstr(lambda_val <= gp.quicksum(r[worker_node, agg_node] for agg_node in network.agg_nodes), name=f"min_send_rate_constr_{worker_node}")

    # 5. 处理能力约束: sum(r_n^sw for n in N) <= C_sw for each switch sw
    for sw_node in network.switches:
        model.addConstr(gp.quicksum(r[worker_node, sw_node] for worker_node in network.workers) <= network.switch_capacity[sw_node], name=f"proc_cap_constr_{sw_node}")

    # 6. 带宽约束 (PS 入口): sum(r_n^alpha for n in N) + sum(y_sw for sw in S_switches) <= B_alpha
    model.addConstr(gp.quicksum(r[worker_node, network.ps] for worker_node in network.workers) +
                gp.quicksum(y[sw_node] for sw_node in network.switches) <= network.T, name="ps_bw_constr")

    model.setObjective(lambda_val, gp.GRB.MAXIMIZE)
    model.optimize()

    if model.status != GRB.OPTIMAL:
        raise Exception(f"Model is not optimal. Status: {model.status}")
    
    # 返回relaxed_x_sol, relaxed_r_sol, relaxed_y_sol
    lp_x = {}
    lp_r = {}
    lp_y = {}
    for v in model.getVars():
        var_name = v.VarName
        if var_name.startswith("x["):
            parts = var_name[2:-1].split(',')
            worker, agg_node = parts[0].strip(), parts[1].strip()
            lp_x[(worker, agg_node)] = v.X
        elif var_name.startswith("r["):
            parts = var_name[2:-1].split(',')
            worker, agg_node = parts[0].strip(), parts[1].strip()
            lp_r[(worker, agg_node)] = v.X
        elif var_name.startswith("y["):
            switch_node = var_name[2:-1].strip()
            lp_y[switch_node] = v.X

    return lp_x, lp_r, lp_y, lambda_val


def R_GRIA(lp_x, lp_r, lp_y, network, random_seed):
    """
    实现 R-GRIA 算法的第二步：确定网络内聚合方案。
    Args:
        relaxed_x_sol (dict): 松弛问题中 x 变量的解。键是 (worker, agg_node)，值是 x 的值。
        relaxed_r_sol (dict): 松弛问题中 r 变量的解。键是 (worker, agg_node)，值是 r 的值。
        relaxed_y_sol (dict): 松弛问题中 y 变量的解。键是 switch_node，值是 y 的值。
        network_obj (Network): 网络对象，包含 workers, switches, ps, S。
    Returns:
        tuple: (final_x_hat, final_r_hat, final_y_hat, final_lambda)
            final_x_hat: 字典，键 (worker, agg_node)，值为1或0。
            final_r_hat: 字典，键 (worker, chosen_agg_node)，值为该工人的总发送速率。
            final_y_hat: 字典，键 switch_node，值为该交换机的发送速率。
            final_lambda: 计算得到的最小发送速率。
    """
    rng = random.Random(random_seed)
    final_x = {} # 存储最终的 x_n^s (0 或 1)
    final_r = {} # 存储最终的 r_n^{s_n} (工人n到其选定节点s_n的速率)
    final_lambda = 0 # 存储最终的最小发送速率
    worker_to_chosen_node = {} # 记录每个工人选择的聚合节点

    # 步骤 2, 行 5-9: 为每个工人选择聚合节点并设置其发送速率
    for worker_node in network.workers:
        # 计算 sum(r_n^s for s in S union {alpha}) for current worker n (PDF Alg1 Line 7)
        # relaxed_r_sol 的键是 (worker, agg_node)
        sum_r_for_worker = 0
        for agg_node in network.agg_nodes:
            sum_r_for_worker += lp_r.get((worker_node, agg_node), 0)

        # 计算选择每个聚合节点的概率 (PDF Alg1 Line 6)
        # probabilities_map: {agg_node: probability}
        probabilities_map = {}
        for agg_node in network.agg_nodes:
            rate = lp_r.get((worker_node, agg_node), 0)
            probabilities_map[agg_node] = rate / sum_r_for_worker
        
        nodes = list(probabilities_map.keys())
        probs = list(probabilities_map.values())
        # 确保概率总和为1 (处理浮点数精度问题)
        if not math.isclose(sum(probs), 1.0):
            probs = [p / sum(probs) for p in probs] # 重新归一化
            
        # 随机选择一个聚合节点 (PDF Alg1 Line 6)
        chosen_node = rng.choices(nodes, weights=probs, k=1)[0]

        worker_to_chosen_node[worker_node] = chosen_node

        # 设置 x_n^{s_n} = 1 (PDF Alg1 Line 6, implied)
        for agg_node_iter in network.agg_nodes:
            if agg_node_iter == chosen_node:
                final_x[(worker_node, agg_node_iter)] = 1
            else:
                final_x[(worker_node, agg_node_iter)] = 0

        # 设置 r_n^{s_n} (PDF Alg1 Line 7)
        final_r[(worker_node, chosen_node)] = sum_r_for_worker

    # S_prime 是实际执行聚合的可编程交换机集合 (PDF Alg1 Line 10)
    active_switches = set()
    for worker_node in network.workers:
        if worker_to_chosen_node[worker_node] in network.switches:
            active_switches.add(worker_to_chosen_node[worker_node])

    # 步骤 2, 行 10-13: 为可编程交换机设置发送速率 y_s
    final_y = {} # 存储最终的 y_s

    for switch_node in active_switches:
        # 找到所有路由到此交换机的工人的速率 (PDF Alg1 Line 12)
        rates_to_this_switch = 0
        for (worker, agg_node), rate in final_r.items():
            if agg_node == switch_node:
                rates_to_this_switch = max(rates_to_this_switch, rate)
        final_y[switch_node] = rates_to_this_switch

    # 步骤 2, 行 14: 设置 lambda
    if not final_r: # 如果没有工人发送数据
        final_lambda = 0
    else:
        worker_final_rates = []
        # Ensure we only consider rates for workers defined in the current network_obj
        for worker_node in network.workers:
            # final_r_hat keys are (worker, chosen_node)
            # We need to find the rate for this worker, regardless of their chosen_node
            rate_found_for_worker = False
            for (r_worker, r_agg_node), r_rate_val in final_r.items():
                if r_worker == worker_node:
                    worker_final_rates.append(r_rate_val)
                    rate_found_for_worker = True
                    break # Found the rate for this worker
            if not rate_found_for_worker:
                # This worker might not have been assigned a rate (e.g. if sum_r_for_worker was 0)
                # Or they might not be in final_r_hat if no nodes were chosen for them
                # For lambda calculation, a worker not participating means its effective rate is 0
                # or if RGRIA guarantees all workers in final_r_hat, this check is just for safety
                # Based on PDF Alg1 Line 7 (r_n^{s_n} = sum_s r_n^s), it seems all workers should have an entry.
                 pass # Assuming final_r_hat will contain entries for all workers from network_obj.workers

        if not worker_final_rates: # if all workers had 0 rate or no assignments
             final_lambda = 0
        else:
             final_lambda = min(worker_final_rates) if worker_final_rates else 0

    '''
    print('------------------- R-GRIA Results -------------------')
    print("Final x_hat (chosen aggregation nodes for workers):")
    for worker_node in network.
        print(f"  Worker {worker_node}: Aggregation Node = {worker_to_chosen_node.get(worker_node, 'N/A')}, Rate = {final_r_hat.get((worker_node, worker_to_chosen_node.get(worker_node)), 0):.2f}")

    print("\nFinal y_hat (sending rates for active switches to PS):")
    for switch_node, rate in final_y_hat.items():
        print(f"  Switch {switch_node}: Sending Rate to PS = {rate:.2f}")
    
    # 打印所有交换机，包括没有被激活的
    for sw_node in network_obj.switches:
        if sw_node not in final_y_hat:
            print(f"  Switch {sw_node}: Sending Rate to PS = 0.00 (inactive)")


    print(f"\nFinal Lambda (min worker sending rate): {final_lambda:.2f}")
    print('------------------------------------------------------')
    '''

    return final_x, final_r, final_y, final_lambda, worker_to_chosen_node

def build_network_matrix(network_json, jobs_json):
    """
    Builds a complete adjacency matrix for pathfinding, including all servers and switches from all jobs.
    """
    all_node_ids = set(network_json['nodes']['leaf_switches'] + network_json['nodes']['spine_switches'])
    all_node_ids.update(network_json['server_to_leaf_map'].keys())
    for job in jobs_json:
        all_node_ids.add(job['ps'])

    all_node_ids = list(all_node_ids)
    network_matrix = {node: {other_node: 0 for other_node in all_node_ids} for node in all_node_ids}

    # Add server-to-leaf links
    for server, leaf in network_json['server_to_leaf_map'].items():
        if server in network_matrix and leaf in network_matrix:
            network_matrix[server][leaf] = 1
            network_matrix[leaf][server] = 1
            
    # Add leaf-to-spine links
    for link in network_json.get('links', []):
        u, v = link['source'], link['target']
        if u in network_matrix and v in network_matrix:
            network_matrix[u][v] = 1
            network_matrix[v][u] = 1

    # Add ps-to-ps_leaf links for all jobs
    for job in jobs_json:
        ps, ps_leaf = job['ps'], job['ps_leaf']
        if ps in network_matrix and ps_leaf in network_matrix:
            network_matrix[ps][ps_leaf] = 1
            network_matrix[ps_leaf][ps] = 1

    return network_matrix

def workers_to_ps_shortest_path(worker_ids, ps_node_id, all_paths):
    """
    For each worker, find the shortest path to the PS node and return all links on these paths.
    """
    job_selected_links = set()
    for worker_id in worker_ids:
        path = all_paths.get((worker_id, ps_node_id), [])
        for i in range(len(path) - 1):
            job_selected_links.add((path[i], path[i+1]))
    return job_selected_links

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

def sort_key_alpha_numeric(item_id_str):
    match = re.fullmatch(r'([a-zA-Z_]+)(\d+)', item_id_str)
    if match:
        text_part, num_part = match.groups()
        type_order = {"server": 0, "edge": 1, "leaf": 1, "agg": 2, "aggregation": 2, "spine": 3, "core": 4, "job": 5, "ps": -1}
        return (type_order.get(text_part.lower(), 99), int(num_part))
    return (str(item_id_str).lower(), 0)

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

# 基于worker_to_chosen_node构建一个每个job的routing path,确定每个job选中的links
def construct_routing_path(worker_to_chosen_node, jobs, job_id, all_paths):
    # 用邻接矩阵表示network的连接关系，矩阵元素为节点名，server1等，行列对应元素为0或者1
    workers = worker_to_chosen_node.keys()
    ps = jobs[job_id]['ps']

    job_selected_links = set()
    for worker in workers:
        chosen_node = worker_to_chosen_node[worker]
        # 找到worker到chosen_node的最短路径
        worker_to_chosen_path = all_paths.get((worker, chosen_node), [])

        # 找到chosen_node到ps的最短路径
        chosen_to_ps_path = all_paths.get((chosen_node, ps), [])
        
        # 将路径上的所有链路添加到job_selected_links
        for i in range(len(worker_to_chosen_path)-1):
            job_selected_links.add((worker_to_chosen_path[i], worker_to_chosen_path[i+1]))
        for i in range(len(chosen_to_ps_path)-1):
            job_selected_links.add((chosen_to_ps_path[i], chosen_to_ps_path[i+1]))

    return job_selected_links

def generate_job_links_json(job_links, output_filepath):
    serializable_job_links = {}
    for job_id, links in job_links.items():
        # Convert each set of links to a sorted list of tuples
        serializable_job_links[str(int(job_id))] = sorted(list(links))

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

if __name__ == "__main__":
    data_file_path = '/home/njl/2025_TON_HARouting/generated_data/'
    #network_file_name = 'spine8_leaf8_servers64_jobs8_seed42.json'
    #network_file_name = 'spine8_leaf8_servers128_jobs16_seed42.json'
    network_file_name = 'spine32_leaf32_servers512_jobs56_seed42.json'
    file_path = data_file_path + network_file_name

    network_json, jobs_json = read_spine_leaf_json_file(file_path)
    job_ids = [job['id'] for job in jobs_json]
    jobs = {job['id'] : job for job in jobs_json}
    gurobi_params = {
        'OutputFlag': 0,
        'NonConvex': 2,
        'TimeLimit': 1200,
        'MIPFocus': 1,  # Focus on finding feasible solutions quickly
        'Heuristics': 0.1 # Spend 10% of time on heuristics
    }
    my_seed = 42
    spine_leaf_network = GRIDSpineLeafNetwork(network_json)
    job_links = {}

    # Build the network matrix once for shortest path fallback
    network_matrix_for_pathfinding = build_network_matrix(network_json, jobs_json)

    # Pre-calculate all shortest paths
    print("Pre-computing all-pairs shortest paths for GRID Spine-Leaf...")
    all_paths_cache = get_all_shortest_paths_floyd(network_matrix_for_pathfinding)
    print("Finished pre-computing shortest paths.")

    start_time = time.time()

    for job_id in job_ids:
        #确定当前job对应的network
        spine_leaf_network.get_job_data(network_json, jobs, job_id)
        try:
            with gp.Env(params=gurobi_params) as env:
                with gp.Model(env=env, name="SpineLeafMaxSumThroughput") as model:
                    lp_x, lp_r, lp_y, solved_lambda_var = GRIA(model, spine_leaf_network)
                    
                    # Check if the relaxed solution is feasible
                    if solved_lambda_var.X > 10:
                        final_x, final_r, final_y, final_lambda, worker_to_chosen_node = (
                            R_GRIA(lp_x, lp_r, lp_y, spine_leaf_network, my_seed)
                        )
                        spine_leaf_network.update_switch_capacity(worker_to_chosen_node.values(), final_lambda)
                        job_selected_links = construct_routing_path(worker_to_chosen_node, jobs, job_id, all_paths_cache)
                        job_links[job_id] = job_selected_links
                    else:
                        # Fallback to shortest path routing if GRIA finds no solution
                        print(f"GRIA found no solution for job {job_id}. Using shortest path fallback.")
                        current_job_workers = jobs[job_id]['workers']
                        current_job_ps = jobs[job_id]['ps']
                        job_selected_links = workers_to_ps_shortest_path(
                            worker_ids=current_job_workers,
                            ps_node_id=current_job_ps,
                            all_paths=all_paths_cache
                        )
                        job_links[job_id] = job_selected_links
        except gp.GurobiError as e:
            # Gurobi specific errors, often indicates an infeasible model from the start
            print(f"Gurobi error processing job {job_id}: {e}. Using shortest path fallback.")
            current_job_workers = jobs[job_id]['workers']
            current_job_ps = jobs[job_id]['ps']
            job_selected_links = workers_to_ps_shortest_path(
                worker_ids=current_job_workers,
                ps_node_id=current_job_ps,
                all_paths=all_paths_cache
            )
            job_links[job_id] = job_selected_links
            continue
        except Exception as e:
            print(f"No enough network resource, error processing job {job_id}: {e}. Using shortest path fallback.")
            current_job_workers = jobs[job_id]['workers']
            current_job_ps = jobs[job_id]['ps']
            job_selected_links = workers_to_ps_shortest_path(
                worker_ids=current_job_workers,
                ps_node_id=current_job_ps,
                all_paths=all_paths_cache
            )
            job_links[job_id] = job_selected_links
            continue
    output_dir = os.path.join(project_root, "routing_results")
    output_filename = f"{network_file_name.split('.')[0]}_grid.json"
    output_filepath = os.path.join(output_dir, output_filename)

    generate_job_links_json(job_links, output_filepath)

    end_time = time.time()
    print(f"Total execution time: {end_time - start_time:.2f} seconds")