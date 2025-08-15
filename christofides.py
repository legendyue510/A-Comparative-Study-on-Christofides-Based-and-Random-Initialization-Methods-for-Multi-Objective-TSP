import random
import heapq
import numpy as np

def generate_initial_population(pop_size, city_num):
    population = []
    base_route = list(range(1, city_num+1))
    for _ in range(pop_size):
        route = base_route[:]
        random.shuffle(route)  # Shuffle the order to represent a random travel path
        route = route + [route[0]]
        population.append(route)
    return population

def generate_mst(CITY_NUM, distance_matrix=None):
    """
    Use the PRIM algorithm to solve the minimum spanning tree MST of a complete graph
    
    Input:
        CITY_NUM: Number of cities
        Distance_matrix: Distance matrix
    
    Output:
        tree: Minimum spanning tree, format is [(1, 2),(2,4),(3,1)]
    """
    # Create a minimum spanning tree set to store the edges in mst
    MST_Edge = []

    # Create a small top priority queue to store the edges connected to the nodes in the current path, with the smallest weight at the top of the queue
    prior_edge = []

    # Create a list to record whether a city is already in the path
    city_in_tree = [False for _ in range(CITY_NUM)]

    # Create a list to record the degree of the nodes
    node_degree = [0 for _ in range(CITY_NUM)]

    # Choose any starting vertex s
    s = random.randint(0, CITY_NUM-1)
    # print(s)
    city_in_tree[s] = True

    # First, store all edges connected to s in the queue
    for idx in range(CITY_NUM):
        if idx == s:
            continue
        weight = distance_matrix[s][idx]
        # Small top library
        heapq.heappush(prior_edge, (weight, s, idx))

    # Iterate to build the minimum spanning tree until all vertices are included or the number of edges reaches CITY_NUM-1
    while prior_edge and len(MST_Edge) < CITY_NUM - 1:
        weight, u, v = heapq.heappop(prior_edge)

        # Check whether the two endpoints of the extracted edge are already in mst
        if city_in_tree[v]:
            continue
            
        # Add v to mst and record this edge
        city_in_tree[v] = True
        MST_Edge.append((u, v))
        node_degree[u] += 1
        node_degree[v] += 1

        # Add the edges connected to the newly added node and all vertices not in mst to the mini-heap
        for idx in range(CITY_NUM):
            if city_in_tree[idx] or idx == v:
                continue

            weight = distance_matrix[v][idx]
            heapq.heappush(prior_edge, (weight, v, idx))

    # Check whether mst is successfully built
    if len(MST_Edge) != CITY_NUM - 1:
        print("warning")

    return MST_Edge, node_degree

# Construct a subgraph from a set of odd-degree vertices
def sub_graph(points, distance_matrix):
    sub_graph_distance = np.zeros((len(points), len(points)))
    for i in range(len(points)):
        for j in range(len(points)):
            if i == j:
                # sub_graph_distance[i][j] = 0
                continue
            sub_graph_distance[i][j] = distance_matrix[points[i]][points[j]]
        
    return sub_graph_distance

import networkx as nx

# Generate a minimal perfect matching of a set of points of odd degree
def min_weight_perfect_matching(distance_matrix):
    n = distance_matrix.shape[0]
    if n % 2 != 0:
        raise ValueError("Perfect matching requires an even number of nodes.")

    G = nx.Graph()

    # Add edges, using negative weights to achieve minimum weight matching
    for i in range(n):
        for j in range(i + 1, n):
            weight = distance_matrix[i][j]
            G.add_edge(i, j, weight= - weight)  # negative

    # Calculate the maximum weight matching (actually the minimum weight matching)
    matching = nx.algorithms.matching.max_weight_matching(G, maxcardinality=True)

    # Convert matching to edge list
    result = [(u, v) if u < v else (v, u) for u, v in matching]
    result.sort()
    return result

def generate_matrix(CITY_NUM, seed):
    np.random.seed(seed)
    dist1 = np.random.rand(CITY_NUM, CITY_NUM)
    dist2 = np.random.rand(CITY_NUM, CITY_NUM)
    for M in (dist1, dist2):
        i_lower = np.tril_indices(CITY_NUM, -1)
        M[i_lower] = M.T[i_lower]
    np.fill_diagonal(dist1, 0)
    np.fill_diagonal(dist2, 0)
    
    return dist1, dist2

# Construct adjacency list dict
from collections import defaultdict

def build_edge_dict(edges):
    graph = defaultdict(list)
    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)
    return graph

# Make sure all vertices have even degrees
def even_odd(graph):
    return all(len(nodes) % 2 == 0 for nodes in graph.values())

# Finding Euler circuits
def find_eulerian_circuit(edges):
    # print(edges)
    graph = build_edge_dict(edges)
    # print(graph)

    # print(graph)

    if not even_odd(graph):
        raise ValueError("There is no Euler circuit")
    
    # Hierholzer算法
    circuit = []
    stack = []
    current = next(iter(list(graph.keys())))
    # print(current)
    stack.append(current)

    while stack:
        if graph[current]:
            stack.append(current)
            next_node = graph[current].pop()
            # Remove reverse edges (undirected graph)
            graph[next_node].remove(current)
            current = next_node
        else:
            circuit.append(current)
            current = stack.pop()
    
    circuit.reverse()
    return circuit

def find_hamilton_circuit(eulerian_circuit):
    # The set of visited vertices
    visited = set()
    # hamilton_circuit
    path = []
    for node in eulerian_circuit:
        if node in visited:
            continue
        visited.add(node)
        path.append(node)

    return path + [path[0]]

def christofides_tsp(CITY_NUM, distance_matrix):
    """
    Using Christofides algorithm to find an approximate solution to the TSP problem
    
    Input:
        CITY_NUM: Number of cities
        distance_matrix: Distance matrix

    Output:
        tour: TSP tour (node index list), format: [0, 3, 2, 1, 0]
    """
    
    # 1. Calculate minimum spanning tree (MST)
    mst, node_degree = generate_mst(CITY_NUM, distance_matrix)
    # print(mst, node_degree[30])
    
    # 2. Find nodes with odd degrees
    odd_degree_nodes = [node for node, degree in enumerate(node_degree) if degree % 2 == 1]
    # print(odd_degree_nodes)

    # Construct subgraph
    sub_graph_distance = sub_graph(odd_degree_nodes, distance_matrix)
    # print(sub_graph_distance.shape)

    # Hungarian algorithm generates minimum weight perfect matching
    match_pairs_unique = min_weight_perfect_matching(sub_graph_distance)

    for i, edge in enumerate(match_pairs_unique):
        match_pairs_unique[i] = (odd_degree_nodes[edge[0]], odd_degree_nodes[edge[1]])
    # print(match_pairs_unique)

    # Construct multiple graphs
    multi_graph = mst + match_pairs_unique

    # Calculate Euler circuit
    eulerian_circuit = find_eulerian_circuit(multi_graph)

    # Remove duplicate vertices
    final_path = find_hamilton_circuit(eulerian_circuit)

    final_path = [i+1 for i in final_path]

    return final_path

def generate_matrix(CITY_NUM, seed):
    np.random.seed(seed)
    dist1 = np.random.rand(CITY_NUM, CITY_NUM)
    dist2 = np.random.rand(CITY_NUM, CITY_NUM)
    for M in (dist1, dist2):
        i_lower = np.tril_indices(CITY_NUM, -1)
        M[i_lower] = M.T[i_lower]
    np.fill_diagonal(dist1, 0)
    np.fill_diagonal(dist2, 0)
    
    return dist1, dist2

def generate_initial_by_christofides(CITY_NUM, POP_SIZE, distance_matrix, cost_matrix):
    population = []
    for _ in range(int(POP_SIZE/2)):
        route = christofides_tsp(CITY_NUM, distance_matrix)
        population.append(route)
    for _ in range(int(POP_SIZE/2)):
        route = christofides_tsp(CITY_NUM, cost_matrix)
        population.append(route)
    return population

if __name__ == '__main__':
    d, c = generate_matrix(50, 47)
    print(christofides_tsp(50, d))