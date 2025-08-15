
# 计算所有解的拥挤距离
# 输入为某个非支配前沿解集
# 输出为解集中各个解的拥挤距离
def crowding_distance_assignment(I):
    """
    给当前前沿（I）中的个体计算拥挤距离。
    
    参数:
        I: list，当前非支配前沿个体列表（每个个体是 dict）
        在每个个体中增加或更新 'crowding_distance' 字段
    """
    num_individuals = len(I)
    if num_individuals == 1:
        I[0]['crowding_distance'] = float('inf')
        return I
    num_objectives = len(I[0]['objectives'])

    # 初始化每个个体的拥挤距离
    for ind in I:
        ind['crowding_distance'] = 0.0 # 使用浮点数初始化，确保后续计算正确

    # 在每个目标函数的维度上，都计算解的拥挤距离，最后加和
    for m in range(num_objectives):
        # 根据第 m 个目标对个体排序（升序）
        I.sort(key=lambda x: x['objectives'][m])
        
        # 赋予边界个体无穷大距离
        # 确保I至少有两个个体，否则索引I[-1]会出错
        I[0]['crowding_distance'] = float('inf')
        I[-1]['crowding_distance'] = float('inf')
            
        f_min = I[0]['objectives'][m]
        f_max = I[-1]['objectives'][m]
        
        if f_max == f_min:
            continue  # 避免除以零，如果所有目标值都相同，此维度不提供区分度

        # 计算中间解的拥挤距离
        for i in range(1, num_individuals - 1):
            prev_obj = I[i - 1]['objectives'][m]
            next_obj = I[i + 1]['objectives'][m]
            I[i]['crowding_distance'] += (next_obj - prev_obj) / (f_max - f_min)
    return I

# 快速停止非支配排序算法
def fast_non_dominated_sort(population, N):
    """
    对种群进行快速非支配排序
    :param population: 种群，假设每个个体有多个目标函数值
    :return: 返回分层后的前沿列表，每个前沿包含个体的索引
    """

    # 初始化支配计数和被支配集合
    domination_counts = [0] * len(population)
    dominated_solutions = [[] for _ in range(len(population))]
    fronts = [[]]

    # 临时存储每个个体的目标值，避免重复访问字典
    obj_values = [p['objectives'] for p in population]

    # 第一步：计算支配关系
    for i, p in enumerate(obj_values):
        for j, q in enumerate(obj_values[i+1:]):
            if dominates(p, q):  # p支配q
                dominated_solutions[i].append(i+1+j)
                domination_counts[i+1+j] += 1
            elif dominates(q, p):  # q支配p
                dominated_solutions[i+1+j].append(i)
                domination_counts[i] += 1
        if domination_counts[i] == 0:  # p属于第一层前沿
            population[i]['rank'] = 0
            fronts[0].append(i)

    # 第二步：分层
    current_front = 0
    while True:
        next_front = []
        for p in fronts[current_front]:
            for q in dominated_solutions[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:  # q属于下一层前沿
                    population[q]['rank'] = current_front + 1
                    next_front.append(q)

        # 如果下一个前沿为空，则所有个体都已分层完毕，停止循环
        if not next_front:
            break

        fronts.append(next_front)
        current_front += 1

    # 根据N截断
    result_fronts = []
    count = 0
    for front in fronts:
        current_front_indi = [population[idx] for idx in front]
        current_front_indi = crowding_distance_assignment(current_front_indi)
        if count + len(current_front_indi) <= N:
            result_fronts.append(current_front_indi)
            count += len(current_front_indi)
        else:
            # 需要拥挤距离
            remaining_count = N - count
            current_front_indi.sort(key=lambda x: x['crowding_distance'], reverse=True)
            result_fronts.append(current_front_indi[:remaining_count])
            break

    return result_fronts

def dominates(obj1, obj2):
    """
    判断 obj1 是否支配 obj2（适用于最小化目标）。
    obj1 和 obj2 是元组，例如 (distance, cost)
    """
    return all(x <= y for x, y in zip(obj1, obj2)) and any(x < y for x, y in zip(obj1, obj2))

def c_dominates(obj1, obj2):
    return any(x <= y for x, y in zip(obj1, obj2))

def c_indicator(pop1, pop2):
    objectives1 = [p['objectives'] for p in pop1]
    objectives2 = [p['objectives'] for p in pop2]

    dominate_count = 0
    for b in objectives2:
        if any(dominates(a, b) for a in objectives1):
            dominate_count += 1
    
    return dominate_count / len(objectives2) if len(objectives2) > 0 else 0.0

def objective_value(route, distance_matrix, cost_matrix):
    total_distance = 0
    total_cost = 0
    for i in range(len(route)-1):
        total_distance += distance_matrix[route[i]-1][route[i+1]-1]
        total_cost += cost_matrix[route[i]-1][route[i+1]-1]

    return total_distance, total_cost

def count_non_dominate(POP_SIZE, CITY_NUM, distance_matrix, cost_matrix):
    # 初始化种群，使用两种方式
    population_normal = []
    population_chris = []

    for route in generate_initial_population(POP_SIZE, CITY_NUM):
        dist, cost = objective_value(route, distance_matrix, cost_matrix)
        population_normal.append({'route': route, 'objectives': [dist, cost]})
    
    for route in generate_initial_by_christofides(CITY_NUM, POP_SIZE, distance_matrix, cost_matrix):
        dist, cost = objective_value(route, distance_matrix, cost_matrix)
        population_chris.append({'route': route, 'objectives': [dist, cost]})

    # fast_non_dominated_sort(population_normal, POP_SIZE)
    # fast_non_dominated_sort(population_chris, POP_SIZE)

    # count_nor = len([i for i in population_normal if i['rank'] == 0])
    # count_chr = len([i for i in population_chris if i['rank'] == 0])

    # return count_nor, count_chr

    return population_dominated_count(population_normal), population_dominated_count(population_chris)

def collect_pareto_front(population):
    pareto_front = [item['objectives'] for item in population if item['rank'] == 0]
    return np.array(pareto_front)

def population_dominated_count(population):
    dominated_counts = [0] * len(population)

    obj_values = [p['objectives'] for p in population]
    for i, p in enumerate(obj_values):
        for j, q in enumerate(obj_values[i+1:]):
            if dominates(p, q):  # p支配q
                dominated_counts[i+1+j] += 1
            elif dominates(q, p):  # q支配p
                dominated_counts[i] += 1
        
    return np.mean(dominated_counts)

def multi_count_non_dominate(process_id, CITY_NUM, POP_SIZE, base_seed):
    current_seed = process_id
    np.random.seed(current_seed)
    random.seed(current_seed)

    # print(f"Starting Process {process_id}...")

    # 生成本次进程实例，diatance_matrix & cost_matrix
    distance_matrix, cost_matrix = generate_matrix(CITY_NUM, current_seed)

    random.seed(None)
    np.random.seed(None)

    # 运行以计算使用两种方法初始种群的帕累托前沿数量
    count_nor, count_chr = count_non_dominate(
        POP_SIZE=POP_SIZE,
        CITY_NUM=CITY_NUM,
        distance_matrix=distance_matrix,
        cost_matrix=cost_matrix
    )

    return count_nor, count_chr

import os
import numpy as np
if __name__ == '__main__':
    a, b = []
    print(a, b)