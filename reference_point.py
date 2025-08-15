import random
from nsgaii import dominates
from nsgaii import objective_value
import numpy as np

def update_arxiv(arxiv_A, solution):
    arxiv_A[:] = [s for s in arxiv_A if not dominates(solution['objectives'], s['objectives'])]

    for s in arxiv_A:
        if dominates(s['objectives'], solution['objectives']):
            return arxiv_A
    
    arxiv_A.append(solution)
    return arxiv_A

def random_sampling(CITY_NUM, distance_matrix, cost_matrix, eva_count):
    arxiv_A = []
    
    for i in range(eva_count):
        base_route = list(range(1, CITY_NUM+1))
        random.shuffle(base_route)

        current_rt = base_route + [base_route[0]]


        dist, cost = objective_value(current_rt, distance_matrix, cost_matrix)

        solution = {'route': current_rt, 'objectives': [dist, cost]}

        arxiv_A = update_arxiv(arxiv_A, solution)
        
    arxiv_objectives = np.array([s['objectives'] for s in arxiv_A])

    reference_max = np.max(arxiv_objectives, axis=0)
    reference_min = np.min(arxiv_objectives, axis=0)

    ref_point = reference_max + (reference_max - reference_min) * 0.1

    return ref_point