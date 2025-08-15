import random
from pymoo.indicators.hv import HV
import numpy as np
import matplotlib.pyplot as plt
import time
import multiprocessing
import os
from christofides import generate_initial_by_christofides, generate_initial_population
from matplotlib.animation import FuncAnimation
from nsgaii import crowding_distance_assignment, fast_non_dominated_sort, dominates, objective_value, c_indicator
from reference_point import random_sampling
from evaluate import max_spread, Spacing, Spread
from scipy.stats import mannwhitneyu
import seaborn as sns
import pandas as pd
from openpyxl import Workbook, load_workbook

"""
A Comparative Study on Christofides-Based and Random Initialization Methods for Multi-Objective TSP
"""

def ordered_crossover(p1, p2):
    size = len(p1[:-1])
    offspring = [-1] * size

    # Randomly choose two different position i, j
    # Randomly choose two different index
    idx1, idx2 = sorted(random.sample(range(size), 2))
    seq = set(p1[idx1:idx2+1])

    # Place the path at (idx1, idx2) in parent1 in the child
    offspring[idx1:idx2+1] = p1[idx1:idx2+1]

    # Fill the rest of the children
    # Create a pointer for parent2
    p2_idx = 0
    
    for g in p2[:-1]:
        if g in seq: continue
        while idx1 <= p2_idx <= idx2:
            p2_idx += 1
        offspring[p2_idx] = g
        p2_idx += 1

    return offspring + [offspring[0]]

def two_opt_mutation(tour):
    
    current_tour = tour[:-1] # e.g. [1, 2, 3, 4]
    size = len(current_tour)

    # Randomly choose two different position i, j
    # Randomly choose two different index
    idx1, idx2 = random.sample(range(size), 2)
    
    # Ensure that idx1 < idx
    if idx1 > idx2:
        idx1, idx2 = idx2, idx1

    # Create new route
    # 1. From start to idx1c(inclusive)
    # 2. Reverse the segment from idx1+1 to idx2 (inclusive)
    # 3. From idex2+1 to end (inclusive)
    new_tour = current_tour[:idx1 + 1] + current_tour[idx1 + 1 : idx2 + 1][::-1] + current_tour[idx2 + 1 :]

    # Closed path
    new_tour = new_tour + [new_tour[0]]

    return new_tour

def selection(population, k):
    pool = random.sample(population, k)
    for individual in pool:
        if not isinstance(individual, dict) or 'rank' not in individual:
            raise TypeError("Input population elements must be dictionaries with 'rank' key.")
    pool.sort(key=lambda x: x['rank'])
    pri_pool = [pool[0]]
    for p in pool[1:]:
        if p['rank'] != pool[0]['rank']:
            break
        pri_pool.append(p)
    
    pri_pool.sort(key=lambda x: x['crowding_distance'], reverse=True)
    return pri_pool[0]


def nsga2(POP_SIZE, mode, CROSSOVER_RATE, MUTATION_RATE, CITY_NUM, distance_matrix, cost_matrix):
    # christofides_solutions = [item['objectives'] for item in population]
    # christofides_solutions = np.array(christofides_solutions)

    # Initialize population
    population_chri = []
    for route in generate_initial_by_christofides(CITY_NUM, POP_SIZE, distance_matrix, cost_matrix):
        dist, cost = objective_value(route, distance_matrix, cost_matrix)
        population_chri.append({'route': route, 'objectives': [dist, cost]})

    # Initialize population
    population_norm = []

    for route in generate_initial_population(POP_SIZE, CITY_NUM):
        dist, cost = objective_value(route, distance_matrix, cost_matrix)
        population_norm.append({'route': route, 'objectives': [dist, cost]})

    gen = 0
    re = fast_non_dominated_sort(population_chri, POP_SIZE)
    population_chri = []
    for front in re:
        for indi in front:
            population_chri.append(indi)

    re = fast_non_dominated_sort(population_norm, POP_SIZE)
    population_norm = []
    for front in re:
        for indi in front:
            population_norm.append(indi)
    # fast_non_dominated_sort(population_chri, POP_SIZE)
    # print(type(population_chri[0]['rank']))
    # history_pareto = []

    start = time.time()
    while True: 

        gen += 1
        # current_pareto = collect_pareto_front(population_chri)
        # history_pareto.append(current_pareto)

        # objectives = np.array([s['objectives'] for s in population_chri])
        # if mode == 1:
        #     hv_evo.append(calculate_hv(objectives, ref_point))

        offspring_chri = []
        offspring_norm = []

        while len(offspring_chri) < POP_SIZE:
            
            p1_chri = selection(population_chri, 3)
            p2_chri = selection(population_chri, 3)

            p1_norm = selection(population_norm, 3)
            p2_norm = selection(population_norm, 3)
            if random.random() <= CROSSOVER_RATE:
                child_route1_chri = ordered_crossover(p1_chri['route'], p2_chri['route'])
                child_route2_chri = ordered_crossover(p2_chri['route'], p1_chri['route'])

                child_route1_norm = ordered_crossover(p1_norm['route'], p2_norm['route'])
                child_route2_norm = ordered_crossover(p2_norm['route'], p1_norm['route'])
            else:
                child_route1_chri = p1_chri['route']
                child_route2_chri = p2_chri['route']

                child_route1_norm = p1_norm['route']
                child_route2_norm = p2_norm['route']
            if random.random() <= MUTATION_RATE:
                child_route1_chri = two_opt_mutation(child_route1_chri)
                child_route2_chri = two_opt_mutation(child_route2_chri)

                child_route1_norm = two_opt_mutation(child_route1_norm)
                child_route2_norm = two_opt_mutation(child_route2_norm)

            dist1_chri, cost1_chri = objective_value(child_route1_chri, distance_matrix, cost_matrix)
            dist2_chri, cost2_chri = objective_value(child_route2_chri, distance_matrix, cost_matrix)

            dist1_norm, cost1_norm = objective_value(child_route1_norm, distance_matrix, cost_matrix)
            dist2_norm, cost2_norm = objective_value(child_route2_norm, distance_matrix, cost_matrix)

            offspring_chri.append({'route': child_route1_chri, 'objectives': [dist1_chri, cost1_chri]})
            offspring_chri.append({'route': child_route2_chri, 'objectives': [dist2_chri, cost2_chri]})

            offspring_norm.append({'route': child_route1_norm, 'objectives': [dist1_norm, cost1_norm]})
            offspring_norm.append({'route': child_route2_norm, 'objectives': [dist2_norm, cost2_norm]})

        # print("dahskdbasjhakwjfklncjhgafjvkalsnfcaklnckjlajekfhuaiehfjkancjbajknkfajhlajlkcnx cgaeuifjdlnvdhjsgvsdkhvoaenfakjne")

        # Merge and sort
        population_chri += offspring_chri

        population_norm += offspring_norm


        # Perform non-dominated sorting on the population
        fronts = fast_non_dominated_sort(population=population_chri, N=POP_SIZE)
        new_population = []
        for front in fronts:
            for indi in front:
                new_population.append(indi)

        population_chri = new_population

        fronts = fast_non_dominated_sort(population=population_norm, N=POP_SIZE)
        new_population = []
        for front in fronts:
            for indi in front:
                new_population.append(indi)

        population_norm = new_population

        end = time.time()
        if mode == 1:
            if gen == 1000:
                break
            else:
                continue
        else:
            if end - start >= 3600:
                break
            else:
                continue

    # current_pareto = collect_pareto_front(population_chri)
    # history_pareto.append(current_pareto)

    # objectives = np.array([s['objectives'] for s in population_chri])
    # if mode == 1:
    #     hv_evo.append(calculate_hv(objectives, ref_point))

    chri_norm = c_indicator(population_chri, population_norm)
    norm_chri = c_indicator(population_norm, population_chri)

    if mode == 1:
        return population_chri, population_norm, chri_norm, norm_chri
    else:
        return population_chri, population_norm, gen, chri_norm, norm_chri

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

def calculate_hv(objectives, ref_point):
    hv_calc   = HV(ref_point=ref_point)
    hv_value  = hv_calc(objectives)
    return hv_value


def multi_process_nsga2(process_id, CITY_NUM, POP_SIZE, mode, crossover_rate, mutation_rate, base_seed):

    # Set output folder
    if mode == 1:
        output_dir = "output1000"
    else:
        output_dir = "output1h"

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Set a unique random seed for each operation
    current_seed = base_seed + process_id
    np.random.seed(current_seed)
    random.seed(current_seed)

    # with open(f'{output_dir}/result.txt', 'a') as f:
    #     f.write(f"Starting Process {process_id}...\n")

    # 生成本次进程实例，diatance_matrix & cost_matrix
    distance_matrix, cost_matrix = generate_matrix(CITY_NUM, current_seed)

    random.seed(None)
    np.random.seed(None)

    # if mode == 1:
    #     return population_chri, population_normal, chri_norm, norm_chri
    # else:
    #     return population_chri, population_normal, gen, chri_norm, norm_chri

    # chri_norm_arxiv = []
    # norm_chri_arxiv = []

    if mode == 1:
        # Determine the reference point for this process
        ref_point = random_sampling(CITY_NUM, distance_matrix, cost_matrix, 1000 * POP_SIZE)
        final_population_chri, final_population_norm, chri_norm, norm_chri = nsga2(
            POP_SIZE=POP_SIZE,
            CROSSOVER_RATE=crossover_rate,
            mode=mode,
            MUTATION_RATE=mutation_rate,
            CITY_NUM=CITY_NUM,
            distance_matrix=distance_matrix,
            cost_matrix=cost_matrix,
        )
        # chri_norm_arxiv.append(chri_norm)
        # norm_chri_arxiv.append(norm_chri)
        
    else:
        final_population_chri, final_population_norm, gen_count, chri_norm, norm_chri = nsga2(
            POP_SIZE=POP_SIZE,
            CROSSOVER_RATE=crossover_rate,
            mode=mode,
            MUTATION_RATE=mutation_rate,
            CITY_NUM=CITY_NUM,
            distance_matrix=distance_matrix,
            cost_matrix=cost_matrix,
        )
        # Determine the reference point for this process
        ref_point = random_sampling(CITY_NUM, distance_matrix, cost_matrix, int(POP_SIZE * gen_count))
        # chri_norm_arxiv.append(chri_norm)
        # norm_chri_arxiv.append(norm_chri)
        
    
    # with open(f'{output_dir}/result.txt', 'a') as f:
    #     f.write(f"Reference Point for current process: ({ref_point[0]}, {ref_point[1]})\n")

    # Get the target value from the final population
    objectives_chri = [s['objectives'] for s in final_population_chri]
    objectives_normal = [s['objectives'] for s in final_population_norm]

    # Calculate spacing measure
    spacing_chri = Spacing(objectives_chri)
    spacing_norm = Spacing(objectives_normal)

    objectives_chri = np.array(objectives_chri)
    objectives_normal = np.array(objectives_normal)
    # Calculate max spread
    MS_chri = max_spread(objectives_chri)
    MS_norm = max_spread(objectives_normal)

    # Calculate spread measure
    spread_chri = Spread(objectives_chri)
    spread_norm = Spread(objectives_normal)

    # Drawing
    plt.figure(figsize=(6, 6))
    plt.scatter(objectives_chri[:,0], objectives_chri[:,1], color='blue', marker='.', s=100, label='final pareto front - Christofides')
    plt.scatter(objectives_normal[:,0], objectives_normal[:,1], color='red', marker='x', s=50, label='final pareto front - Normal')
    plt.xlabel('Objective1')
    plt.ylabel('Objective2')
    plt.title('Comparison of Objective Values')
    plt.legend()
    # plt.scatter(christofides_solutions[:, 0], christofides_solutions[:, 1], color='red', marker='*', s=150, label='christofides initial solutions')
    plt.savefig(f"{output_dir}/PROCESS_{process_id}_Final_Front.png")

    # Calculate HyperVolume
    current_hv_chri = calculate_hv(objectives_chri, ref_point)
    current_hv_norm = calculate_hv(objectives_normal, ref_point)



    with open(f'{output_dir}/result.txt', 'a') as f:
        f.write(f"Finished Process {process_id}. Christofise_HV = {current_hv_chri:.4f}, Normal_HV = {current_hv_norm:.4f}. The C indicator of christofides to normal is {chri_norm}, of normal to christofides is {norm_chri}.\n\n")

    return current_hv_chri, current_hv_norm, spacing_chri, spacing_norm, MS_chri, MS_norm, spread_chri, spread_norm

# chri_norm_arxiv = np.array(chri_norm_arxiv)
    # norm_chri_arxiv = np.array(norm_chri_arxiv)
    # print(chri_norm_arxiv)
    # colors = ['blue' if a > b else 'red' if a < b else 'gray' for a, b in zip(chri_norm_arxiv, norm_chri_arxiv)]

    # plt.figure(figsize=(6, 6))
    # plt.scatter(chri_norm_arxiv, norm_chri_arxiv, c=colors, s=80, alpha=0.7, edgecolors='k')

    # # Draw a diagonal line
    # lim_min = min(chri_norm_arxiv.min(), norm_chri_arxiv.min()) - 0.05
    # lim_max = min(chri_norm_arxiv.max(), norm_chri_arxiv.max()) + 0.05
    # plt.plot([lim_min, lim_max], [lim_min, lim_max], 'k--', linewidth=1)

    # # Set coordinate range
    # plt.xlim(lim_min, lim_max)
    # plt.ylim(lim_min, lim_max)

    # plt.xlabel('C(chri, norm)')
    # plt.ylabel('C(norm, chri)')
    # plt.title('C Indicator Scatter Plot')
    # plt.savefig(f"{output_dir}/PROCESS_{process_id}_C_Indicator.png")


    # if mode == 1:
    #     fig, ax = plt.subplots(figsize=(10, 10))
    #     sc = ax.scatter([], [], color='blue')
    #     ax.set_xlim(0, 35)
    #     ax.set_ylim(0, 35)
    #     ax.set_xlabel('Objective 1')
    #     ax.set_ylabel('Objective 2')
    #     ax.set_title('Pareto Front Evolution (Animation)')
    #     max_gen = 1000
    #     ani = FuncAnimation(fig, update, frames=max_gen, init_func=init, blit=True, repeat=False)
    #     ani.save(f'{output_dir}/PROCESS_{process_id}_Evo.gif', writer='pillow', fps=50)

    # def init():
    #     sc.set_offsets(np.empty((0, 2)))
    #     return sc,

    # def update(frame):
    #     points = history_pareto[frame]
    #     sc.set_offsets(points)
    #     ax.set_title(f'Pareto Front - Generation {frame+1}')
    #     return sc,

        

    # else:
    #     ani = FuncAnimation(fig, update, frames=gen_count, init_func=init, blit=True, repeat=False)
    #     ani.save(f'{output_dir}/PROCESS_{process_id}_Evo.gif', writer='pillow', fps=50)
    # if mode == 1:
    #     plt.figure(figsize=(8, 5))
    #     plt.plot(range(1, len(final_hv_evo)+1), final_hv_evo, 'o-', color='red')
    #     plt.xlabel('Generation')
    #     plt.ylabel('HV')
    #     plt.title('HV Convergence Curve')
    #     plt.grid(True)
    #     plt.savefig(f'{output_dir}/PROCESS_{process_id}_HV_Evo.png')

def box_plot_u_test(data_chri, data_norm, indicator):
    data = {
        indicator: np.concatenate([data_chri, data_norm]),
        'Method': ['Christofides'] * 30 + ['Normal'] * 30
    }
    df = pd.DataFrame(data)

    # Significance test
    _, p_value = mannwhitneyu(data_chri, data_norm, alternative='two-sided')

    # Prepare for drawing 
    _, ax = plt.subplots(figsize=(8, 8), dpi=100)

    # Draw a box plot and indicate the mean
    sns.boxplot(
        x='Method',
        y=indicator,
        data=df,
        ax=ax,
        width=0.5,
        # Enable average value display
        showmeans=True,  
        meanprops={      
            'marker': '*',          
            'markerfacecolor': 'red', 
            'markeredgecolor': 'red', 
            'markersize': '10'        
        }
    )

    # Indicate p-value
    y_max = df[indicator].max()
    # Dynamically calculate the height of the horizontal line
    bar_height = y_max + (y_max - df[indicator].min()) * 0.05
    # Dynamically calculate the height of the text
    text_height = bar_height + (y_max - df[indicator].min()) * 0.02 

    ax.plot([0, 0, 1, 1], [bar_height, text_height, text_height, bar_height], lw=1.5, c='black')

    # Format the displayed text of the p-value
    if p_value < 0.001:
        p_text = "p < 0.001"
    else:
        p_text = f"p = {p_value:.3f}"

    # Adding text to a diagram
    ax.text(0.5, text_height, p_text, ha='center', va='bottom', fontsize=12, weight='bold')

    sns.swarmplot(x='Method', y=indicator, data=df, color=".25", size=4, ax=ax)

    # Beautify charts
    ax.set_title(f'{indicator} Comparison', fontsize=16, weight='bold', pad=20)
    ax.set_xlabel('Initialization Method', fontsize=12)
    ax.set_ylabel(indicator, fontsize=12)
    ax.tick_params(axis='both', which='major', labelsize=11)
    sns.despine()
    plt.tight_layout()

    # Save figure
    plt.savefig(f'{output_dir}/{indicator}_comparison_boxplot.png', dpi=300)

if __name__ == '__main__':
    NUM_PROCESS = 30

    # Parameter settings
    POP_SIZE = 100
    MODE = 1
    CROSSOVER_RATE = 1.0
    MUTATION_RATE = 0.05
    CITY_NUM = 50 

    # EVA_COUNT = 1.8 * 10 ** 7

    # num_cores = os.cpu_count()
    # if num_cores > 1:
    #     num_processes = num_cores - 8
    # else:
    #     num_processes = 1

    os.makedirs("output1000", exist_ok=True)
    os.makedirs("output1h", exist_ok=True)

    if MODE == 1:
        output_dir = "output1000"
    else:
        output_dir = "output1h"

    # with open(f'{output_dir}/result.txt', 'a') as f:
    #     f.write(f"Detected {num_cores} CPU cores. Will use {num_processes} processes for processing.\n")

    # Prepare parameters (tuple) for each training
    process_args = []
    BASE_SEED = 50


    open(f'{output_dir}/result.txt', 'w').close()

    for i in range(NUM_PROCESS):
        process_args.append((
            i,
            CITY_NUM,
            POP_SIZE,
            MODE,
            CROSSOVER_RATE,
            MUTATION_RATE,
            BASE_SEED,
        ))

    all_results = []

    # Create a process pool
    with multiprocessing.Pool(processes=15) as pool:
        # starmap() applies a function to each item in the iterable process_args
        # Assigning parameters and collecting results
        # Results are returned in the order of the input iterables
        all_results = pool.starmap(multi_process_nsga2, process_args)

    hv_chri, hv_norm, sp_chri, sp_norm, ms_chri, ms_norm, spread_chri, spread_norm = zip(*all_results)


    box_plot_u_test(hv_chri, hv_norm, 'Hypervolume')
    box_plot_u_test(sp_chri, sp_norm, 'Spacing')
    box_plot_u_test(ms_chri, ms_norm, 'Max Spread')
    box_plot_u_test(spread_chri, spread_norm, 'Spread')

    # ev_re = (sum(item)/len(item) for item in [hv_chri, hv_norm, sp_chri, sp_norm, ms_chri, ms_norm, spread_chri, spread_norm])

    # wb = load_workbook(f"{output_dir}/evaluation_result.xlsx")
    # ws = wb.active


    # ws.append(ev_re)

    # wb.save(f"{output_dir}/evaluation_result.xlsx")

    # average_hv_chri = np.mean(hv_chri)
    # average_hv_norm = np.mean(hv_norm)

    # with open(f'{output_dir}/result.txt', 'a') as f:
    #     f.write(f'HV for christofides optimization is {average_hv_chri}, for normal is {average_hv_norm}.\n')