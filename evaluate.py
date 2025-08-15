import numpy as np
import matplotlib.pyplot as plt

# 最大分布
def max_spread(objectives):

    objectives = np.array(objectives)

    max_vals = np.max(objectives, axis=0)
    min_vals = np.min(objectives, axis=0)

    spread = np.sqrt(np.sum((max_vals - min_vals) ** 2))

    return spread

def l1_distance(c1, c2):
    # 计算两个解之间的l1范式距离
    distance = sum(abs(s1 - s2) for s1, s2 in zip(c1, c2))
    return distance

def Spacing(objectives):
    N = len(objectives)

    # 计算每个解的d1(ai, A/ai)
    d1_values = []
    for i in range(N):
        other_cs = objectives[:i] + objectives[i+1:]
        distances = [l1_distance(objectives[i], b) for b in other_cs]
        d1_values.append(min(distances))
    
    # 计算d1值的平均
    d_bar = np.mean(d1_values)

    # 计算求和部分 (d_bar - d1)^2
    sum_squares = sum([(d_bar - d) ** 2 for d in d1_values])

    sp_value = np.sqrt(sum_squares / (N - 1))

    return sp_value

# def Spread(objectives):
#     objectives_copy = sorted(objectives, key=lambda x:x[0])
#     objectives_copy = np.array(objectives_copy)
#     N = objectives_copy.shape[0]

#     diffs = objectives_copy[1:] - objectives_copy[:-1]
#     d_bar = np.mean(diffs)

#     if d_bar == 0:
#         return 0.0
    
#     spread_prime = np.sum(np.abs(diffs - d_bar)) / ((N - 1) * d_bar)
#     # print(spread_prime)
#     return spread_prime

def Spread(objectives):
    objectives_copy = sorted(objectives, key=lambda x: x[0])
    objectives_copy = np.array(objectives_copy)
    N = objectives_copy.shape[0]

    # 计算相邻解的距离（这里用L1）
    diffs = objectives_copy[1:] - objectives_copy[:-1]
    d = np.linalg.norm(diffs, ord=1, axis=1)
    d_bar = np.mean(d)

    if d_bar == 0:
        return 0.0

    spread_prime = np.sum(np.abs(d - d_bar)) / ((N - 1) * d_bar)
    return spread_prime


if __name__ == '__main__':
    a = [[0,1],
         [1,3],
         [3,5],
         [2,1]]
    # print(max_spread(a))
    # print(Spacing(a))
    print(Spread(a))
    # print(Spread(a))
    # plt.boxplot(a[:, 0])
    # plt.show()

    
    
