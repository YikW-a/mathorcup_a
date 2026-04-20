import numpy as np
import pandas as pd
import kaiwu as kw

# x[u, j] = 1 表示“节点 u 出现在第 j 个访问位置”
# 目标是最小化整条闭合回路的总边权
# 约束包括：
# 每个位置只能放一个点
# 每个点只能出现一次
# 不允许走不存在的边
# 最后用 KaiwuSDK 的模拟退火求解器求一个近似最优解，再把路径解码出来

# Import distance matrix
# 定义图的权重矩阵 w。
w = np.array([[0, 0, 4, 4, 2],
              [0, 0, 4, 2, 0],
              [4, 4, 0, 3, 3],
              [4, 2, 3, 0, 4],
              [2, 0, 3, 4, 0]])

# Get the number of nodes/获取节点个数
n = w.shape[0]

# Create qubo variable matrix/创建 QUBO 变量矩阵
x = kw.core.ndarray((n, n), "x", kw.core.Binary)
# x[u, j] = 1：节点 u 在第 j 个位置被访问
# 第一维 u：节点编号
# 第二维 j：访问顺序位置

# Get sets of edge and non-edge pairs
# 把边和非边分别挑出来。
edges = [(u, v) for u in range(n) for v in range(n) if w[u, v] != 0]
no_edges = [(u, v) for u in range(n) for v in range(n) if w[u, v] == 0]

# 定义一个函数，用来判断边 (u,v) 是否在整条环路中被使用。
def is_edge_used(x, u, v):
    return kw.core.quicksum([x[u, j] * x[v, j + 1] for j in range(-1, n - 1)])

# 创建一个 QUBO 模型对象。
qubo_model = kw.qubo.QuboModel()

# TSP path cost/TSP 的路径代价，设置目标函数。
qubo_model.set_objective(kw.core.quicksum([w[u, v] * is_edge_used(x, u, v) for u, v in edges]))

# 三个约束
# Node constraint: Each node must belong to exactly one position
qubo_model.add_constraint((x.sum(axis=0) - 1) ** 2 == 0, "sequence_cons", penalty=6.0)

# Position constraint: Each position can have only one node
qubo_model.add_constraint((x.sum(axis=1) - 1) ** 2 == 0, "node_cons", penalty=6.0)

# Edge constraint: Pairs without edges cannot appear in the path
qubo_model.add_constraint(kw.core.quicksum([is_edge_used(x, u, v) for u, v in no_edges]),
    "connect_cons", penalty=6.0)


# 使用模拟退火求解
# Perform calculation using SA optimizer
solver = kw.solver.SimpleSolver(kw.classical.SimulatedAnnealingOptimizer(initial_temperature=100,
                                                                         alpha=0.99,
                                                                         cutoff_temperature=0.001,
                                                                         iterations_per_t=100,
                                                                         size_limit=100))

# 开始求解 QUBO。
# 返回两个东西：
# sol_dict：最优或近优二进制解
# 本质上是“每个变量取 0 还是 1”的字典
# qubo_val：该解对应的 QUBO 总能量值
sol_dict, qubo_val = solver.solve_qubo(qubo_model)

# 检查约束是否满足。
# unsatisfied_count  违反的约束条数
# res_dict  每个约束项的具体数值
# Check the hard constraints for validity and path length
unsatisfied_count, res_dict = qubo_model.verify_constraint(sol_dict)
print("unsatisfied constraint: ", unsatisfied_count)
print("value of constraint term", res_dict)

# 计算路径代价。
# 把求得的二进制解 sol_dict 代回原始目标函数 objective，得到路径代价。
# Calculate the path length using path_cost
path_val = kw.core.get_val(qubo_model.objective, sol_dict)
print('path_cost: {}'.format(path_val))

# 如果没有违反约束，就认为这条路径有效。
if unsatisfied_count == 0:
    print('valid path') # 打印有效路径。
    # Get the numerical value matrix of x
    x_val = kw.core.get_array_val(x, sol_dict) #取出变量矩阵数值。
    # Find the indices of non-zero items
    nonzero_index = np.array(np.nonzero(x_val.T))[1] #找出值为 1 的位置。
    # Print the path order
    print(nonzero_index)
    # 打印路径顺序。
    # 例如输出 [4 0 2 1 3]，意思就是：
    # 第 0 个位置访问 4
    # 第 1 个位置访问 0
    # 第 2 个位置访问 2
    # 第 3 个位置访问 1
    # 第 4 个位置访问 3
    # 因为它建的是闭环，所以默认最后还会回到第一个点。
else:
    print('invalid path')