# KaiwuSDK 与量子真机核心代码片段

本文档整理赛题论文中可附录展示的核心代码片段。完整工程代码位于 [src](/Users/yijiawen/YJW/竞赛/mathorcup/A题/src) 与 [run_mathorcup_kaiwu.py](/Users/yijiawen/YJW/竞赛/mathorcup/A题/run_mathorcup_kaiwu.py)，此处只保留和“QUBO 建模、KaiwuSDK 求解、量子真机调用、平台 CSV 上传、结果解码校验”直接相关的关键部分。

## 1. QUBO 模型构建核心片段

以下片段以问题一 TSP 为例，展示如何使用 KaiwuSDK 创建二进制位置变量、设置目标函数，并将一热约束以惩罚项形式加入 QUBO 模型。问题二、三、四均沿用该基本结构，只是在目标函数中增加时间窗惩罚、锚点窗口或分车子问题。

```python
import kaiwu as kw


def build_q1_tsp_model(travel_time, customer_ids, penalties):
    n = len(customer_ids)
    customer_index = {idx: customer_id for idx, customer_id in enumerate(customer_ids)}

    # x[row, pos] = 1 表示第 row 个客户被安排在路径第 pos 个访问位置
    x = kw.core.ndarray((n, n), "x", kw.core.Binary)
    model = kw.qubo.QuboModel()

    start_cost = kw.core.quicksum(
        [float(travel_time.loc[0, customer_index[row]]) * x[row, 0] for row in range(n)]
    )
    inter_cost = kw.core.quicksum(
        [
            float(travel_time.loc[customer_index[row], customer_index[col]])
            * x[row, pos]
            * x[col, pos + 1]
            for pos in range(n - 1)
            for row in range(n)
            for col in range(n)
        ]
    )
    end_cost = kw.core.quicksum(
        [float(travel_time.loc[customer_index[row], 0]) * x[row, n - 1] for row in range(n)]
    )

    objective = start_cost + inter_cost + end_cost
    model.set_objective(objective)

    # 每个访问位置恰好安排一个客户
    position_violation = kw.core.quicksum(
        [(kw.core.quicksum([x[row, pos] for row in range(n)]) - 1) ** 2 for pos in range(n)]
    )

    # 每个客户恰好访问一次
    customer_violation = kw.core.quicksum(
        [(kw.core.quicksum([x[row, pos] for pos in range(n)]) - 1) ** 2 for row in range(n)]
    )

    model.add_constraint(customer_violation == 0, "customer_once", penalty=penalties.customer_penalty)
    model.add_constraint(position_violation == 0, "position_once", penalty=penalties.position_penalty)

    return model, x
```

## 2. KaiwuSDK 模拟退火求解片段

模拟退火路径用于本地快速验证 QUBO 建模是否正确，并对每题进行多轮采样取优。该路径不依赖真机排队，适合调参、校验约束和生成论文中的本地对照结果。

```python
import kaiwu as kw


def create_sa_solver(config):
    optimizer = kw.classical.SimulatedAnnealingOptimizer(
        initial_temperature=config.initial_temperature,
        alpha=config.alpha,
        cutoff_temperature=config.cutoff_temperature,
        iterations_per_t=config.iterations_per_t,
        size_limit=config.size_limit,
    )
    return kw.solver.SimpleSolver(optimizer)


def solve_qubo_with_sa(model, x, customer_ids, config):
    solver = create_sa_solver(config)
    sol_dict, qubo_val = solver.solve_qubo(model)

    unsatisfied_count, constraint_values = model.verify_constraint(sol_dict)
    x_val = kw.core.get_array_val(x, sol_dict)

    route_order = []
    for pos in range(len(customer_ids)):
        row = int(max(range(len(customer_ids)), key=lambda r: x_val[r][pos]))
        route_order.append(customer_ids[row])

    route = [0] + route_order + [0]
    return route, qubo_val, unsatisfied_count, constraint_values
```

## 3. KaiwuSDK 直连量子真机片段

本项目的真机入口采用 KaiwuSDK 的 `CIMOptimizer`。由于相干伊辛机存在参数精度限制，代码中额外接入 `PrecisionReducer`，将模型系数适配到指定 bit 精度。认证信息由本地 `sdk.txt` 读取，格式为 `user_id="...", sdk_code="..."`。

```python
import ast
from pathlib import Path

import kaiwu as kw
from kaiwu.common import CheckpointManager as ckpt


def load_sdk_credentials(sdk_txt_path):
    text = Path(sdk_txt_path).read_text(encoding="utf-8").strip()
    entries = {}
    for raw_part in text.split(","):
        key, raw_value = raw_part.strip().split("=", 1)
        entries[key.strip()] = ast.literal_eval(raw_value.strip())
    return str(entries["user_id"]), str(entries["sdk_code"])


def create_cim_solver(config, sdk_txt_path):
    user_id, sdk_code = load_sdk_credentials(sdk_txt_path)
    kw.license.init(user_id, sdk_code)
    kw.license.ensure_license()

    ckpt.save_dir = config.checkpoint_dir
    optimizer = kw.cim.CIMOptimizer(
        task_name=config.task_name,
        wait=config.wait,
        interval=config.interval,
        project_no=config.project_no,
        task_mode=config.task_mode,
        sample_number=config.sample_number,
    )

    # 真机参数精度适配，本文默认使用 8 bit
    optimizer = kw.cim.PrecisionReducer(optimizer, config.precision_bits)
    return kw.solver.SimpleSolver(optimizer)


def solve_qubo_with_cim(model, x, customer_ids, config, sdk_txt_path):
    solver = create_cim_solver(config, sdk_txt_path)
    sol_dict, qubo_val = solver.solve_qubo(model)

    unsatisfied_count, constraint_values = model.verify_constraint(sol_dict)
    x_val = kw.core.get_array_val(x, sol_dict)
    return x_val, qubo_val, unsatisfied_count, constraint_values
```

## 4. 平台上传 QUBO/Ising CSV 生成片段

除 SDK 直连真机外，赛题平台也支持上传 QUBO 或 Ising 矩阵 CSV。本文先构造 QUBO 矩阵，再进行 8bit 精度适配；同时调用 KaiwuSDK 官方转换函数生成 Ising 矩阵，供平台选择 `Ising` 类型时上传。

```python
import numpy as np
import pandas as pd
import kaiwu as kw


def export_platform_matrix_pair(qubo_matrix, qubo_csv_path):
    raw_matrix = np.asarray(qubo_matrix)

    # QUBO 矩阵精度适配，并检查是否满足 Kaiwu 官方位宽要求
    export_matrix = kw.qubo.adjust_qubo_matrix_precision(raw_matrix).astype(int)
    kw.qubo.check_qubo_matrix_bit_width(export_matrix)

    pd.DataFrame(export_matrix).to_csv(qubo_csv_path, index=False, header=False)

    # QUBO 转 Ising；平台选择 Ising 矩阵类型时上传该文件
    ising_matrix, _ = kw.conversion.qubo_matrix_to_ising_matrix(export_matrix)
    ising_matrix = kw.ising.adjust_ising_matrix_precision(ising_matrix).astype(int)

    ising_csv_path = qubo_csv_path.replace(".csv", "_ising.csv")
    pd.DataFrame(ising_matrix).to_csv(ising_csv_path, index=False, header=False)

    return qubo_csv_path, ising_csv_path
```

实际工程中还增加了动态范围压缩和兜底惩罚系数策略，保证导出的 QUBO/Ising 系数尽量落在平台 `8bit INT[-128,127]` 可接受范围内。完整实现见 [precision_export.py](/Users/yijiawen/YJW/竞赛/mathorcup/A题/src/precision_export.py)。

## 5. 真机/平台结果解码与校验片段

平台返回的 `Hamiltonian` 或 `quboValue` 不是赛题目标值，必须先把自旋或二进制解还原为路线，再用原始旅行时间和时间窗重新计算目标。若上传的是 Ising CSV，返回自旋一般按 `+1 -> 1`、`-1 -> 0` 还原，最后一维辅助自旋在解码位置变量时忽略。

```python
import numpy as np


def decode_ising_position_solution(spins, n, customer_ids):
    # Kaiwu QUBO 转 Ising 后通常会多出一维辅助自旋，位置变量只取前 n*n 位
    bits = np.array([1 if spin > 0 else 0 for spin in spins[: n * n]], dtype=int)
    x_matrix = bits.reshape((n, n))

    row_sum = x_matrix.sum(axis=1)
    col_sum = x_matrix.sum(axis=0)
    feasible = bool((row_sum == 1).all() and (col_sum == 1).all())

    if not feasible:
        return None, False

    route_order = []
    for pos in range(n):
        row = int(np.argmax(x_matrix[:, pos]))
        route_order.append(customer_ids[row])

    route = [0] + route_order + [0]
    return route, True
```

## 6. 本项目对应运行命令

默认命令会同时执行本地 SA 多轮取优和平台矩阵导出：

```bash
python run_mathorcup_kaiwu.py --question q1
python run_mathorcup_kaiwu.py --question q2
python run_mathorcup_kaiwu.py --question q3
python run_mathorcup_kaiwu.py --question q4
```

若需要通过 KaiwuSDK 直连真机，在默认流程上追加：

```bash
python run_mathorcup_kaiwu.py --question q1 --with-cim --task-name mathorcup_q1
python run_mathorcup_kaiwu.py --question q2 --with-cim --task-name mathorcup_q2
python run_mathorcup_kaiwu.py --question q3 --with-cim --task-name mathorcup_q3
python run_mathorcup_kaiwu.py --question q4 --with-cim --task-name mathorcup_q4
```

若只生成平台上传矩阵：

```bash
python run_mathorcup_kaiwu.py --question q1 --backend matrix
python run_mathorcup_kaiwu.py --question q2 --backend matrix
python run_mathorcup_kaiwu.py --question q3 --backend matrix
python run_mathorcup_kaiwu.py --question q4 --backend matrix
```

生成后，平台选择 `QUBO` 时上传普通 `.csv` 文件；选择 `Ising` 时上传 `_ising.csv` 文件。Q3/Q4 是分解子问题，需按元数据中的窗口或车辆顺序分批上传。
