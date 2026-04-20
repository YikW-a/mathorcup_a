# 平台 CSV 生成路径与精度适配通用说明

## 1. 文档目的

本文档说明 MathorCup A 题四个问题中，平台上传 CSV 的生成路径、Kaiwu SDK 官方文档依据、QUBO 到 Ising 的转换处理、8bit 精度适配方法，以及当前代码与 `modules/` 建模文档的一致性核对结论。

当前实现涉及文件：

- `src/q1_tsp.py`
- `src/q2_tsp.py`
- `src/q3_tsp.py`
- `src/q4_vrp.py`
- `src/precision_export.py`
- `run_mathorcup_kaiwu.py`

当前平台 CSV 输出目录：

- `outputs/q1`
- `outputs/q2`
- `outputs/q3`
- `outputs/q4`

## 2. 官方文档依据

### 2.1 Kaiwu SDK 官方文档首页

文档地址：

https://kaiwu-sdk-docs.qboson.com/zh/latest/

使用目的：

- 确认 Kaiwu SDK 官方文档入口；
- 从首页进入入门指南、进阶知识、常见问题与模块手册；
- 保证平台 CSV 生成逻辑不是经验猜测，而是按 SDK 文档提供的工具函数实现。

### 2.2 参数精度

文档地址：

https://kaiwu-sdk-docs.qboson.com/zh/latest/source/advanced/precision.html

使用目的：

- 确认 CIM 真机只支持有限精度的矩阵参数；
- 理解 `8bit INT [-128,127]` 不只是检查 CSV 最大值和最小值；
- 理解 QUBO 上传到平台后，仍需要关注 QUBO 转 Ising 后的精度；
- 确认 SDK 提供了直接截断、动态范围压缩、变量拆分、`PrecisionReducer` 等精度适配思路。

本项目当前 CSV 导出主要采用 `kaiwu.qubo` 与 `kaiwu.ising` 模块中的官方精度适配函数。

### 2.3 自动确定惩罚系数

文档地址：

https://kaiwu-sdk-docs.qboson.com/zh/latest/source/advanced/auto_penalty.html

使用目的：

- 理解惩罚系数过大或过小的影响；
- 惩罚过小会导致约束不满足；
- 惩罚过大会导致目标函数被惩罚项淹没，也会导致真机精度适配困难；
- 为后续用 `kw.core.get_min_penalty(obj, cons)` 自动估计惩罚系数提供依据。

当前代码中：

- SA/CIM 求解路径默认使用 `kw.core.get_min_penalty(obj, cons)` 自动估计一热约束惩罚系数；
- 平台 CSV 导出路径也优先使用 `get_min_penalty` 估计原始 QUBO 惩罚系数；
- CSV 导出随后继续调用官方精度适配函数，将 QUBO/Ising 矩阵压到平台可接受位宽；
- 若自动惩罚系数下的矩阵无法适配平台，则回退到原“手动经验规则 + 数据驱动放大”方案。

### 2.4 kaiwu.qubo 模块手册

文档地址：

https://kaiwu-sdk-docs.qboson.com/zh/latest/source/modules/kaiwu.qubo.html

当前实际使用函数：

```python
kw.qubo.adjust_qubo_matrix_precision(...)
kw.qubo.check_qubo_matrix_bit_width(...)
```

作用：

- `adjust_qubo_matrix_precision`：按 Kaiwu 官方逻辑对 QUBO 矩阵做精度适配；
- `check_qubo_matrix_bit_width`：按 Kaiwu 官方逻辑判断 QUBO 矩阵是否满足 CIM 位宽要求。

其中 `check_qubo_matrix_bit_width` 是当前最关键的校验函数。它比手动检查 `min/max` 更严格，因为它会考虑 QUBO 转 Ising 后的位宽、缩放倍数和小数间隔。

### 2.5 kaiwu.ising 模块手册

文档地址：

https://kaiwu-sdk-docs.qboson.com/zh/latest/source/modules/kaiwu.ising.html

当前实际使用函数：

```python
kw.ising.adjust_ising_matrix_precision(...)
kw.ising.calculate_ising_matrix_bit_width(...)
```

作用：

- `adjust_ising_matrix_precision`：对 Ising 矩阵做官方精度适配；
- `calculate_ising_matrix_bit_width`：计算 Ising 矩阵所需位宽、放大倍数等精度指标。

### 2.6 QUBO 转 Ising

当前实际使用函数：

```python
kw.conversion.qubo_matrix_to_ising_matrix(...)
```

使用目的：

- 将平台版 QUBO 矩阵转换为 Ising 矩阵；
- 校验 QUBO 转 Ising 后是否仍满足 8bit 位宽；
- 额外导出平台可选 `Ising` 类型上传的 CSV。

## 3. QUBO 转 Ising 是否按官方步骤执行

当前项目没有手写 QUBO 到 Ising 的代数转换，而是直接调用 Kaiwu SDK 官方转换函数：

```python
ising_matrix, _ = kw.conversion.qubo_matrix_to_ising_matrix(qubo_matrix)
```

这符合官方文档和 SDK 模块手册的使用路径。

### 3.1 “QUBO 转 Ising 时增加一个变量”的解释是否用到

用到了。

在 Kaiwu SDK 的转换结果中，QUBO 的 `n x n` 矩阵会转换成一个维度更大的 Ising 矩阵。例如：

- Q1/Q2 QUBO：`225 x 225`
- Q1/Q2 Ising：`226 x 226`

多出的这一维来自 SDK 对 Ising 表达中偏置、局部场或常数结构的矩阵化处理。当前代码不手动删减这一行或这一列，而是完整保留 SDK 返回的 Ising 矩阵并导出：

```python
ising_matrix, _ = kw.conversion.qubo_matrix_to_ising_matrix(export_matrix)
ising_matrix = kw.ising.adjust_ising_matrix_precision(ising_matrix).astype(int)
```

因此，平台选择矩阵类型为 `Ising` 时，应上传完整的 `226 x 226` 或对应子问题的 `n^2+1` 维矩阵，不应手动裁剪。

## 4. 当前降精度采用的方法

当前平台 CSV 导出采用的是官方文档中“矩阵精度适配”的路线，工程上对应以下函数组合：

```python
kw.qubo.adjust_qubo_matrix_precision(...)
kw.qubo.check_qubo_matrix_bit_width(...)
kw.ising.adjust_ising_matrix_precision(...)
kw.ising.calculate_ising_matrix_bit_width(...)
```

具体步骤为：

1. 构造原始 QUBO 矩阵；
2. 调用 `kw.qubo.adjust_qubo_matrix_precision` 得到平台版 QUBO；
3. 调用 `kw.qubo.check_qubo_matrix_bit_width` 验证平台版 QUBO 是否满足官方位宽要求；
4. 调用 `kw.conversion.qubo_matrix_to_ising_matrix` 转换为 Ising；
5. 调用 `kw.ising.adjust_ising_matrix_precision` 得到平台版 Ising；
6. 调用 `kw.ising.calculate_ising_matrix_bit_width` 记录 Ising 位宽指标；
7. 分别导出 QUBO CSV 与 Ising CSV。

这些逻辑集中在：

```text
src/precision_export.py
```

其中核心函数为：

```python
export_platform_matrix_pair(...)
adapt_qubo_for_platform_int8(...)
qubo_to_ising_precision_stats(...)
```

## 5. 为什么不能只看 CSV 最大最小值

平台报“数据精度超过 8bit-INT 空间 `[-128,127]`”时，表面上像是最大最小值超界，但实际还包括位宽和小数精度问题。

例如早期 Q1 平台版 QUBO 的范围已经是：

```text
[-32, 32]
```

但 QUBO 转 Ising 后可能出现 `0.125`、`0.25`、`0.5` 等小数间隔。若平台为了整数化这些小数需要放大矩阵，则放大后的系数可能再次超过 `127`。

因此，正确判断标准是：

```python
kw.qubo.check_qubo_matrix_bit_width(qubo_matrix)
kw.ising.calculate_ising_matrix_bit_width(ising_matrix)
```

而不是只检查：

```python
matrix.min() >= -128 and matrix.max() <= 127
```

## 6. 四个问题与 modules 建模文档的一致性核对

### 6.1 问题一

文档目标：

- 前 15 个客户；
- 单车 TSP；
- 不考虑时间窗与容量；
- 位置变量 `x_{i,p}`；
- 目标为配送中心出发、客户间转移、返回配送中心；
- 约束为每个位置一个客户、每个客户出现一次；
- QUBO 为 `H = H_cost + H_1 + H_2`。

代码核对：

- `src/q1_tsp.py` 使用 `x[row, pos]`，变量数为 `15^2 = 225`；
- `build_q1_tsp_model` 与 `build_q1_qubo_matrix` 均包含出发段、中间段、返回段；
- `customer_once` 与 `position_once` 对应文档中的 `H_2` 与 `H_1`；
- CSV 导出使用同一 QUBO 结构，只是在平台版中额外做精度适配。

结论：

```text
Q1 与 modules/问题一_模型建立与求解.md 对齐。
```

### 6.2 问题二

文档目标：

- 前 15 个客户；
- 单车；
- 不考虑容量；
- 引入时间窗软惩罚；
- 为控制变量规模，采用基于位置期望开始服务时间 `tau_p` 的近似线性时间窗惩罚；
- QUBO 为 `H = H_cost + H_1 + H_2 + H_TW`；
- 求解后再用真实路径精确计算开始服务时间与时间窗惩罚。

代码核对：

- `src/q2_tsp.py` 使用与 Q1 相同的 `x[row, pos]`；
- `compute_q2_position_expectation_times` 对应文档中的 `tau_p = c0_mean + (p-1)(c_mean + 2)`；
- `compute_q2_position_penalty_matrix` 对应文档中的 `w_{i,p}`；
- `build_q2_tsp_model` 将 `w_{i,p} x_{i,p}` 加入目标函数；
- `solve_q2_tsp` 求解后调用 `evaluate_single_route` 精确计算实际开始服务时间与时间窗惩罚。

结论：

```text
Q2 与 modules/问题二_模型建立与求解.md 对齐。
```

需要说明：

```text
当前 Q2 不是 exact quadratization 时间递推模型，而是 modules 文档中已经改写后的“位置期望时间近似惩罚模型”。
```

### 6.3 问题三

文档目标：

- 50 个客户；
- 单车；
- 带时间窗惩罚；
- 直接全量 QUBO 变量数 `50^2 = 2500`，超过 550 比特；
- 采用“经典启发式初始路径 + 滑动窗口 QUBO 局部优化”；
- 窗口大小 `w = 15`，步长 `s = 5`；
- 每个窗口固定前后锚点，只优化窗口内部顺序；
- 窗口时间窗惩罚使用带前缀时间 `T_prev` 的位置近似。

代码核对：

- `src/q3_tsp.py` 中 `Q3Config(window_size=15, step_size=5)` 与文档一致；
- `build_modified_savings_single_route` 用于经典启发式初始路径；
- `generate_window_ranges` 生成重叠滑动窗口；
- `build_q3_window_model` 与 `build_q3_window_qubo_matrix` 固定 `anchor_prev` 与 `anchor_next`；
- `compute_q3_window_penalty_matrix` 使用 `t_prev` 与窗口平均运输时间估计位置开始服务时间；
- `optimize_q3_route_with_windows` 按窗口迭代，若综合目标改进则接受。

结论：

```text
Q3 与 modules/问题三_模型建立与求解.md 对齐。
```

### 6.4 问题四

文档目标分为两层：

1. 理论完整模型：
   - 三下标变量 `x_{i,p}^{(k)}`；
   - 车辆使用变量 `z_k`；
   - 容量约束、车辆启用惩罚、全局客户分配约束；
   - 该模型变量规模过大，直接整体 QUBO 不可行。
2. 实际分解策略：
   - 第一阶段用带容量约束的经典启发式分配客户；
   - 第二阶段对每辆车独立做路径 QUBO；
   - 小车辆子问题使用 Q2；
   - 大车辆子问题使用 Q3 滑动窗口；
   - 做车辆数敏感性分析。

代码核对：

- `src/q4_vrp.py` 没有构造全局三下标 `x_{i,p}^{(k)}` QUBO；
- `build_capacity_savings_routes` 与 `adjust_routes_to_target_k` 对应容量约束下的客户-车辆分配；
- `minimal_vehicle_count` 用于确定容量下界；
- `optimize_single_vehicle_route` 对 `|N_k| <= 15` 的车辆调用 Q2，对更大的车辆调用 Q3；
- `solve_q4_vrp` 对不同 `vehicle_limit` 做敏感性分析；
- `export_q4_subproblem_matrices` 导出的是分解后的 Q2/Q3 子问题 CSV，不是全局三下标大矩阵。

结论：

```text
Q4 与 modules/问题四_模型建立与求解.md 的 8.3 分解求解策略对齐。
Q4 未实现 8.1/8.2 中不可行的整体三下标大 QUBO。
```

这是符合文档逻辑的，因为文档本身已经说明整体 QUBO 在 550 比特限制下不可直接求解。

## 7. 四个问题的 CSV 生成路径

### 7.1 Q1

生成内容：

- 单个 QUBO CSV；
- 单个 Ising CSV；
- 单个矩阵元数据 JSON。

输出示例：

```text
outputs/q1/q1_platform_upload_int8.csv
outputs/q1/q1_platform_upload_int8_ising.csv
outputs/q1/q1_matrix_export_*.json
```

QUBO 维度：

```text
225 x 225
```

Ising 维度：

```text
226 x 226
```

### 7.2 Q2

生成内容：

- 单个 QUBO CSV；
- 单个 Ising CSV；
- 单个矩阵元数据 JSON。

输出示例：

```text
outputs/q2/q2_platform_upload_int8.csv
outputs/q2/q2_platform_upload_int8_ising.csv
outputs/q2/q2_matrix_export_*.json
```

QUBO 维度：

```text
225 x 225
```

Ising 维度：

```text
226 x 226
```

### 7.3 Q3

生成内容：

- 多个滑动窗口子问题 QUBO CSV；
- 每个窗口对应一个 Ising CSV；
- 一个总元数据 JSON。

输出示例：

```text
outputs/q3/q3_matrix_*/q3_window_01.csv
outputs/q3/q3_matrix_*/q3_window_01_ising.csv
outputs/q3/q3_matrix_export_*.json
```

上传顺序：

```text
按 window_index 从小到大上传。
```

最新烟测结果：

```text
total_windows = 8
qubo_bit_width_feasible_windows = 8
```

### 7.4 Q4

生成内容：

- 按车辆数 `K` 分类；
- 按车辆编号分类；
- 每辆车若是小规模问题，导出 Q2 子问题 QUBO/Ising；
- 每辆车若是大规模问题，导出 Q3 滑动窗口 QUBO/Ising；
- 一个总元数据 JSON。

输出示例：

```text
outputs/q4/q4_matrix_*/K_05/vehicle_01/q4_vehicle_01_q2.csv
outputs/q4/q4_matrix_*/K_05/vehicle_01/q4_vehicle_01_q2_ising.csv
outputs/q4/q4_matrix_export_*.json
```

上传顺序：

```text
vehicle_limit -> vehicle_id -> window_index
```

最新烟测结果：

```text
total_subproblems = 45
qubo_bit_width_feasible_subproblems = 45
```

## 8. 四个问题的运行命令

以下命令默认同时执行：

- SA 求解；
- QUBO CSV 导出；
- Ising CSV 导出；
- JSON 元数据导出；
- 论文友好 Markdown 结果导出。

### 8.1 Q1

```bash
python run_mathorcup_kaiwu.py --question q1 --backend auto --qubo-csv q1_platform_upload_int8.csv
```

快速烟测：

```bash
python run_mathorcup_kaiwu.py --question q1 --backend auto --sa-runs 1 --qubo-csv q1_platform_upload_int8.csv
```

### 8.2 Q2

```bash
python run_mathorcup_kaiwu.py --question q2 --backend auto --qubo-csv q2_platform_upload_int8.csv
```

快速烟测：

```bash
python run_mathorcup_kaiwu.py --question q2 --backend auto --sa-runs 1 --qubo-csv q2_platform_upload_int8.csv
```

### 8.3 Q3

```bash
python run_mathorcup_kaiwu.py --question q3 --backend auto
```

快速烟测：

```bash
python run_mathorcup_kaiwu.py --question q3 --backend auto --sa-runs 1
```

### 8.4 Q4

```bash
python run_mathorcup_kaiwu.py --question q4 --backend auto
```

快速烟测：

```bash
python run_mathorcup_kaiwu.py --question q4 --backend auto --sa-runs 1
```

### 8.5 Conda 环境运行方式

若使用 conda 环境：

```bash
conda activate mathorcup_a
python run_mathorcup_kaiwu.py --question q1 --backend auto --qubo-csv q1_platform_upload_int8.csv
python run_mathorcup_kaiwu.py --question q2 --backend auto --qubo-csv q2_platform_upload_int8.csv
python run_mathorcup_kaiwu.py --question q3 --backend auto
python run_mathorcup_kaiwu.py --question q4 --backend auto
```

若需要显式指定 `PYTHONPATH`：

```bash
PYTHONPATH=src python run_mathorcup_kaiwu.py --question q1 --backend auto --qubo-csv q1_platform_upload_int8.csv
PYTHONPATH=src python run_mathorcup_kaiwu.py --question q2 --backend auto --qubo-csv q2_platform_upload_int8.csv
PYTHONPATH=src python run_mathorcup_kaiwu.py --question q3 --backend auto
PYTHONPATH=src python run_mathorcup_kaiwu.py --question q4 --backend auto
```

## 9. 当前已完成的烟测结果

本轮使用 `--sa-runs 1` 完成四题烟测。

### 9.1 Q1

```text
matrix metadata: outputs/q1/q1_matrix_export_20260419_151000.json
QUBO CSV: outputs/q1/q1_platform_upload_int8.csv
Ising CSV: outputs/q1/q1_platform_upload_int8_ising.csv
QUBO range: [-32, 32]
Ising range: [-127, 0]
qubo_bit_width_feasible: True
SA result: outputs/q1/q1_sa_20260419_151000.json
```

### 9.2 Q2

```text
matrix metadata: outputs/q2/q2_matrix_export_20260419_150639.json
QUBO CSV: outputs/q2/q2_platform_upload_int8.csv
Ising CSV: outputs/q2/q2_platform_upload_int8_ising.csv
QUBO range: [-52, 40]
Ising range: [-127, 0]
qubo_bit_width_feasible: True
SA result: outputs/q2/q2_sa_20260419_150639.json
```

### 9.3 Q3

```text
matrix metadata: outputs/q3/q3_matrix_export_20260419_150650.json
matrix directory: outputs/q3/q3_matrix_20260419_150650
window_count: 8
qubo_bit_width_feasible_windows: 8
SA result: outputs/q3/q3_sa_20260419_150650.json
```

### 9.4 Q4

```text
matrix metadata: outputs/q4/q4_matrix_export_20260419_150727.json
matrix directory: outputs/q4/q4_matrix_20260419_150727
subproblem_count: 45
qubo_bit_width_feasible_subproblems: 45
SA result: outputs/q4/q4_sa_20260419_150727.json
```

## 10. 平台上传建议

平台若选择矩阵类型为 `QUBO`：

```text
上传 *_int8.csv 或子问题中的非 _ising.csv 文件。
```

平台若选择矩阵类型为 `Ising`：

```text
上传 *_ising.csv 文件。
```

Q1/Q2 是单个矩阵，可直接上传。Q3/Q4 是分解子问题，需要按元数据 JSON 中的顺序逐个上传。

## 11. 最终结论

当前四题的平台 CSV 生成路径已经统一为：

```text
构建与 modules 对齐的 QUBO 或分解子 QUBO
-> 调用 Kaiwu 官方 QUBO 精度适配
-> 调用 Kaiwu 官方 QUBO 位宽校验
-> QUBO 转 Ising
-> 调用 Kaiwu 官方 Ising 精度适配
-> 同时导出 QUBO CSV 与 Ising CSV
-> 写入 JSON 元数据和论文友好 Markdown 结果
```

需要特别注意：

- QUBO 转 Ising 后维度会增加一维，这是 SDK 转换结果的一部分；
- 降精度使用的是 Kaiwu 官方矩阵精度适配函数，不是手写裁剪；
- 自动确定惩罚系数章节对惩罚参数选择有指导意义，但当前 CSV 生成主要依赖矩阵精度适配函数；
- Q4 对齐的是文档中的分解求解策略，不是不可行的全局三下标大 QUBO。
