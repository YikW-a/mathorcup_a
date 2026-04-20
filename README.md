# MathorCup A题 KaiwuSDK / 量子真机代码说明

## 1. 项目现状

本项目已按“四题独立 solver”的方式组织：

- `Q1`：单车 TSP，位置编码 QUBO，支持 `sa / cim / matrix`
- `Q2`：单车带时间窗惩罚，近似时间窗 QUBO，支持 `sa / cim / matrix`
- `Q3`：50 客户单车，采用“改进节约初解 + 滑动窗口 QUBO 局部优化”，支持
  - `sa`：完整两阶段求解
  - `matrix`：导出各窗口子问题 QUBO CSV 与 Ising CSV
  - `cim`：对子窗口逐个走真机入口
- `Q4`：多车容量约束，采用“分配-路径解耦”，支持
  - `sa`：容量约束分配 + 分车调用 `Q2/Q3`
  - `matrix`：导出各车辆/窗口子问题 QUBO CSV 与 Ising CSV
  - `cim`：对子车辆/子窗口逐个走真机入口

默认 `auto` 模式：

- `Q1/Q2/Q3/Q4` 都会执行 `SA + matrix`
- 如果追加 `--with-cim`，则在默认流程上再额外走一遍 `cim`

## 2. 项目结构

```text
A题/
├── README.md
├── run_mathorcup_kaiwu.py
├── sdk.txt
├── requirements.txt
├── 参考算例.xlsx
├── 2026年第十六届MathorCup数学应用挑战赛-A题.pdf
├── A题建模报告初稿.md
├── Q3_Q4_平台上传操作说明.md
├── 平台CSV生成路径与精度适配通用说明.md
├── 平台输出/
├── modules/
├── outputs/
│   ├── q1/
│   ├── q2/
│   ├── q3/
│   └── q4/
└── src/
    ├── config.py
    ├── data.py
    ├── evaluation.py
    ├── heuristics.py
    ├── io_utils.py
    ├── kaiwu_backend.py
    ├── precision_export.py
    ├── q1_tsp.py
    ├── q2_tsp.py
    ├── q3_tsp.py
    └── q4_vrp.py
```

## 3. 各模块职责

### 3.1 公共模块

- `src/data.py`
  - 读取 `参考算例.xlsx`
  - 返回节点属性、旅行时间矩阵、车辆容量

- `src/evaluation.py`
  - 路线后验评估
  - 计算开始服务时间、早到/晚到、时间窗惩罚、总运输时间

- `src/heuristics.py`
  - 改进节约算法
  - 容量约束分配启发式
  - 前缀时间与路线评估等共享启发式工具

- `src/kaiwu_backend.py`
  - 封装 KaiwuSDK 后端
  - `sa`：模拟退火
  - `cim`：真机入口，已接入 `CheckpointManager` 和 `PrecisionReducer`

- `src/io_utils.py`
  - 导出 `json / md`

- `src/precision_export.py`
  - 统一导出平台上传矩阵
  - 调用 Kaiwu 官方 QUBO 精度适配与位宽校验
  - 同时生成 `QUBO CSV` 与 `Ising CSV`

### 3.2 四题独立 solver

- `src/q1_tsp.py`
  - 问题一完整求解器
  - 含 QUBO 建模、显式矩阵构造、`sa/cim` 求解、`matrix` 导出

- `src/q2_tsp.py`
  - 问题二完整求解器
  - 含近似时间窗 QUBO、显式矩阵构造、`sa/cim` 求解、`matrix` 导出

- `src/q3_tsp.py`
  - 问题三完整求解器
  - 第一阶段：改进节约算法初解
  - 第二阶段：滑动窗口 QUBO 局部优化
  - 支持 `sa/cim`
  - 支持导出窗口级 `matrix`

- `src/q4_vrp.py`
  - 问题四完整求解器
  - 第一阶段：容量约束分配
  - 第二阶段：分车调用 `Q2/Q3`
  - 支持 `sa/cim`
  - 支持导出车辆/窗口级 `matrix`

## 4. 环境配置

推荐使用 `conda`：

```bash
conda create -n mathorcup_a python=3.10 -y
conda activate mathorcup_a
cd /Users/yijiawen/YJW/竞赛/mathorcup/A题
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install kaiwu-1.3.1-cp310-none-any.whl
```

运行前建议：

```bash
conda activate mathorcup_a
cd /Users/yijiawen/YJW/竞赛/mathorcup/A题
```

说明：`run_mathorcup_kaiwu.py` 会自动把项目内 `src/` 加入 Python 模块搜索路径，因此正常情况下不再需要手动设置 `PYTHONPATH`。如果出现 `ModuleNotFoundError: No module named 'kaiwu'`，说明当前 Python 环境未安装 KaiwuSDK，请先确认已经激活 `mathorcup_a` conda 环境。

真机认证信息放在：

- [sdk.txt](/Users/yijiawen/YJW/竞赛/mathorcup/A题/sdk.txt)

格式：

```text
user_id="你的用户ID", sdk_code="你的SDK授权码"
```

## 5. 统一入口

统一入口文件：

- [run_mathorcup_kaiwu.py](/Users/yijiawen/YJW/竞赛/mathorcup/A题/run_mathorcup_kaiwu.py)
- `Q3 / Q4` 平台上传顺序说明：
  [Q3_Q4_平台上传操作说明.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/Q3_Q4_平台上传操作说明.md)
- 四题通用平台 CSV 生成与精度适配说明：
  [平台CSV生成路径与精度适配通用说明.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台CSV生成路径与精度适配通用说明.md)

基础命令：

```bash
python run_mathorcup_kaiwu.py --question <q1|q2|q3|q4>
```

常用参数：

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `--question` | 题号 | 必填 |
| `--backend` | `auto / sa / cim / matrix` | `auto` |
| `--with-cim` | 在 `auto` 基础上追加真机入口 | 关闭 |
| `--output-dir` | 总输出目录 | `outputs` |
| `--subset-size` | Q1/Q2 客户数 | `15` |
| `--sa-runs` | 多次 SA 重启次数 | `20` |
| `--qubo-csv` | 自定义导出 CSV 文件名 | 空 |
| `--task-name` | 真机任务名前缀 | 空 |
| `--sample-number` | 真机采样数 | `10` |
| `--precision-bits` | 真机精度适配 | `8` |
| `--checkpoint-dir` | 真机检查点目录 | `./tmp` |

## 6. 新的输出目录规则

现在输出会按题目自动分到独立子目录：

- `outputs/q1/`
- `outputs/q2/`
- `outputs/q3/`
- `outputs/q4/`

例如：

- `outputs/q1/q1_sa_*.json`
- `outputs/q2/q2_matrix_export_*.json`
- `outputs/q3/q3_matrix_时间戳/...`
- `outputs/q4/q4_matrix_时间戳/...`

其中：

- `Q1/Q2` 的 `matrix` 是单个整体 QUBO/Ising 矩阵对
- `Q3` 的 `matrix` 是窗口子问题 QUBO/Ising 矩阵集合
- `Q4` 的 `matrix` 是分车后各子问题 QUBO/Ising 矩阵集合

## 7. 运行命令

### 7.1 问题一

默认：`SA + matrix`

```bash
python run_mathorcup_kaiwu.py --question q1
```

只跑 SA：

```bash
python run_mathorcup_kaiwu.py --question q1 --backend sa
```

只导出矩阵：

```bash
python run_mathorcup_kaiwu.py --question q1 --backend matrix --qubo-csv q1_platform_upload_int8.csv
```

说明：

- `Q1 matrix` 现在默认导出平台上传专用 `8bit` 矩阵。
- 导出的 CSV 为整数矩阵，默认系数范围控制在 `[-128,127]` 内，并额外通过 Kaiwu 官方 `check_qubo_matrix_bit_width` 位宽校验。
- 当前实现采用 `platform_penalty_calibration`：
  - SDK/论文模型默认惩罚仍为 `1000`
  - 平台 CSV 导出时使用 `customer_penalty = 16`
  - 平台 CSV 导出时使用 `position_penalty = 16`
  - 导出前使用 `kw.qubo.adjust_qubo_matrix_precision`
- `Q1 matrix` 会同时导出两份平台文件：
  - 选择平台矩阵类型 `QUBO` 时，上传 `q1_platform_upload_int8.csv`
  - 选择平台矩阵类型 `Ising` 时，上传 `q1_platform_upload_int8_ising.csv`
- `q1_matrix_export_*.json` 会同时记录：
  - `raw_coefficient_abs_max`
  - `raw_int8_feasible`
  - `coefficient_abs_max`
  - `int8_feasible`
  - `raw_ising_coefficient_abs_max`
  - `raw_ising_int8_feasible`
  - `ising_coefficient_abs_max`
  - `ising_int8_feasible`
  - `ising_precision`
  - `ising_multiplier`
  - `qubo_bit_width_feasible`

四题通用精度适配细节见：

- [平台CSV生成路径与精度适配通用说明.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台CSV生成路径与精度适配通用说明.md)

默认流程上追加真机：

```bash
python run_mathorcup_kaiwu.py --question q1 --with-cim --task-name mathorcup_a_q1_run1
```

只跑真机：

```bash
python run_mathorcup_kaiwu.py --question q1 --backend cim --task-name mathorcup_a_q1_run1
```

### 7.2 问题二

默认：`SA + matrix`

```bash
python run_mathorcup_kaiwu.py --question q2
```

只跑 SA：

```bash
python run_mathorcup_kaiwu.py --question q2 --backend sa
```

只导出矩阵：

```bash
python run_mathorcup_kaiwu.py --question q2 --backend matrix --qubo-csv q2_platform_upload_int8.csv
```

说明：

- `Q2 matrix` 会同时导出平台上传专用 `QUBO CSV` 与 `Ising CSV`。
- 选择平台矩阵类型 `QUBO` 时，上传 `q2_platform_upload_int8.csv`。
- 选择平台矩阵类型 `Ising` 时，上传 `q2_platform_upload_int8_ising.csv`。
- `q2_matrix_export_*.json` 会记录 `precision_adaption_method`、`int8_feasible`、`ising_int8_feasible`、`ising_precision`、`ising_multiplier`、`qubo_bit_width_feasible` 等字段。

默认流程上追加真机：

```bash
python run_mathorcup_kaiwu.py --question q2 --with-cim --task-name mathorcup_a_q2_run1
```

### 7.3 问题三

默认：`SA + matrix`

```bash
python run_mathorcup_kaiwu.py --question q3
```

说明：

- `SA` 会执行“改进节约初解 + 滑动窗口 QUBO 局部优化”
- `matrix` 会导出所有窗口子问题的 QUBO CSV 与 Ising CSV
- 平台上传顺序按 `window_index` 从小到大

只跑 SA：

```bash
python run_mathorcup_kaiwu.py --question q3 --backend sa
```

只导出窗口矩阵：

```bash
python run_mathorcup_kaiwu.py --question q3 --backend matrix
```

默认流程上追加真机：

```bash
python run_mathorcup_kaiwu.py --question q3 --with-cim --task-name mathorcup_a_q3_run1
```

只跑真机：

```bash
python run_mathorcup_kaiwu.py --question q3 --backend cim --task-name mathorcup_a_q3_run1
```

### 7.4 问题四

默认：`SA + matrix`

```bash
python run_mathorcup_kaiwu.py --question q4
```

说明：

- `SA` 会执行“容量约束分配 + 分车路径优化”
- `matrix` 会导出各车辆/各窗口子问题的 QUBO CSV 与 Ising CSV
- 平台上传顺序按 `vehicle_limit -> vehicle_id -> window_index`

只跑 SA：

```bash
python run_mathorcup_kaiwu.py --question q4 --backend sa
```

只导出分解子问题矩阵：

```bash
python run_mathorcup_kaiwu.py --question q4 --backend matrix
```

默认流程上追加真机：

```bash
python run_mathorcup_kaiwu.py --question q4 --with-cim --task-name mathorcup_a_q4_run1
```

只跑真机：

```bash
python run_mathorcup_kaiwu.py --question q4 --backend cim --task-name mathorcup_a_q4_run1
```

## 8. 各题输出内容

### Q1

- `q1_sa_*.json`
- `q1_matrix_export_*.json`
- `q1_platform_upload_int8.csv`：平台类型选 `QUBO` 时上传
- `q1_platform_upload_int8_ising.csv`：平台类型选 `Ising` 时上传
- `q1_result_*.md`
- 可选：`q1_cim_*.json`

`q1_matrix_export_*.json` 额外包含平台精度检查字段：

- `export_profile`
- `precision_adaption_method`
- `platform_penalties`
- `coefficient_min / coefficient_max / coefficient_abs_max`
- `int8_feasible`
- `ising_coefficient_min / ising_coefficient_max / ising_coefficient_abs_max`
- `ising_int8_feasible`
- `ising_precision / ising_multiplier`
- `qubo_bit_width_feasible`
- `raw_coefficient_min / raw_coefficient_max / raw_coefficient_abs_max`
- `raw_int8_feasible`
- `raw_ising_coefficient_min / raw_ising_coefficient_max / raw_ising_coefficient_abs_max`
- `raw_ising_int8_feasible`

`md` 只保留论文最终要写的核心结果：

- 选取节点
- 行驶路线
- 总运输时间

### Q2

- `q2_sa_*.json`
- `q2_matrix_export_*.json`
- `q2_platform_upload_int8.csv`：平台类型选 `QUBO` 时上传
- `q2_platform_upload_int8_ising.csv`：平台类型选 `Ising` 时上传
- `q2_result_*.md`
- 可选：`q2_cim_*.json`

`q2_matrix_export_*.json` 额外包含平台精度检查字段：

- `precision_adaption_method`
- `coefficient_min / coefficient_max / coefficient_abs_max`
- `int8_feasible`
- `ising_coefficient_min / ising_coefficient_max / ising_coefficient_abs_max`
- `ising_int8_feasible`
- `ising_precision / ising_multiplier`
- `qubo_bit_width_feasible`

`md` 主要包含：

- 选取节点
- 行驶路线
- 每个客户开始服务时间违反程度
- 总运输时间
- 总时间窗惩罚
- 综合目标值

### Q3

- `q3_sa_*.json`
- `q3_matrix_export_*.json`
- `q3_result_*.md`
- 可选：`q3_cim_*.json`
- `q3_matrix_时间戳/`：窗口子问题 QUBO/Ising CSV

`q3_matrix_export_*.json` 额外包含：

- `total_windows`
- `int8_feasible_windows`
- `max_abs_coefficient`
- `window_exports`
- `paper_ready.platform_checklist`
- `paper_ready.subproblem_table`
- 每个窗口的 `qubo_csv_path / ising_csv_path`
- 每个窗口的 `qubo_bit_width_feasible`

### Q4

- `q4_sa_*.json`
- `q4_matrix_export_*.json`
- `q4_result_*.md`
- 可选：`q4_cim_*.json`
- `q4_matrix_时间戳/`：分车/分窗口子问题 QUBO/Ising CSV

`q4_matrix_export_*.json` 额外包含：

- 不同 `vehicle_limit` 下的分车子问题导出信息
- 每个子问题的 `coefficient_abs_max`
- 每个子问题是否满足平台 `8bit INT` 范围和 Kaiwu 官方位宽检查
- 每个子问题的 `qubo_csv_path / ising_csv_path`
- 每个子问题的 `qubo_bit_width_feasible`
- `paper_ready.platform_checklist`
- `paper_ready.subproblem_table`

## 9. 当前验证状态与平台输出

本项目已经完成四题独立 solver、统一运行入口、SA 求解、QUBO/Ising 双 CSV 导出、平台 8bit 精度适配说明和 Q3/Q4 子问题上传说明。当前代码主路径是：

```text
默认运行 = SA 多轮取优 + matrix 导出
可选 --with-cim = 额外追加 SDK 真机入口
平台网页上传 = 使用 matrix 导出的 QUBO/Ising CSV
```

当前工作区中已经保留的平台输出解码进展如下：

| 题号 | 平台输出状态 | 解码文件 | 结论摘要 |
|---|---|---|---|
| Q1 | 已有 QUBO 与 Ising 平台日志 | [q1_平台输出解码结果.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台输出/q1/q1_平台输出解码结果.md)、[q1_Ising平台输出解码结果.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台输出/q1/q1_Ising平台输出解码结果.md) | QUBO 平台路线运输时间为 44，Ising 平台路线运输时间为 40；数学精确最优为 29 |
| Q2 | 已有平台日志 | [q2_平台输出解码结果.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台输出/q2/q2_平台输出解码结果.md) | 平台样本未严格满足全部一一分配约束，建议用本地 SA 可行结果作为论文主结果 |
| Q3 | 已有 8 个窗口平台日志 | [q3_平台输出解码结果.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台输出/q3/q3_平台输出解码结果.md) | 8 个窗口中 6 个有严格可行样本；窗口 2、3 需重跑或用 SA/原窗口兜底 |
| Q4 | 已有 K=5 到 K=10 平台日志并完成解码 | [q4_平台输出解码结果.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台输出/q4/q4_平台输出解码结果.md) | K=10 方案总运输时间 163，时间窗惩罚 3960，车辆惩罚 50，总目标 4173；全部车辆子问题可行 |

当前代表性本地输出如下：

| 题号 | 代表性输出 | 主要指标 |
|---|---|---|
| Q1 | [outputs/q1/q1_sa_20260419_155738.json](/Users/yijiawen/YJW/竞赛/mathorcup/A题/outputs/q1/q1_sa_20260419_155738.json) | SA 可行路线运输时间 46 |
| Q2 | [outputs/q2/q2_sa_20260419_160236.json](/Users/yijiawen/YJW/竞赛/mathorcup/A题/outputs/q2/q2_sa_20260419_160236.json) | 运输时间 48，时间窗惩罚 248750，总目标 248798 |
| Q3 | [outputs/q3/q3_sa_20260419_163423.json](/Users/yijiawen/YJW/竞赛/mathorcup/A题/outputs/q3/q3_sa_20260419_163423.json) | 运输时间 96，时间窗惩罚 9484370，总目标 9484466 |
| Q4 | [平台输出/q4/q4_平台输出解码结果.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台输出/q4/q4_平台输出解码结果.md) | 平台解码推荐 K=10，10 辆车，总运输时间 163，时间窗惩罚 3960，总目标 4173 |

平台位宽与精度适配状态：

- `Q1/Q2`：整体 QUBO CSV 与 Ising CSV 均已生成，元数据中记录 `qubo_bit_width_feasible`、`ising_int8_feasible` 等字段。
- `Q3`：8 个窗口子问题全部生成 QUBO/Ising CSV，并通过当前导出链路的 8bit 适配检查。
- `Q4`：45 个分解子问题已生成 QUBO/Ising CSV，并已回收 K=5 到 K=10 的平台日志；日志文件统一命名为 `task4_1_kXX_YY.log`。

## 10. 关键项目原则

后续接手时请特别注意以下原则。

- 不要修改 [modules](/Users/yijiawen/YJW/竞赛/mathorcup/A题/modules) 目录下的建模文档。用户已明确要求：`modules/*.md` 是目标模型与标准答案，代码和论文只能向它对齐，不要反向改它。
- 保持“四题独立 solver + 公共工具模块”的结构，不要退回到 `q234_framework` 或占位式框架。
- `Q1/Q2` 是整体 QUBO/Ising 矩阵；`Q3/Q4` 是分解子问题矩阵。平台上传时，`Q3/Q4` 不是整题一次上传一个大矩阵。
- 一个平台任务只能选择一种矩阵类型。选 `QUBO` 就只上传普通 `.csv`；选 `Ising` 就只上传 `_ising.csv`。
- `SA` 轮次由 `--sa-runs` 控制，默认 20；SA 多轮取优只影响本地求解结果，不影响导出的 CSV 矩阵。
- 平台返回的 `Hamiltonian` 或 `quboValue` 不能直接当作题目目标值。题目目标值必须先解码路线，再按原始旅行时间和时间窗惩罚重新计算。

## 11. 已知问题与下一步建议

### 11.1 已知问题

- `Q1` 的 QUBO 模型与公式对齐，但默认 bit-flip 型 SA 对位置编码排列问题不够友好，常明显劣于数学精确最优值 `29`。
- `Q2` 当前代码采用与建模文档一致的“位置期望时刻近似惩罚”实现，求解后再用真实递推时刻做后验评估；平台返回样本可能出现一一分配约束不满足，需要筛选或重跑。
- `Q3` 的平台输出已经能解码窗口结果，但窗口 2、3 本次没有严格可行样本，且重叠窗口不能简单拼接，必须使用“可行性检查 + 改进接受准则”回填。
- `Q4` 已完成 K=5 到 K=10 的车辆子问题平台解码；当前推荐 K=10 方案，所有客户覆盖一次，所有车辆载重不超过 60。
- `cim` 入口代码已接好，但未把所有 Q3/Q4 子问题做完整 SDK 真机实测。

### 11.2 建议继续推进顺序

1. 对 `Q3` 的窗口 2、3 重新提交平台任务，或在论文中明确使用 SA/原窗口顺序作为不可行窗口兜底。
2. 把 Q4 平台解码结果补入论文实验章节，重点展示 K=5 到 K=10 的车辆数敏感性表和 K=10 的车辆路线表。
3. 若时间允许，增加 Q1 的经典精确解对照和 SA 参数敏感性分析，解释为什么 SA/平台近似解与精确最优存在差距。
4. 最后统一生成论文图表，包括路线表、时间窗违约表、车辆数敏感性曲线和平台哈密顿量轨迹截图。

## 12. 文档入口

| 文档 | 用途 |
|---|---|
| [A题建模报告初稿.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/A题建模报告初稿.md) | 当前论文主稿 |
| [Q3_Q4_平台上传操作说明.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/Q3_Q4_平台上传操作说明.md) | Q3/Q4 平台上传顺序、20 文件限制和分批规则 |
| [平台CSV生成路径与精度适配通用说明.md](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台CSV生成路径与精度适配通用说明.md) | QUBO/Ising 双 CSV、8bit 精度适配和官方函数依据 |
| [平台输出/q1](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台输出/q1) | Q1 平台日志与解码结果 |
| [平台输出/q2](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台输出/q2) | Q2 平台日志与解码结果 |
| [平台输出/q3](/Users/yijiawen/YJW/竞赛/mathorcup/A题/平台输出/q3) | Q3 平台窗口日志与解码结果 |
