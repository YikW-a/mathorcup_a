# MathorCup A题 KaiwuSDK / 量子真机项目说明

本项目用于 2026 年第十六届 MathorCup 数学应用挑战赛 A 题，目标是将智慧物流路径规划问题建模为 QUBO，并通过 KaiwuSDK、本地模拟退火、平台 QUBO/Ising CSV 上传和量子真机结果解码完成四个问题的求解闭环。

当前状态：

- 四个问题均已拆成独立 solver：`src/q1_tsp.py`、`src/q2_tsp.py`、`src/q3_tsp.py`、`src/q4_vrp.py`。
- 默认运行会同时执行 `SA 多轮取优 + QUBO/Ising CSV 导出`。
- 可选 `--with-cim` 走 KaiwuSDK 直连 CIM 真机入口。
- Q3/Q4 因规模超过 550 量子比特限制，采用窗口/车辆子问题分解上传。
- 论文主稿已更新为 [A题建模报告完整版.md](A题建模报告完整版.md)，四问建模章节已按 `modules/` 中的模型建立与求解内容替换，并补入最新平台重跑结果。

## 1. 项目结构

```text
A题/
├── README.md
├── A题建模报告完整版.md
├── requirements.txt
├── run_mathorcup_kaiwu.py
├── sdk.txt
├── 参考算例.xlsx
├── 2026年第十六届MathorCup数学应用挑战赛-A题.pdf
├── docs/
│   ├── KaiwuSDK与量子真机核心代码片段.md
│   ├── Kaiwu自动惩罚系数方法对照说明.md
│   ├── Q3_Q4_平台上传操作说明.md
│   ├── 平台CSV生成路径与精度适配通用说明.md
│   └── 惩罚系数确定说明.md
├── modules/
│   ├── 问题一_模型建立与求解.md
│   ├── 问题二_模型建立与求解.md
│   ├── 问题三_模型建立与求解.md
│   └── 问题四_模型建立与求解.md
├── outputs/
│   ├── q1/
│   ├── q2/
│   ├── q3/
│   └── q4/
├── 平台输出/
├── 平台输出（修改后）/
├── scripts/
│   └── benchmark_sa_runtime.py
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

说明：

- 根目录文档类文件只保留 `README.md` 和论文主稿 `A题建模报告完整版.md`。
- 过程说明、平台上传说明、精度适配说明和核心代码片段均放入 `docs/`。
- `modules/` 是四题建模目标文档，只读取、不修改。
- `sdk.txt` 是 KaiwuSDK 真机认证信息，不应提交到公开仓库。

## 2. 环境配置

推荐使用 Python 3.10 的 conda 环境：

```bash
conda create -n mathorcup_a python=3.10 -y
conda activate mathorcup_a
cd /Users/yijiawen/YJW/竞赛/mathorcup/A题
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install kaiwu-1.3.1-cp310-none-any.whl
```

如果你已经安装好 KaiwuSDK，只需确认当前环境能正常 `import kaiwu`。

真机认证文件：

```text
sdk.txt
```

格式：

```text
user_id="你的用户ID", sdk_code="你的SDK授权码"
```

## 3. 统一运行入口

统一入口为：

```bash
python run_mathorcup_kaiwu.py --question <q1|q2|q3|q4>
```

常用参数：

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--question` | 题号，取 `q1/q2/q3/q4` | 必填 |
| `--backend` | 运行后端，取 `auto/sa/cim/matrix` | `auto` |
| `--with-cim` | 在默认 `auto` 基础上追加 SDK 真机入口 | 关闭 |
| `--output-dir` | 输出目录 | `outputs` |
| `--subset-size` | Q1/Q2 客户数 | `15` |
| `--sa-runs` | SA 多轮重启次数 | `20` |
| `--qubo-csv` | Q1/Q2 自定义导出 CSV 文件名 | 空 |
| `--task-name` | 真机任务名前缀 | 自动生成 |
| `--sample-number` | 真机采样数 | `10` |
| `--precision-bits` | 真机精度适配位数 | `8` |
| `--checkpoint-dir` | 真机检查点目录 | `./tmp` |

`auto` 模式会执行：

```text
SA 多轮取优 -> 生成论文友好结果 -> 导出 QUBO CSV -> 导出 Ising CSV -> 写入元数据 JSON/MD
```

追加 `--with-cim` 后，会额外通过 KaiwuSDK 的 `CIMOptimizer + PrecisionReducer` 调用真机入口。

## 4. 四题运行命令

默认同时运行 SA 并生成平台上传矩阵：

```bash
python run_mathorcup_kaiwu.py --question q1
python run_mathorcup_kaiwu.py --question q2
python run_mathorcup_kaiwu.py --question q3
python run_mathorcup_kaiwu.py --question q4
```

只跑本地 SA：

```bash
python run_mathorcup_kaiwu.py --question q1 --backend sa --sa-runs 50
python run_mathorcup_kaiwu.py --question q2 --backend sa --sa-runs 50
python run_mathorcup_kaiwu.py --question q3 --backend sa --sa-runs 50
python run_mathorcup_kaiwu.py --question q4 --backend sa --sa-runs 50
```

只导出平台上传矩阵：

```bash
python run_mathorcup_kaiwu.py --question q1 --backend matrix --qubo-csv q1_platform_upload_int8.csv
python run_mathorcup_kaiwu.py --question q2 --backend matrix --qubo-csv q2_platform_upload_int8.csv
python run_mathorcup_kaiwu.py --question q3 --backend matrix
python run_mathorcup_kaiwu.py --question q4 --backend matrix
```

追加 SDK 真机入口：

```bash
python run_mathorcup_kaiwu.py --question q1 --with-cim --task-name mathorcup_a_q1
python run_mathorcup_kaiwu.py --question q2 --with-cim --task-name mathorcup_a_q2
python run_mathorcup_kaiwu.py --question q3 --with-cim --task-name mathorcup_a_q3
python run_mathorcup_kaiwu.py --question q4 --with-cim --task-name mathorcup_a_q4
```

单独运行真机入口：

```bash
python run_mathorcup_kaiwu.py --question q1 --backend cim --task-name mathorcup_a_q1
python run_mathorcup_kaiwu.py --question q2 --backend cim --task-name mathorcup_a_q2
python run_mathorcup_kaiwu.py --question q3 --backend cim --task-name mathorcup_a_q3
python run_mathorcup_kaiwu.py --question q4 --backend cim --task-name mathorcup_a_q4
```

## 5. 输出目录与字段

输出会按题号分目录保存：

```text
outputs/q1/
outputs/q2/
outputs/q3/
outputs/q4/
```

常见输出文件：

| 文件 | 含义 |
|---|---|
| `q*_sa_*.json` | SA 多轮取优后的原始结构化结果 |
| `q*_result_*.md` | 论文友好版结果摘要 |
| `q*_matrix_export_*.json` | 平台上传矩阵元数据 |
| `*.csv` | 平台选择 `QUBO` 时上传 |
| `*_ising.csv` | 平台选择 `Ising` 时上传 |

统一结果字段：

| 字段 | 含义 |
|---|---|
| `route` | 单车路线或多车路线集合 |
| `start_time` | 客户开始服务时刻 |
| `early_violation` | 早到量 |
| `late_violation` | 迟到量 |
| `travel_time` | 总运输时间 |
| `time_window_penalty` | 时间窗惩罚 |
| `vehicle_count` | 使用车辆数 |
| `total_objective` | 综合目标值 |

## 6. 平台上传说明

平台一次任务只能选择一种矩阵类型：

- 选择 `QUBO`：上传普通 `.csv`。
- 选择 `Ising`：上传 `_ising.csv`。

Q1/Q2 是整体矩阵：

```text
outputs/q1/q1_matrix_*.csv
outputs/q1/q1_matrix_*_ising.csv
outputs/q2/q2_matrix_*.csv
outputs/q2/q2_matrix_*_ising.csv
```

Q3 是 8 个滑动窗口子问题，按窗口编号上传：

```text
outputs/q3/q3_matrix_*/q3_window_01.csv
outputs/q3/q3_matrix_*/q3_window_02.csv
...
outputs/q3/q3_matrix_*/q3_window_08.csv
```

Q4 是 `K=5` 到 `K=10` 的车辆子问题。平台每次最多上传 20 个 CSV，因此按 `K` 分批上传最清晰：

```text
outputs/q4/q4_matrix_*/K_05/vehicle_01/...
outputs/q4/q4_matrix_*/K_06/vehicle_01/...
...
outputs/q4/q4_matrix_*/K_10/vehicle_10/...
```

更多细节见：

- [docs/Q3_Q4_平台上传操作说明.md](docs/Q3_Q4_平台上传操作说明.md)
- [docs/平台CSV生成路径与精度适配通用说明.md](docs/平台CSV生成路径与精度适配通用说明.md)

## 7. 精度适配与惩罚系数

当前 CSV 导出路径遵循 KaiwuSDK 官方工具链：

```text
构建 QUBO -> 自动估算或兜底设置惩罚系数 -> QUBO 精度适配 -> QUBO 转 Ising -> Ising 精度适配 -> 导出 CSV
```

已使用或保留的核心工具包括：

- `kw.core.get_min_penalty`
- `kw.qubo.adjust_qubo_matrix_precision`
- `kw.qubo.check_qubo_matrix_bit_width`
- `kw.conversion.qubo_matrix_to_ising_matrix`
- `kw.ising.adjust_ising_matrix_precision`
- `kw.cim.PrecisionReducer`

说明文档：

- [docs/Kaiwu自动惩罚系数方法对照说明.md](docs/Kaiwu自动惩罚系数方法对照说明.md)
- [docs/惩罚系数确定说明.md](docs/惩罚系数确定说明.md)
- [docs/平台CSV生成路径与精度适配通用说明.md](docs/平台CSV生成路径与精度适配通用说明.md)

## 8. 最新平台重跑解码结果

最新平台真机重跑结果位于：

```text
平台输出（修改后）/
```

总览：

- [平台输出（修改后）/平台输出解码总览.md](平台输出（修改后）/平台输出解码总览.md)

四题结果摘要：

| 问题 | 最新平台解码结果 |
|---|---|
| Q1 | 路线 `0 -> 1 -> 5 -> 4 -> 3 -> 2 -> 13 -> 10 -> 15 -> 8 -> 9 -> 6 -> 7 -> 12 -> 11 -> 14 -> 0`，总运输时间 `73` |
| Q2 | 路线 `0 -> 2 -> 12 -> 6 -> 5 -> 7 -> 10 -> 4 -> 3 -> 8 -> 11 -> 13 -> 14 -> 9 -> 15 -> 1 -> 0`，运输时间 `64`，时间窗惩罚 `311450`，总目标 `311514` |
| Q3 | 保守回填后采用初始路线，运输时间 `96`，时间窗惩罚 `9484370`，总目标 `9484466` |
| Q4 | 推荐 `K=10`，车辆数 `10`，运输时间 `167`，时间窗惩罚 `2980`，含车辆惩罚总目标 `3197` |

注意：平台返回的 `Hamiltonian` 或 `quboValue` 不能直接作为赛题目标值。必须先解码为路线，再按原始旅行时间、时间窗惩罚和容量约束重新计算。

## 9. 论文与文档入口

| 文档 | 用途 |
|---|---|
| [A题建模报告完整版.md](A题建模报告完整版.md) | 当前论文主稿，四问模型已按 `modules/` 替换并补入最新结果 |
| [docs/KaiwuSDK与量子真机核心代码片段.md](docs/KaiwuSDK与量子真机核心代码片段.md) | 赛题要求附录：KaiwuSDK、CIM 真机、CSV 导出和解码核心代码 |
| [docs/Q3_Q4_平台上传操作说明.md](docs/Q3_Q4_平台上传操作说明.md) | Q3/Q4 平台上传顺序、20 文件限制和分批清单 |
| [docs/平台CSV生成路径与精度适配通用说明.md](docs/平台CSV生成路径与精度适配通用说明.md) | QUBO/Ising 双 CSV、8bit 精度适配和官方函数依据 |
| [docs/Kaiwu自动惩罚系数方法对照说明.md](docs/Kaiwu自动惩罚系数方法对照说明.md) | 官方自动惩罚系数方法与当前实现对照 |
| [docs/惩罚系数确定说明.md](docs/惩罚系数确定说明.md) | 四题 SA 和 CSV 路径惩罚系数说明 |

## 10. 交接注意事项

- 不要修改 `modules/`。它是四问建模目标文档，代码和论文只向它对齐。
- 不要把 `sdk.txt`、KaiwuSDK wheel、`modules/`、`outputs/`、平台日志和缓存文件提交到公开仓库。
- Q1/Q2 的平台矩阵是整体 QUBO/Ising；Q3/Q4 是分解子问题，不能整题上传一个大矩阵。
- SA 多轮取优会影响本地求解结果，但不会改变已经构造好的 QUBO/Ising CSV 模型定义。
- 平台结果必须经过可行性检查和后验目标重算后，才能写入论文。

## 11. 常用维护命令

测试四题运行耗时：

```bash
python scripts/benchmark_sa_runtime.py --sa-runs 1
```

查看 git 状态：

```bash
git status --short
```

让 `.gitignore` 对已跟踪缓存文件生效时，先确认不要误删业务文件，再执行对应的 `git rm --cached` 命令。
