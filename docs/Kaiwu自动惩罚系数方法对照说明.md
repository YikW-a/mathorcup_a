# Kaiwu 自动惩罚系数方法对照说明

本文档说明当前项目如何按照 Kaiwu SDK 官方文档接入自动惩罚系数，并说明为什么仍保留原“手动经验规则 + 数据驱动放大”作为兜底方案。

参考文档：

```text
https://kaiwu-sdk-docs.qboson.com/zh/latest/source/advanced/auto_penalty.html
```

## 1. 官方方法

Kaiwu SDK 官方推荐使用：

```python
penalty = kw.core.get_min_penalty(obj, cons)
qubo_expr = obj + penalty * cons
```

其思想是根据目标函数 `obj` 和约束表达式 `cons` 的变量扰动影响，估计一个足够大的惩罚系数，使违反约束带来的惩罚能够压过目标函数改善。

## 2. 当前项目接入状态

当前代码已经接入官方自动惩罚系数方法：

```python
kw.core.get_min_penalty(...)
```

当前策略为：

```text
优先使用 Kaiwu 官方 get_min_penalty
-> 若官方估算失败，则回退到原手动/数据驱动规则
-> CSV 导出时继续执行平台 8bit 精度适配
-> 若自动系数矩阵无法适配，则回退到原手动/数据驱动规则再适配
```

## 3. 四题当前做法

| 问题 | 当前做法 | 是否使用 `get_min_penalty` |
| --- | --- | --- |
| Q1 SA/CIM | 默认 `get_min_penalty`，失败回退 `A=B=1000` | 是 |
| Q1 CSV | 默认 `get_min_penalty`，若平台精度适配失败则回退原平台专用 `A=B=16` | 是 |
| Q2 SA/CIM | 默认 `get_min_penalty`，失败回退 `A=B=max(1000,10*Wmax+1000)` | 是 |
| Q2 CSV | 默认 `get_min_penalty` 建原始 QUBO，再做精度适配；失败回退数据驱动规则 | 是 |
| Q3 SA/CIM | 每个窗口默认 `get_min_penalty`，失败回退窗口数据驱动规则 | 是 |
| Q3 CSV | 每个导出窗口默认 `get_min_penalty`，再做精度适配；失败回退窗口数据驱动规则 | 是 |
| Q4 | 容量由启发式保证；车内子问题沿用 Q2/Q3 自动惩罚；车辆惩罚 `gamma=5` | 间接使用 |

其中 `Wmax` 是当前问题、窗口或车辆子问题中“客户-位置时间窗惩罚矩阵”的最大值，仅作为官方自动估算失败或平台适配失败后的兜底规则。

## 4. 代码接入方式

以 Q2 为例，当前 symbolic model 中的逻辑为：

```python
obj = start_cost + inter_cost + end_cost + tw_cost

customer_penalty = kw.core.get_min_penalty(obj, customer_violation)
position_penalty = kw.core.get_min_penalty(obj, position_violation)

model.set_objective(obj)
model.add_constraint(customer_violation == 0, "customer_once", penalty=customer_penalty)
model.add_constraint(position_violation == 0, "position_once", penalty=position_penalty)
```

Q1、Q2、Q3 的 symbolic model 均采用该逻辑。Q4 的车内子问题调用 Q2/Q3，因此间接采用该逻辑。

## 5. CSV 路径的处理

CSV 路径和 SA/CIM 路径不同。CSV 最终要上传平台，因此除了惩罚系数是否合理，还必须满足平台精度限制。

当前 CSV 路径为：

```text
用 get_min_penalty 估计惩罚系数
-> 构造原始 QUBO 矩阵
-> 调用 Kaiwu QUBO 精度适配
-> 检查 QUBO 是否满足 [-128,127] 与位宽要求
-> 转换并导出 Ising CSV
-> 检查 Ising 精度
-> 若失败，回退原手动/数据驱动规则重新导出
```

也就是说，自动惩罚系数解决的是“约束是否足够强”的问题，平台精度适配解决的是“矩阵是否能上传”的问题，两者都需要保留。

## 6. 保留兜底规则的原因

虽然已经接入官方方法，但仍保留原兜底规则，原因是：

1. 平台 CSV 上传对 8bit 精度很敏感，自动估计出的惩罚系数仍可能导致矩阵适配困难；
2. 部分小规模子问题在 QUBO 与 Ising 两种上传格式下的精度表现不同；
3. 原规则 `1000`、`16`、`10*Wmax+1000` 已经在项目中验证过，可作为稳定回退；
4. 兜底规则便于论文解释和复现实验。

## 7. 当前验证结果

使用当前实现进行 matrix 导出验证：

| 问题 | 验证情况 |
| --- | --- |
| Q1 | 自动惩罚系数 + Kaiwu 精度适配成功，QUBO/Ising 均满足平台检查 |
| Q2 | 自动惩罚系数 + Kaiwu 精度适配成功，QUBO/Ising 均满足平台检查 |
| Q3 | 8 个窗口均使用自动惩罚系数并适配成功 |
| Q4 | 45 个车辆子问题中，31 个直接使用自动惩罚系数适配成功，14 个使用自动惩罚系数后经动态范围压缩适配成功，无不可适配子问题 |

## 8. 当前结论

当前项目结论如下：

```text
1. 当前已经使用 Kaiwu 官方 get_min_penalty。
2. Q1/Q2/Q3 symbolic model 路径默认使用官方自动惩罚系数。
3. Q4 通过车内 Q2/Q3 子问题间接使用官方自动惩罚系数。
4. CSV 上传路径先尝试官方自动惩罚系数，再做 8bit 精度适配。
5. 如果自动系数矩阵无法适配平台，则回退到原手动经验规则 + 数据驱动放大方案。
```

## 9. 建议写入论文的表述

论文中可以这样表述：

> 在惩罚系数设置方面，本文优先采用 Kaiwu SDK 官方提供的 `get_min_penalty` 自动估计方法，根据目标函数和约束表达式的变量扰动影响确定一热约束罚系数。对平台 CSV 上传路径，本文先使用自动惩罚系数构造原始 QUBO，再调用 Kaiwu SDK 精度适配工具生成 QUBO/Ising CSV；若自动惩罚系数下的矩阵无法满足平台精度要求，则回退到基于时间窗权重上界的兜底规则 `A=B=max(1000,10Wmax+1000)`，从而兼顾模型可行性与平台可上传性。

