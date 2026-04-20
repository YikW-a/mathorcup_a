from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import kaiwu as kw
import numpy as np
import pandas as pd

from config import ClassicalSolverConfig, CimSolverConfig
from evaluation import EARLY_PENALTY, LATE_PENALTY, evaluate_single_route
from kaiwu_backend import create_cim_solver, create_sa_solver
from precision_export import export_platform_matrix_pair
from q1_tsp import Q1PenaltyConfig, estimate_auto_constraint_penalties, flatten_q1_index


SERVICE_TIME = 2


@dataclass(slots=True)
class Q2SolveResult:
    selected_nodes: list[int]
    route: list[int]
    route_order: list[int]
    travel_time: int
    time_window_penalty: int
    total_objective: int
    approximate_objective_value: float
    qubo_value: float
    unsatisfied_count: int
    constraint_values: dict
    x_matrix: list[list[int]]
    position_expectation_time: list[float]
    position_penalty_matrix: list[list[float]]


@dataclass(slots=True)
class Q2ExportResult:
    customer_ids: list[int]
    matrix_shape: tuple[int, int]
    qubo_csv_path: str
    ising_csv_path: str
    position_expectation_time: list[float]
    precision_adaption_method: str
    coeff_min: float
    coeff_max: float
    coeff_abs_max: float
    int8_feasible: bool
    ising_coeff_min: float
    ising_coeff_max: float
    ising_coeff_abs_max: float
    ising_int8_feasible: bool
    ising_precision: float
    ising_multiplier: float
    qubo_bit_width_feasible: bool
    raw_coeff_min: float
    raw_coeff_max: float
    raw_coeff_abs_max: float
    raw_int8_feasible: bool
    raw_ising_coeff_min: float
    raw_ising_coeff_max: float
    raw_ising_coeff_abs_max: float
    raw_ising_int8_feasible: bool


def calibrate_q2_penalties(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    penalties: Q1PenaltyConfig | None = None,
) -> Q1PenaltyConfig:
    weights, _ = compute_q2_position_penalty_matrix(nodes, travel_time, customer_ids)
    max_weight = float(weights.max()) if weights.size else 0.0
    baseline = max(1000.0, 10.0 * max_weight + 1000.0)
    penalties = penalties or Q1PenaltyConfig()
    return Q1PenaltyConfig(
        customer_penalty=max(float(penalties.customer_penalty), baseline),
        position_penalty=max(float(penalties.position_penalty), baseline),
    )


def estimate_q2_auto_penalties(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    fallback: Q1PenaltyConfig | None = None,
) -> Q1PenaltyConfig:
    fallback = fallback or calibrate_q2_penalties(nodes, travel_time, customer_ids)
    n = len(customer_ids)
    customer_index = {idx: customer_id for idx, customer_id in enumerate(customer_ids)}
    x = kw.core.ndarray((n, n), "x_penalty", kw.core.Binary)
    start_cost = kw.core.quicksum(
        [float(travel_time.loc[0, customer_index[row]]) * x[row, 0] for row in range(n)]
    )
    inter_cost = kw.core.quicksum(
        [
            float(travel_time.loc[customer_index[row], customer_index[col]]) * x[row, pos] * x[col, pos + 1]
            for pos in range(n - 1)
            for row in range(n)
            for col in range(n)
        ]
    )
    end_cost = kw.core.quicksum(
        [float(travel_time.loc[customer_index[row], 0]) * x[row, n - 1] for row in range(n)]
    )
    weights, _ = compute_q2_position_penalty_matrix(nodes, travel_time, customer_ids)
    tw_cost = kw.core.quicksum(
        [float(weights[row, pos]) * x[row, pos] for row in range(n) for pos in range(n)]
    )
    objective = start_cost + inter_cost + end_cost + tw_cost
    position_violation = kw.core.quicksum(
        [
            (kw.core.quicksum([x[row, pos] for row in range(n)]) - 1) ** 2
            for pos in range(n)
        ]
    )
    customer_violation = kw.core.quicksum(
        [
            (kw.core.quicksum([x[row, pos] for pos in range(n)]) - 1) ** 2
            for row in range(n)
        ]
    )
    return estimate_auto_constraint_penalties(
        objective=objective,
        customer_violation=customer_violation,
        position_violation=position_violation,
        fallback=fallback,
    )


def compute_q2_position_expectation_times(
    travel_time: pd.DataFrame,
    customer_ids: list[int],
) -> list[float]:
    depot_to_customer_mean = float(travel_time.loc[0, customer_ids].mean())
    customer_matrix = travel_time.loc[customer_ids, customer_ids].to_numpy(dtype=float)
    off_diagonal = customer_matrix[~np.eye(len(customer_ids), dtype=bool)]
    customer_to_customer_mean = float(off_diagonal.mean()) if off_diagonal.size else 0.0
    return [
        depot_to_customer_mean + pos * (customer_to_customer_mean + SERVICE_TIME)
        for pos in range(len(customer_ids))
    ]


def compute_q2_position_penalty_matrix(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
) -> tuple[np.ndarray, list[float]]:
    node_table = nodes.set_index("节点ID")
    tau = compute_q2_position_expectation_times(travel_time, customer_ids)
    weights = np.zeros((len(customer_ids), len(customer_ids)), dtype=float)

    for row, customer_id in enumerate(customer_ids):
        lower = int(node_table.loc[customer_id, "开始服务时间下界"])
        upper = int(node_table.loc[customer_id, "开始服务时间上界"])
        for pos, tau_p in enumerate(tau):
            early = max(0.0, lower - tau_p)
            late = max(0.0, tau_p - upper)
            weights[row, pos] = EARLY_PENALTY * early * early + LATE_PENALTY * late * late

    return weights, tau


def build_q2_qubo_matrix(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    penalties: Q1PenaltyConfig | None = None,
) -> tuple[np.ndarray, list[float], np.ndarray]:
    penalties = penalties or calibrate_q2_penalties(nodes, travel_time, customer_ids)
    n = len(customer_ids)
    variable_count = n * n
    qubo_matrix = np.zeros((variable_count, variable_count), dtype=float)

    for row, customer_id in enumerate(customer_ids):
        start_idx = flatten_q1_index(row, 0, n)
        end_idx = flatten_q1_index(row, n - 1, n)
        qubo_matrix[start_idx, start_idx] += float(travel_time.loc[0, customer_id])
        qubo_matrix[end_idx, end_idx] += float(travel_time.loc[customer_id, 0])

    for pos in range(n - 1):
        for row, customer_i in enumerate(customer_ids):
            left_idx = flatten_q1_index(row, pos, n)
            for col, customer_j in enumerate(customer_ids):
                right_idx = flatten_q1_index(col, pos + 1, n)
                i, j = sorted((left_idx, right_idx))
                qubo_matrix[i, j] += float(travel_time.loc[customer_i, customer_j])

    for pos in range(n):
        for row in range(n):
            idx = flatten_q1_index(row, pos, n)
            qubo_matrix[idx, idx] -= penalties.position_penalty
        for row in range(n):
            left_idx = flatten_q1_index(row, pos, n)
            for other_row in range(row + 1, n):
                right_idx = flatten_q1_index(other_row, pos, n)
                qubo_matrix[left_idx, right_idx] += 2.0 * penalties.position_penalty

    for row in range(n):
        for pos in range(n):
            idx = flatten_q1_index(row, pos, n)
            qubo_matrix[idx, idx] -= penalties.customer_penalty
        for pos in range(n):
            left_idx = flatten_q1_index(row, pos, n)
            for other_pos in range(pos + 1, n):
                right_idx = flatten_q1_index(row, other_pos, n)
                qubo_matrix[left_idx, right_idx] += 2.0 * penalties.customer_penalty

    weights, tau = compute_q2_position_penalty_matrix(nodes, travel_time, customer_ids)
    for row in range(n):
        for pos in range(n):
            idx = flatten_q1_index(row, pos, n)
            qubo_matrix[idx, idx] += float(weights[row, pos])

    return qubo_matrix, tau, weights


def build_q2_tsp_model(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    penalties: Q1PenaltyConfig | None = None,
):
    fallback_penalties = calibrate_q2_penalties(nodes, travel_time, customer_ids, penalties=penalties)
    n = len(customer_ids)
    customer_index = {idx: customer_id for idx, customer_id in enumerate(customer_ids)}

    x = kw.core.ndarray((n, n), "x", kw.core.Binary)
    model = kw.qubo.QuboModel()

    start_cost = kw.core.quicksum(
        [float(travel_time.loc[0, customer_index[row]]) * x[row, 0] for row in range(n)]
    )
    inter_cost = kw.core.quicksum(
        [
            float(travel_time.loc[customer_index[row], customer_index[col]]) * x[row, pos] * x[col, pos + 1]
            for pos in range(n - 1)
            for row in range(n)
            for col in range(n)
        ]
    )
    end_cost = kw.core.quicksum(
        [float(travel_time.loc[customer_index[row], 0]) * x[row, n - 1] for row in range(n)]
    )
    weights, tau = compute_q2_position_penalty_matrix(nodes, travel_time, customer_ids)
    tw_cost = kw.core.quicksum(
        [float(weights[row, pos]) * x[row, pos] for row in range(n) for pos in range(n)]
    )
    objective = start_cost + inter_cost + end_cost + tw_cost
    model.set_objective(objective)

    position_violation = kw.core.quicksum(
        [
            (kw.core.quicksum([x[row, pos] for row in range(n)]) - 1) ** 2
            for pos in range(n)
        ]
    )
    customer_violation = kw.core.quicksum(
        [
            (kw.core.quicksum([x[row, pos] for pos in range(n)]) - 1) ** 2
            for row in range(n)
        ]
    )
    if penalties is None:
        penalties = estimate_auto_constraint_penalties(
            objective=objective,
            customer_violation=customer_violation,
            position_violation=position_violation,
            fallback=fallback_penalties,
        )
    else:
        penalties = fallback_penalties
    model.add_constraint(
        customer_violation == 0,
        "customer_once",
        penalty=penalties.customer_penalty,
    )
    model.add_constraint(
        position_violation == 0,
        "position_once",
        penalty=penalties.position_penalty,
    )

    return model, x, tau, weights


def decode_q2_route(x_matrix: np.ndarray, customer_ids: list[int]) -> list[int]:
    order: list[int] = []
    for pos in range(x_matrix.shape[1]):
        row = int(np.argmax(x_matrix[:, pos]))
        order.append(customer_ids[row])
    return order


def solve_q2_tsp(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    backend: str = "sa",
    sdk_txt_path: str | None = None,
    penalties: Q1PenaltyConfig | None = None,
    sa_config: ClassicalSolverConfig | None = None,
    cim_config: CimSolverConfig | None = None,
) -> Q2SolveResult:
    model, x, tau, weights = build_q2_tsp_model(nodes, travel_time, customer_ids, penalties=penalties)

    if backend == "sa":
        solver = create_sa_solver(sa_config)
    elif backend == "cim":
        if cim_config is None:
            raise ValueError("cim backend requires cim_config")
        if sdk_txt_path is None:
            raise ValueError("cim backend requires sdk_txt_path")
        solver = create_cim_solver(cim_config, sdk_txt_path)
    else:
        raise ValueError(f"unsupported backend: {backend}")

    sol_dict, qubo_val = solver.solve_qubo(model)
    unsatisfied_count, constraint_values = model.verify_constraint(sol_dict)
    x_val = kw.core.get_array_val(x, sol_dict)
    route_order = decode_q2_route(np.array(x_val, dtype=int), customer_ids)
    route = [0] + route_order + [0]
    _, travel_cost, penalty_cost = evaluate_single_route(route, nodes, travel_time)
    approximate_objective = float(kw.core.get_val(model.objective, sol_dict))

    return Q2SolveResult(
        selected_nodes=customer_ids,
        route=route,
        route_order=route_order,
        travel_time=travel_cost,
        time_window_penalty=penalty_cost,
        total_objective=int(travel_cost + penalty_cost),
        approximate_objective_value=approximate_objective,
        qubo_value=float(qubo_val),
        unsatisfied_count=int(unsatisfied_count),
        constraint_values=constraint_values,
        x_matrix=np.array(x_val, dtype=int).tolist(),
        position_expectation_time=[float(item) for item in tau],
        position_penalty_matrix=weights.tolist(),
    )


def export_q2_qubo_matrix_csv(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    csv_path: str,
    penalties: Q1PenaltyConfig | None = None,
    platform_int8: bool = True,
) -> Q2ExportResult:
    fallback_penalties = calibrate_q2_penalties(nodes, travel_time, customer_ids, penalties=penalties)
    export_penalties = (
        estimate_q2_auto_penalties(
            nodes=nodes,
            travel_time=travel_time,
            customer_ids=customer_ids,
            fallback=fallback_penalties,
        )
        if penalties is None
        else fallback_penalties
    )
    qubo_mat, tau, _ = build_q2_qubo_matrix(nodes, travel_time, customer_ids, penalties=export_penalties)
    platform_export = export_platform_matrix_pair(
        qubo_matrix=qubo_mat,
        qubo_csv_path=Path(csv_path),
        platform_int8=platform_int8,
    )
    precision_method = f"kaiwu_get_min_penalty_then_{platform_export.precision_adaption_method}"
    if platform_int8 and not (
        platform_export.int8_feasible
        and platform_export.ising_int8_feasible
        and platform_export.qubo_bit_width_feasible
    ):
        qubo_mat, tau, _ = build_q2_qubo_matrix(
            nodes,
            travel_time,
            customer_ids,
            penalties=fallback_penalties,
        )
        platform_export = export_platform_matrix_pair(
            qubo_matrix=qubo_mat,
            qubo_csv_path=Path(csv_path),
            platform_int8=platform_int8,
        )
        precision_method = f"fallback_manual_{platform_export.precision_adaption_method}"
    return Q2ExportResult(
        customer_ids=customer_ids,
        matrix_shape=platform_export.matrix_shape,
        qubo_csv_path=platform_export.qubo_csv_path,
        ising_csv_path=platform_export.ising_csv_path,
        position_expectation_time=[float(item) for item in tau],
        precision_adaption_method=precision_method,
        coeff_min=platform_export.coefficient_min,
        coeff_max=platform_export.coefficient_max,
        coeff_abs_max=platform_export.coefficient_abs_max,
        int8_feasible=platform_export.int8_feasible,
        ising_coeff_min=platform_export.ising_coefficient_min,
        ising_coeff_max=platform_export.ising_coefficient_max,
        ising_coeff_abs_max=platform_export.ising_coefficient_abs_max,
        ising_int8_feasible=platform_export.ising_int8_feasible,
        ising_precision=platform_export.ising_precision,
        ising_multiplier=platform_export.ising_multiplier,
        qubo_bit_width_feasible=platform_export.qubo_bit_width_feasible,
        raw_coeff_min=platform_export.raw_coefficient_min,
        raw_coeff_max=platform_export.raw_coefficient_max,
        raw_coeff_abs_max=platform_export.raw_coefficient_abs_max,
        raw_int8_feasible=platform_export.raw_int8_feasible,
        raw_ising_coeff_min=platform_export.raw_ising_coefficient_min,
        raw_ising_coeff_max=platform_export.raw_ising_coefficient_max,
        raw_ising_coeff_abs_max=platform_export.raw_ising_coefficient_abs_max,
        raw_ising_int8_feasible=platform_export.raw_ising_int8_feasible,
    )
