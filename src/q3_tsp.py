from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import kaiwu as kw
import numpy as np
import pandas as pd

from config import CimSolverConfig, ClassicalSolverConfig
from evaluation import EARLY_PENALTY, LATE_PENALTY, evaluate_single_route
from heuristics import (
    SERVICE_TIME,
    build_modified_savings_single_route,
    compute_prefix_anchor_times,
    evaluate_route_order,
)
from kaiwu_backend import create_cim_solver, create_sa_solver
from precision_export import export_platform_matrix_pair
from q1_tsp import Q1PenaltyConfig, estimate_auto_constraint_penalties


@dataclass(slots=True)
class Q3Config:
    window_size: int = 15
    step_size: int = 5
    max_iterations: int = 3
    beta: float = 1.0


@dataclass(slots=True)
class Q3SolveResult:
    selected_nodes: list[int]
    initial_route: list[int]
    route: list[int]
    route_order: list[int]
    initial_travel_time: int
    initial_time_window_penalty: int
    initial_total_objective: int
    travel_time: int
    time_window_penalty: int
    total_objective: int
    iterations_completed: int
    accepted_window_moves: int
    window_size: int
    step_size: int
    initial_method: str
    window_history: list[dict]
    iteration_history: list[dict]


@dataclass(slots=True)
class Q3ExportResult:
    initial_route: list[int]
    window_exports: list[dict]
    total_windows: int
    int8_feasible_windows: int
    max_abs_coefficient: float


def compute_window_average_travel(
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    anchor_prev: int,
    anchor_next: int,
) -> float:
    if not customer_ids:
        return 0.0
    values: list[float] = []
    for customer_id in customer_ids:
        values.append(float(travel_time.loc[anchor_prev, customer_id]))
        values.append(float(travel_time.loc[customer_id, anchor_next]))
    for customer_i in customer_ids:
        for customer_j in customer_ids:
            if customer_i == customer_j:
                continue
            values.append(float(travel_time.loc[customer_i, customer_j]))
    return float(np.mean(values)) if values else 0.0


def compute_q3_window_penalty_matrix(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    anchor_prev: int,
    anchor_next: int,
    t_prev: int,
) -> tuple[np.ndarray, list[float]]:
    node_table = nodes.set_index("节点ID")
    avg_in = compute_window_average_travel(travel_time, customer_ids, anchor_prev, anchor_next)
    tau = [float(t_prev + avg_in + pos * (avg_in + SERVICE_TIME)) for pos in range(len(customer_ids))]
    weights = np.zeros((len(customer_ids), len(customer_ids)), dtype=float)

    for row, customer_id in enumerate(customer_ids):
        lower = int(node_table.loc[customer_id, "开始服务时间下界"])
        upper = int(node_table.loc[customer_id, "开始服务时间上界"])
        for pos, tau_p in enumerate(tau):
            early = max(0.0, lower - tau_p)
            late = max(0.0, tau_p - upper)
            weights[row, pos] = EARLY_PENALTY * early * early + LATE_PENALTY * late * late
    return weights, tau


def calibrate_q3_penalties(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    anchor_prev: int,
    anchor_next: int,
    t_prev: int,
    penalties: Q1PenaltyConfig | None = None,
) -> Q1PenaltyConfig:
    weights, _ = compute_q3_window_penalty_matrix(
        nodes=nodes,
        travel_time=travel_time,
        customer_ids=customer_ids,
        anchor_prev=anchor_prev,
        anchor_next=anchor_next,
        t_prev=t_prev,
    )
    max_weight = float(weights.max()) if weights.size else 0.0
    baseline = max(1000.0, 10.0 * max_weight + 1000.0)
    penalties = penalties or Q1PenaltyConfig()
    return Q1PenaltyConfig(
        customer_penalty=max(float(penalties.customer_penalty), baseline),
        position_penalty=max(float(penalties.position_penalty), baseline),
    )


def estimate_q3_auto_penalties(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    anchor_prev: int,
    anchor_next: int,
    t_prev: int,
    fallback: Q1PenaltyConfig | None = None,
) -> Q1PenaltyConfig:
    fallback = fallback or calibrate_q3_penalties(
        nodes=nodes,
        travel_time=travel_time,
        customer_ids=customer_ids,
        anchor_prev=anchor_prev,
        anchor_next=anchor_next,
        t_prev=t_prev,
    )
    n = len(customer_ids)
    x = kw.core.ndarray((n, n), "x_penalty", kw.core.Binary)
    start_cost = kw.core.quicksum(
        [float(travel_time.loc[anchor_prev, customer_ids[row]]) * x[row, 0] for row in range(n)]
    )
    inter_cost = kw.core.quicksum(
        [
            float(travel_time.loc[customer_ids[row], customer_ids[col]]) * x[row, pos] * x[col, pos + 1]
            for pos in range(n - 1)
            for row in range(n)
            for col in range(n)
        ]
    )
    end_cost = kw.core.quicksum(
        [float(travel_time.loc[customer_ids[row], anchor_next]) * x[row, n - 1] for row in range(n)]
    )
    weights, _ = compute_q3_window_penalty_matrix(
        nodes=nodes,
        travel_time=travel_time,
        customer_ids=customer_ids,
        anchor_prev=anchor_prev,
        anchor_next=anchor_next,
        t_prev=t_prev,
    )
    tw_cost = kw.core.quicksum(
        [float(weights[row, pos]) * x[row, pos] for row in range(n) for pos in range(n)]
    )
    objective = start_cost + inter_cost + end_cost + tw_cost
    position_violation = kw.core.quicksum(
        [(kw.core.quicksum([x[row, pos] for row in range(n)]) - 1) ** 2 for pos in range(n)]
    )
    customer_violation = kw.core.quicksum(
        [(kw.core.quicksum([x[row, pos] for pos in range(n)]) - 1) ** 2 for row in range(n)]
    )
    return estimate_auto_constraint_penalties(
        objective=objective,
        customer_violation=customer_violation,
        position_violation=position_violation,
        fallback=fallback,
    )


def build_q3_window_model(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    anchor_prev: int,
    anchor_next: int,
    t_prev: int,
    penalties: Q1PenaltyConfig | None = None,
):
    fallback_penalties = calibrate_q3_penalties(
        nodes=nodes,
        travel_time=travel_time,
        customer_ids=customer_ids,
        anchor_prev=anchor_prev,
        anchor_next=anchor_next,
        t_prev=t_prev,
        penalties=penalties,
    )
    n = len(customer_ids)
    x = kw.core.ndarray((n, n), "x", kw.core.Binary)
    model = kw.qubo.QuboModel()

    start_cost = kw.core.quicksum(
        [float(travel_time.loc[anchor_prev, customer_ids[row]]) * x[row, 0] for row in range(n)]
    )
    inter_cost = kw.core.quicksum(
        [
            float(travel_time.loc[customer_ids[row], customer_ids[col]]) * x[row, pos] * x[col, pos + 1]
            for pos in range(n - 1)
            for row in range(n)
            for col in range(n)
        ]
    )
    end_cost = kw.core.quicksum(
        [float(travel_time.loc[customer_ids[row], anchor_next]) * x[row, n - 1] for row in range(n)]
    )

    weights, tau = compute_q3_window_penalty_matrix(
        nodes=nodes,
        travel_time=travel_time,
        customer_ids=customer_ids,
        anchor_prev=anchor_prev,
        anchor_next=anchor_next,
        t_prev=t_prev,
    )
    tw_cost = kw.core.quicksum(
        [float(weights[row, pos]) * x[row, pos] for row in range(n) for pos in range(n)]
    )
    objective = start_cost + inter_cost + end_cost + tw_cost
    model.set_objective(objective)

    position_violation = kw.core.quicksum(
        [(kw.core.quicksum([x[row, pos] for row in range(n)]) - 1) ** 2 for pos in range(n)]
    )
    customer_violation = kw.core.quicksum(
        [(kw.core.quicksum([x[row, pos] for pos in range(n)]) - 1) ** 2 for row in range(n)]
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
    model.add_constraint(customer_violation == 0, "customer_once", penalty=penalties.customer_penalty)
    model.add_constraint(position_violation == 0, "position_once", penalty=penalties.position_penalty)
    return model, x, tau


def build_q3_window_qubo_matrix(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    anchor_prev: int,
    anchor_next: int,
    t_prev: int,
    penalties: Q1PenaltyConfig | None = None,
) -> tuple[np.ndarray, list[float]]:
    penalties = penalties or calibrate_q3_penalties(
        nodes=nodes,
        travel_time=travel_time,
        customer_ids=customer_ids,
        anchor_prev=anchor_prev,
        anchor_next=anchor_next,
        t_prev=t_prev,
    )
    n = len(customer_ids)
    qubo_matrix = np.zeros((n * n, n * n), dtype=float)

    def idx(row: int, pos: int) -> int:
        return row * n + pos

    for row, customer_id in enumerate(customer_ids):
        qubo_matrix[idx(row, 0), idx(row, 0)] += float(travel_time.loc[anchor_prev, customer_id])
        qubo_matrix[idx(row, n - 1), idx(row, n - 1)] += float(travel_time.loc[customer_id, anchor_next])

    for pos in range(n - 1):
        for row, customer_i in enumerate(customer_ids):
            left_idx = idx(row, pos)
            for col, customer_j in enumerate(customer_ids):
                right_idx = idx(col, pos + 1)
                i, j = sorted((left_idx, right_idx))
                qubo_matrix[i, j] += float(travel_time.loc[customer_i, customer_j])

    for pos in range(n):
        for row in range(n):
            qubo_matrix[idx(row, pos), idx(row, pos)] -= penalties.position_penalty
        for row in range(n):
            for other_row in range(row + 1, n):
                qubo_matrix[idx(row, pos), idx(other_row, pos)] += 2.0 * penalties.position_penalty

    for row in range(n):
        for pos in range(n):
            qubo_matrix[idx(row, pos), idx(row, pos)] -= penalties.customer_penalty
        for pos in range(n):
            for other_pos in range(pos + 1, n):
                qubo_matrix[idx(row, pos), idx(row, other_pos)] += 2.0 * penalties.customer_penalty

    weights, tau = compute_q3_window_penalty_matrix(
        nodes=nodes,
        travel_time=travel_time,
        customer_ids=customer_ids,
        anchor_prev=anchor_prev,
        anchor_next=anchor_next,
        t_prev=t_prev,
    )
    for row in range(n):
        for pos in range(n):
            qubo_matrix[idx(row, pos), idx(row, pos)] += float(weights[row, pos])

    return qubo_matrix, tau


def decode_window_route(x_matrix: np.ndarray, customer_ids: list[int]) -> list[int]:
    order: list[int] = []
    for pos in range(x_matrix.shape[1]):
        row = int(np.argmax(x_matrix[:, pos]))
        order.append(customer_ids[row])
    return order


def solve_q3_window_sa(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    anchor_prev: int,
    anchor_next: int,
    t_prev: int,
    sa_config: ClassicalSolverConfig | None = None,
) -> tuple[list[int], float, int, dict, list[float]]:
    model, x, tau = build_q3_window_model(
        nodes=nodes,
        travel_time=travel_time,
        customer_ids=customer_ids,
        anchor_prev=anchor_prev,
        anchor_next=anchor_next,
        t_prev=t_prev,
    )
    solver = create_sa_solver(sa_config)
    sol_dict, qubo_val = solver.solve_qubo(model)
    unsatisfied_count, constraint_values = model.verify_constraint(sol_dict)
    x_val = kw.core.get_array_val(x, sol_dict)
    order = decode_window_route(np.array(x_val, dtype=int), customer_ids)
    return order, float(qubo_val), int(unsatisfied_count), constraint_values, [float(item) for item in tau]


def solve_q3_window(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    anchor_prev: int,
    anchor_next: int,
    t_prev: int,
    backend: str = "sa",
    sa_config: ClassicalSolverConfig | None = None,
    sdk_txt_path: str | None = None,
    cim_config: CimSolverConfig | None = None,
) -> tuple[list[int], float, int, dict, list[float]]:
    model, x, tau = build_q3_window_model(
        nodes=nodes,
        travel_time=travel_time,
        customer_ids=customer_ids,
        anchor_prev=anchor_prev,
        anchor_next=anchor_next,
        t_prev=t_prev,
    )
    if backend == "sa":
        solver = create_sa_solver(sa_config)
    elif backend == "cim":
        if cim_config is None or sdk_txt_path is None:
            raise ValueError("Q3 cim backend requires cim_config and sdk_txt_path")
        solver = create_cim_solver(cim_config, sdk_txt_path)
    else:
        raise ValueError(f"unsupported backend: {backend}")
    sol_dict, qubo_val = solver.solve_qubo(model)
    unsatisfied_count, constraint_values = model.verify_constraint(sol_dict)
    x_val = kw.core.get_array_val(x, sol_dict)
    order = decode_window_route(np.array(x_val, dtype=int), customer_ids)
    return order, float(qubo_val), int(unsatisfied_count), constraint_values, [float(item) for item in tau]


def generate_window_ranges(total_customers: int, window_size: int, step_size: int) -> list[tuple[int, int]]:
    if total_customers <= window_size:
        return [(0, total_customers)]
    ranges: list[tuple[int, int]] = []
    start = 0
    while start + window_size < total_customers:
        ranges.append((start, start + window_size))
        start += step_size
    last_range = (total_customers - window_size, total_customers)
    if not ranges or ranges[-1] != last_range:
        ranges.append(last_range)
    return ranges


def optimize_q3_route_with_windows(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    route_order: list[int],
    config: Q3Config,
    backend: str = "sa",
    sa_config: ClassicalSolverConfig | None = None,
    sdk_txt_path: str | None = None,
    cim_config: CimSolverConfig | None = None,
) -> tuple[list[int], int, int, list[dict], list[dict], int]:
    current_order = list(route_order)
    _, current_travel, current_penalty, current_total = evaluate_route_order(current_order, nodes, travel_time)
    window_history: list[dict] = []
    iteration_history: list[dict] = []
    accepted_moves = 0

    for iteration_idx in range(1, config.max_iterations + 1):
        improved = False
        iteration_accepted = 0
        for window_idx, (start, end) in enumerate(
            generate_window_ranges(len(current_order), config.window_size, config.step_size),
            start=1,
        ):
            window_customers = current_order[start:end]
            anchor_prev = 0 if start == 0 else current_order[start - 1]
            anchor_next = 0 if end == len(current_order) else current_order[end]
            anchor_times = compute_prefix_anchor_times(current_order, nodes, travel_time)
            t_prev = anchor_times[start]
            window_cim_config = None
            if backend == "cim":
                if cim_config is None:
                    raise ValueError("Q3 cim backend requires cim_config")
                window_cim_config = replace(
                    cim_config,
                    task_name=f"{cim_config.task_name}_iter{iteration_idx}_w{window_idx}",
                )
            optimized_window, qubo_val, unsatisfied_count, constraint_values, tau = solve_q3_window(
                nodes=nodes,
                travel_time=travel_time,
                customer_ids=window_customers,
                anchor_prev=anchor_prev,
                anchor_next=anchor_next,
                t_prev=t_prev,
                backend=backend,
                sa_config=sa_config,
                sdk_txt_path=sdk_txt_path,
                cim_config=window_cim_config,
            )
            candidate_order = current_order[:start] + optimized_window + current_order[end:]
            _, cand_travel, cand_penalty, cand_total = evaluate_route_order(candidate_order, nodes, travel_time)
            accepted = cand_total < current_total
            if accepted:
                current_order = candidate_order
                current_travel = cand_travel
                current_penalty = cand_penalty
                current_total = cand_total
                improved = True
                iteration_accepted += 1
                accepted_moves += 1

            window_history.append(
                {
                    "iteration": iteration_idx,
                    "window_index": window_idx,
                    "start": start,
                    "end": end,
                    "anchor_prev": anchor_prev,
                    "anchor_next": anchor_next,
                    "t_prev": t_prev,
                    "input_window": window_customers,
                    "optimized_window": optimized_window,
                    "qubo_value": qubo_val,
                    "unsatisfied_count": unsatisfied_count,
                    "constraint_values": constraint_values,
                    "position_expectation_time": tau,
                    "candidate_total_objective": cand_total,
                    "accepted": accepted,
                }
            )

        iteration_history.append(
            {
                "iteration": iteration_idx,
                "travel_time": current_travel,
                "time_window_penalty": current_penalty,
                "total_objective": current_total,
                "accepted_window_moves": iteration_accepted,
            }
        )
        if not improved:
            return current_order, current_travel, current_penalty, window_history, iteration_history, iteration_idx

    return (
        current_order,
        current_travel,
        current_penalty,
        window_history,
        iteration_history,
        config.max_iterations,
    )


def solve_q3_tsp(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    backend: str = "sa",
    initial_route_order: list[int] | None = None,
    config: Q3Config | None = None,
    sa_config: ClassicalSolverConfig | None = None,
    sdk_txt_path: str | None = None,
    cim_config: CimSolverConfig | None = None,
) -> Q3SolveResult:
    config = config or Q3Config()
    if initial_route_order is None:
        initial_route_order = build_modified_savings_single_route(
            customer_ids=customer_ids,
            nodes=nodes,
            travel_time=travel_time,
            beta=config.beta,
        )
        initial_method = "modified_savings"
    else:
        initial_method = "provided_initial_route"

    _, initial_travel, initial_penalty, initial_total = evaluate_route_order(initial_route_order, nodes, travel_time)
    final_order, final_travel, final_penalty, window_history, iteration_history, iterations_completed = (
        optimize_q3_route_with_windows(
            nodes=nodes,
            travel_time=travel_time,
            route_order=initial_route_order,
            config=config,
            backend=backend,
            sa_config=sa_config,
            sdk_txt_path=sdk_txt_path,
            cim_config=cim_config,
        )
    )

    return Q3SolveResult(
        selected_nodes=customer_ids,
        initial_route=[0] + list(initial_route_order) + [0],
        route=[0] + list(final_order) + [0],
        route_order=list(final_order),
        initial_travel_time=int(initial_travel),
        initial_time_window_penalty=int(initial_penalty),
        initial_total_objective=int(initial_total),
        travel_time=int(final_travel),
        time_window_penalty=int(final_penalty),
        total_objective=int(final_travel + final_penalty),
        iterations_completed=int(iterations_completed),
        accepted_window_moves=int(sum(item["accepted_window_moves"] for item in iteration_history)),
        window_size=config.window_size,
        step_size=config.step_size,
        initial_method=initial_method,
        window_history=window_history,
        iteration_history=iteration_history,
    )


def export_q3_subproblem_matrices(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    export_dir: str | Path,
    config: Q3Config | None = None,
    initial_route_order: list[int] | None = None,
    platform_int8: bool = True,
) -> Q3ExportResult:
    config = config or Q3Config()
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    if initial_route_order is None:
        initial_route_order = build_modified_savings_single_route(
            customer_ids=customer_ids,
            nodes=nodes,
            travel_time=travel_time,
            beta=config.beta,
        )

    anchor_times = compute_prefix_anchor_times(initial_route_order, nodes, travel_time)
    window_exports: list[dict] = []
    for window_idx, (start, end) in enumerate(
        generate_window_ranges(len(initial_route_order), config.window_size, config.step_size),
        start=1,
    ):
        window_customers = initial_route_order[start:end]
        anchor_prev = 0 if start == 0 else initial_route_order[start - 1]
        anchor_next = 0 if end == len(initial_route_order) else initial_route_order[end]
        t_prev = anchor_times[start]
        fallback_penalties = calibrate_q3_penalties(
            nodes=nodes,
            travel_time=travel_time,
            customer_ids=window_customers,
            anchor_prev=anchor_prev,
            anchor_next=anchor_next,
            t_prev=t_prev,
        )
        export_penalties = estimate_q3_auto_penalties(
            nodes=nodes,
            travel_time=travel_time,
            customer_ids=window_customers,
            anchor_prev=anchor_prev,
            anchor_next=anchor_next,
            t_prev=t_prev,
            fallback=fallback_penalties,
        )
        qubo_matrix, tau = build_q3_window_qubo_matrix(
            nodes=nodes,
            travel_time=travel_time,
            customer_ids=window_customers,
            anchor_prev=anchor_prev,
            anchor_next=anchor_next,
            t_prev=t_prev,
            penalties=export_penalties,
        )
        csv_path = export_dir / f"q3_window_{window_idx:02d}.csv"
        platform_export = export_platform_matrix_pair(
            qubo_matrix=qubo_matrix,
            qubo_csv_path=csv_path,
            platform_int8=platform_int8,
        )
        precision_method = f"kaiwu_get_min_penalty_then_{platform_export.precision_adaption_method}"
        if platform_int8 and not (
            platform_export.int8_feasible
            and platform_export.ising_int8_feasible
            and platform_export.qubo_bit_width_feasible
        ):
            qubo_matrix, tau = build_q3_window_qubo_matrix(
                nodes=nodes,
                travel_time=travel_time,
                customer_ids=window_customers,
                anchor_prev=anchor_prev,
                anchor_next=anchor_next,
                t_prev=t_prev,
                penalties=fallback_penalties,
            )
            platform_export = export_platform_matrix_pair(
                qubo_matrix=qubo_matrix,
                qubo_csv_path=csv_path,
                platform_int8=platform_int8,
            )
            precision_method = f"fallback_manual_{platform_export.precision_adaption_method}"
        window_exports.append(
            {
                "window_index": window_idx,
                "start": start,
                "end": end,
                "anchor_prev": anchor_prev,
                "anchor_next": anchor_next,
                "t_prev": t_prev,
                "customer_ids": window_customers,
                "matrix_shape": [int(platform_export.matrix_shape[0]), int(platform_export.matrix_shape[1])],
                "position_expectation_time": [float(item) for item in tau],
                "coefficient_min": platform_export.coefficient_min,
                "coefficient_max": platform_export.coefficient_max,
                "coefficient_abs_max": platform_export.coefficient_abs_max,
                "int8_feasible": platform_export.int8_feasible,
                "ising_coefficient_min": platform_export.ising_coefficient_min,
                "ising_coefficient_max": platform_export.ising_coefficient_max,
                "ising_coefficient_abs_max": platform_export.ising_coefficient_abs_max,
                "ising_int8_feasible": platform_export.ising_int8_feasible,
                "ising_precision": platform_export.ising_precision,
                "ising_multiplier": platform_export.ising_multiplier,
                "qubo_bit_width_feasible": platform_export.qubo_bit_width_feasible,
                "raw_coefficient_min": platform_export.raw_coefficient_min,
                "raw_coefficient_max": platform_export.raw_coefficient_max,
                "raw_coefficient_abs_max": platform_export.raw_coefficient_abs_max,
                "raw_int8_feasible": platform_export.raw_int8_feasible,
                "raw_ising_coefficient_abs_max": platform_export.raw_ising_coefficient_abs_max,
                "raw_qubo_bit_width_feasible": platform_export.raw_qubo_bit_width_feasible,
                "precision_adaption_method": precision_method,
                "qubo_csv_path": platform_export.qubo_csv_path,
                "ising_csv_path": platform_export.ising_csv_path,
            }
        )

    return Q3ExportResult(
        initial_route=[0] + list(initial_route_order) + [0],
        window_exports=window_exports,
        total_windows=len(window_exports),
        int8_feasible_windows=sum(
            1
            for item in window_exports
            if item["int8_feasible"] and item["ising_int8_feasible"] and item["qubo_bit_width_feasible"]
        ),
        max_abs_coefficient=max((float(item["coefficient_abs_max"]) for item in window_exports), default=0.0),
    )
