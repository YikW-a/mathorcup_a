from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from config import CimSolverConfig, ClassicalSolverConfig
from evaluation import evaluate_single_route
from heuristics import (
    SavingsRoute,
    adjust_routes_to_target_k,
    build_capacity_savings_routes,
    minimal_vehicle_count,
)
from q2_tsp import Q2SolveResult, export_q2_qubo_matrix_csv, solve_q2_tsp
from q3_tsp import Q3Config, Q3SolveResult, export_q3_subproblem_matrices, solve_q3_tsp


@dataclass(slots=True)
class Q4Config:
    vehicle_limit: int = 10
    beta: float = 1.0
    q3_window_size: int = 15
    q3_step_size: int = 5
    q3_max_iterations: int = 3


@dataclass(slots=True)
class VehiclePlan:
    vehicle_id: int
    customer_ids: list[int]
    route: list[int]
    load: int
    travel_time: int
    time_window_penalty: int
    total_objective: int
    method: str


@dataclass(slots=True)
class Q4SolveResult:
    selected_nodes: list[int]
    actual_vehicle_count: int
    vehicle_limit: int
    initial_vehicle_count: int
    travel_time: int
    time_window_penalty: int
    vehicle_penalty: int
    total_objective: int
    gamma: int
    vehicle_plans: list[VehiclePlan]
    sensitivity_results: list[dict]


def compute_vehicle_gamma(travel_time: pd.DataFrame, customer_ids: list[int]) -> int:
    customer_matrix = travel_time.loc[customer_ids, customer_ids].to_numpy(dtype=float)
    off_diagonal = customer_matrix[~np.eye(len(customer_ids), dtype=bool)]
    if off_diagonal.size == 0:
        return 0
    return int(round(float(off_diagonal.mean())))


def optimize_single_vehicle_route(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    initial_route_order: list[int],
    backend: str = "sa",
    sa_config: ClassicalSolverConfig | None = None,
    q3_config: Q3Config | None = None,
    sdk_txt_path: str | None = None,
    cim_config: CimSolverConfig | None = None,
) -> tuple[list[int], int, int, str]:
    def fallback_to_initial_order(method: str) -> tuple[list[int], int, int, str]:
        route_order = list(initial_route_order or customer_ids)
        route = [0] + route_order + [0]
        _, travel_cost, penalty_cost = evaluate_single_route(route, nodes, travel_time)
        return route, int(travel_cost), int(penalty_cost), method

    if len(customer_ids) <= 15:
        for _ in range(3):
            try:
                q2_result: Q2SolveResult = solve_q2_tsp(
                    nodes=nodes,
                    travel_time=travel_time,
                    customer_ids=customer_ids,
                    backend=backend,
                    sa_config=sa_config,
                    sdk_txt_path=sdk_txt_path,
                    cim_config=cim_config,
                )
                return (
                    q2_result.route,
                    q2_result.travel_time,
                    q2_result.time_window_penalty,
                    "q2_full_qubo",
                )
            except ValueError as exc:
                if "shapes (0,)" not in str(exc):
                    raise
        return fallback_to_initial_order("q2_full_qubo_fallback_initial")

    for _ in range(3):
        try:
            q3_result: Q3SolveResult = solve_q3_tsp(
                nodes=nodes,
                travel_time=travel_time,
                customer_ids=customer_ids,
                backend=backend,
                initial_route_order=initial_route_order,
                config=q3_config,
                sa_config=sa_config,
                sdk_txt_path=sdk_txt_path,
                cim_config=cim_config,
            )
            return (
                q3_result.route,
                q3_result.travel_time,
                q3_result.time_window_penalty,
                "q3_sliding_window_qubo",
            )
        except ValueError as exc:
            if "shapes (0,)" not in str(exc):
                raise
    return fallback_to_initial_order("q3_sliding_window_qubo_fallback_initial")


def build_target_vehicle_routes(
    customer_ids: list[int],
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    capacity: int,
    beta: float,
    target_k: int,
) -> tuple[list[SavingsRoute], int]:
    initial_routes = build_capacity_savings_routes(
        customer_ids=customer_ids,
        nodes=nodes,
        travel_time=travel_time,
        capacity=capacity,
        beta=beta,
    )
    initial_vehicle_count = len(initial_routes)
    adjusted_routes = adjust_routes_to_target_k(
        routes=initial_routes,
        customer_ids=customer_ids,
        nodes=nodes,
        travel_time=travel_time,
        capacity=capacity,
        k_target=target_k,
    )
    return adjusted_routes, initial_vehicle_count


def solve_q4_vrp(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    capacity: int,
    backend: str = "sa",
    config: Q4Config | None = None,
    sa_config: ClassicalSolverConfig | None = None,
    sdk_txt_path: str | None = None,
    cim_config: CimSolverConfig | None = None,
) -> Q4SolveResult:
    config = config or Q4Config()
    gamma = compute_vehicle_gamma(travel_time, customer_ids)
    k_min = minimal_vehicle_count(customer_ids, nodes, capacity)
    sensitivity_results: list[dict] = []
    best_result: Q4SolveResult | None = None

    for vehicle_limit in range(k_min, config.vehicle_limit + 1):
        routes, initial_vehicle_count = build_target_vehicle_routes(
            customer_ids=customer_ids,
            nodes=nodes,
            travel_time=travel_time,
            capacity=capacity,
            beta=config.beta,
            target_k=vehicle_limit,
        )
        vehicle_plans: list[VehiclePlan] = []
        total_travel = 0
        total_penalty = 0

        for vehicle_idx, route_info in enumerate(routes, start=1):
            q3_config = Q3Config(
                window_size=config.q3_window_size,
                step_size=config.q3_step_size,
                max_iterations=config.q3_max_iterations,
                beta=config.beta,
            )
            vehicle_cim_config = None
            if backend == "cim":
                if cim_config is None:
                    raise ValueError("Q4 cim backend requires cim_config")
                vehicle_cim_config = replace(
                    cim_config,
                    task_name=f"{cim_config.task_name}_k{vehicle_limit}_veh{vehicle_idx}",
                )
            route, travel_cost, penalty_cost, method = optimize_single_vehicle_route(
                nodes=nodes,
                travel_time=travel_time,
                customer_ids=route_info.customers,
                initial_route_order=route_info.customers,
                backend=backend,
                sa_config=sa_config,
                q3_config=q3_config,
                sdk_txt_path=sdk_txt_path,
                cim_config=vehicle_cim_config,
            )
            load = route_info.load
            vehicle_plans.append(
                VehiclePlan(
                    vehicle_id=vehicle_idx,
                    customer_ids=list(route_info.customers),
                    route=route,
                    load=int(load),
                    travel_time=int(travel_cost),
                    time_window_penalty=int(penalty_cost),
                    total_objective=int(travel_cost + penalty_cost),
                    method=method,
                )
            )
            total_travel += int(travel_cost)
            total_penalty += int(penalty_cost)

        actual_vehicle_count = len(vehicle_plans)
        vehicle_penalty = int(gamma * actual_vehicle_count)
        total_objective = int(total_travel + total_penalty + vehicle_penalty)
        sensitivity_entry = {
            "vehicle_limit": int(vehicle_limit),
            "actual_vehicle_count": int(actual_vehicle_count),
            "travel_time": int(total_travel),
            "time_window_penalty": int(total_penalty),
            "vehicle_penalty": int(vehicle_penalty),
            "total_objective": int(total_objective),
            "is_feasible": all(plan.load <= capacity for plan in vehicle_plans),
        }
        sensitivity_results.append(sensitivity_entry)

        current_result = Q4SolveResult(
            selected_nodes=customer_ids,
            actual_vehicle_count=int(actual_vehicle_count),
            vehicle_limit=int(vehicle_limit),
            initial_vehicle_count=int(initial_vehicle_count),
            travel_time=int(total_travel),
            time_window_penalty=int(total_penalty),
            vehicle_penalty=int(vehicle_penalty),
            total_objective=int(total_objective),
            gamma=int(gamma),
            vehicle_plans=vehicle_plans,
            sensitivity_results=[],
        )
        if best_result is None or (
            current_result.total_objective,
            current_result.actual_vehicle_count,
            current_result.travel_time,
        ) < (
            best_result.total_objective,
            best_result.actual_vehicle_count,
            best_result.travel_time,
        ):
            best_result = current_result

    assert best_result is not None
    return Q4SolveResult(
        selected_nodes=best_result.selected_nodes,
        actual_vehicle_count=best_result.actual_vehicle_count,
        vehicle_limit=best_result.vehicle_limit,
        initial_vehicle_count=best_result.initial_vehicle_count,
        travel_time=best_result.travel_time,
        time_window_penalty=best_result.time_window_penalty,
        vehicle_penalty=best_result.vehicle_penalty,
        total_objective=best_result.total_objective,
        gamma=best_result.gamma,
        vehicle_plans=best_result.vehicle_plans,
        sensitivity_results=sensitivity_results,
    )


def export_q4_subproblem_matrices(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    capacity: int,
    export_dir: str | Path,
    config: Q4Config | None = None,
) -> dict:
    config = config or Q4Config()
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    k_min = minimal_vehicle_count(customer_ids, nodes, capacity)
    sensitivity_exports: list[dict] = []

    for vehicle_limit in range(k_min, config.vehicle_limit + 1):
        routes, initial_vehicle_count = build_target_vehicle_routes(
            customer_ids=customer_ids,
            nodes=nodes,
            travel_time=travel_time,
            capacity=capacity,
            beta=config.beta,
            target_k=vehicle_limit,
        )
        vehicle_exports: list[dict] = []
        for vehicle_idx, route_info in enumerate(routes, start=1):
            vehicle_dir = export_dir / f"K_{vehicle_limit:02d}" / f"vehicle_{vehicle_idx:02d}"
            vehicle_dir.mkdir(parents=True, exist_ok=True)
            if len(route_info.customers) <= 15:
                csv_path = vehicle_dir / f"q4_vehicle_{vehicle_idx:02d}_q2.csv"
                export_result = export_q2_qubo_matrix_csv(
                    nodes=nodes,
                    travel_time=travel_time,
                    customer_ids=route_info.customers,
                    csv_path=str(csv_path),
                )
                vehicle_exports.append(
                    {
                        "vehicle_id": vehicle_idx,
                        "customer_ids": route_info.customers,
                        "load": route_info.load,
                        "subproblem_type": "q2_full_qubo",
                        "matrix_shape": list(export_result.matrix_shape),
                        "coefficient_min": export_result.coeff_min,
                        "coefficient_max": export_result.coeff_max,
                        "coefficient_abs_max": export_result.coeff_abs_max,
                        "int8_feasible": export_result.int8_feasible,
                        "ising_coefficient_min": export_result.ising_coeff_min,
                        "ising_coefficient_max": export_result.ising_coeff_max,
                        "ising_coefficient_abs_max": export_result.ising_coeff_abs_max,
                        "ising_int8_feasible": export_result.ising_int8_feasible,
                        "ising_precision": export_result.ising_precision,
                        "ising_multiplier": export_result.ising_multiplier,
                        "qubo_bit_width_feasible": export_result.qubo_bit_width_feasible,
                        "precision_adaption_method": export_result.precision_adaption_method,
                        "qubo_csv_path": export_result.qubo_csv_path,
                        "ising_csv_path": export_result.ising_csv_path,
                    }
                )
            else:
                q3_export = export_q3_subproblem_matrices(
                    nodes=nodes,
                    travel_time=travel_time,
                    customer_ids=route_info.customers,
                    export_dir=vehicle_dir,
                    config=Q3Config(
                        window_size=config.q3_window_size,
                        step_size=config.q3_step_size,
                        max_iterations=config.q3_max_iterations,
                        beta=config.beta,
                    ),
                    initial_route_order=route_info.customers,
                )
                vehicle_exports.append(
                    {
                        "vehicle_id": vehicle_idx,
                        "customer_ids": route_info.customers,
                        "load": route_info.load,
                        "subproblem_type": "q3_sliding_window_qubo",
                        "initial_route": q3_export.initial_route,
                        "window_exports": q3_export.window_exports,
                    }
                )
        sensitivity_exports.append(
            {
                "vehicle_limit": vehicle_limit,
                "initial_vehicle_count": initial_vehicle_count,
                "vehicle_exports": vehicle_exports,
            }
        )

    return {
        "selected_nodes": customer_ids,
        "capacity": capacity,
        "vehicle_limit_max": config.vehicle_limit,
        "total_subproblem_count": int(
            sum(
                len(item["vehicle_exports"])
                if all(vehicle["subproblem_type"] == "q2_full_qubo" for vehicle in item["vehicle_exports"])
                else sum(
                    len(vehicle.get("window_exports", [])) if vehicle["subproblem_type"] == "q3_sliding_window_qubo" else 1
                    for vehicle in item["vehicle_exports"]
                )
                for item in sensitivity_exports
            )
        ),
        "sensitivity_exports": sensitivity_exports,
    }
