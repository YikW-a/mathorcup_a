from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import kaiwu as kw
import numpy as np
import pandas as pd

from config import ClassicalSolverConfig, CimSolverConfig
from evaluation import evaluate_single_route
from kaiwu_backend import create_cim_solver, create_sa_solver


@dataclass(slots=True)
class Q1PenaltyConfig:
    customer_penalty: float = 1000.0
    position_penalty: float = 1000.0


Q1_PLATFORM_INT8_PENALTY = 16.0
INT8_MIN = -128
INT8_MAX = 127


@dataclass(slots=True)
class Q1SolveResult:
    route: list[int]
    route_order: list[int]
    travel_time: int
    objective_value: float
    qubo_value: float
    unsatisfied_count: int
    constraint_values: dict
    x_matrix: list[list[int]]


@dataclass(slots=True)
class Q1ExportResult:
    customer_ids: list[int]
    matrix_shape: tuple[int, int]
    qubo_csv_path: str
    ising_csv_path: str | None
    export_profile: str
    precision_adaption_method: str
    platform_penalties: dict[str, float]
    coefficient_min: float
    coefficient_max: float
    coefficient_abs_max: float
    int8_feasible: bool
    raw_coefficient_min: float
    raw_coefficient_max: float
    raw_coefficient_abs_max: float
    raw_int8_feasible: bool
    ising_coefficient_min: float
    ising_coefficient_max: float
    ising_coefficient_abs_max: float
    ising_int8_feasible: bool
    ising_precision: float
    ising_multiplier: float
    qubo_bit_width_feasible: bool
    raw_ising_coefficient_min: float
    raw_ising_coefficient_max: float
    raw_ising_coefficient_abs_max: float
    raw_ising_int8_feasible: bool
    raw_ising_precision: float
    raw_ising_multiplier: float
    raw_qubo_bit_width_feasible: bool
    scale_factor: float | None = None


def flatten_q1_index(customer_row: int, route_pos: int, n: int) -> int:
    """Map x_(i,p) to a zero-based flattened index.

    The paper uses the 1-based relation k = (i - 1) * n + p.
    In code we store the same order with zero-based indices:
    idx = customer_row * n + route_pos.
    """

    return customer_row * n + route_pos


def estimate_auto_constraint_penalties(
    objective,
    customer_violation,
    position_violation,
    fallback: Q1PenaltyConfig,
) -> Q1PenaltyConfig:
    """Estimate one-hot penalties using Kaiwu's official get_min_penalty helper."""

    try:
        customer_penalty = float(kw.core.get_min_penalty(objective, customer_violation))
        position_penalty = float(kw.core.get_min_penalty(objective, position_violation))
    except Exception:
        return fallback

    if customer_penalty <= 0 or position_penalty <= 0:
        return fallback
    return Q1PenaltyConfig(
        customer_penalty=customer_penalty,
        position_penalty=position_penalty,
    )


def estimate_q1_auto_penalties(
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    fallback: Q1PenaltyConfig | None = None,
) -> Q1PenaltyConfig:
    fallback = fallback or Q1PenaltyConfig()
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
    objective = start_cost + inter_cost + end_cost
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


def build_q1_qubo_matrix(
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    penalties: Q1PenaltyConfig | None = None,
) -> np.ndarray:
    penalties = penalties or Q1PenaltyConfig()
    n = len(customer_ids)
    variable_count = n * n
    qubo_matrix = np.zeros((variable_count, variable_count), dtype=float)

    # H_cost: depot -> first customer, customer -> customer, last customer -> depot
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

    # H1: each position contains exactly one customer.
    for pos in range(n):
        for row in range(n):
            idx = flatten_q1_index(row, pos, n)
            qubo_matrix[idx, idx] -= penalties.position_penalty
        for row in range(n):
            left_idx = flatten_q1_index(row, pos, n)
            for other_row in range(row + 1, n):
                right_idx = flatten_q1_index(other_row, pos, n)
                qubo_matrix[left_idx, right_idx] += 2.0 * penalties.position_penalty

    # H2: each customer appears in exactly one route position.
    for row in range(n):
        for pos in range(n):
            idx = flatten_q1_index(row, pos, n)
            qubo_matrix[idx, idx] -= penalties.customer_penalty
        for pos in range(n):
            left_idx = flatten_q1_index(row, pos, n)
            for other_pos in range(pos + 1, n):
                right_idx = flatten_q1_index(row, other_pos, n)
                qubo_matrix[left_idx, right_idx] += 2.0 * penalties.customer_penalty

    return qubo_matrix


def matrix_precision_stats(qubo_matrix: np.ndarray) -> dict[str, float | bool]:
    if qubo_matrix.size == 0:
        return {
            "coefficient_min": 0.0,
            "coefficient_max": 0.0,
            "coefficient_abs_max": 0.0,
            "int8_feasible": True,
        }
    return {
        "coefficient_min": float(qubo_matrix.min()),
        "coefficient_max": float(qubo_matrix.max()),
        "coefficient_abs_max": float(np.abs(qubo_matrix).max()),
        "int8_feasible": bool((qubo_matrix >= INT8_MIN).all() and (qubo_matrix <= INT8_MAX).all()),
    }


def qubo_to_ising_precision_stats(qubo_matrix: np.ndarray) -> dict[str, float | bool]:
    """Check the precision range after Kaiwu's QUBO-to-Ising conversion.

    The cloud platform accepts a QUBO CSV, but the hardware workflow adapts it
    to an Ising Hamiltonian internally. A QUBO whose entries are already within
    [-128, 127] may still exceed the 8-bit range after this conversion because
    local-field terms accumulate row/column coefficients.
    """

    ising_matrix, _ = kw.conversion.qubo_matrix_to_ising_matrix(np.asarray(qubo_matrix))
    stats = matrix_precision_stats(np.asarray(ising_matrix))
    bit_width = kw.ising.calculate_ising_matrix_bit_width(ising_matrix)
    try:
        kw.qubo.check_qubo_matrix_bit_width(np.asarray(qubo_matrix))
        qubo_bit_width_feasible = True
    except ValueError:
        qubo_bit_width_feasible = False
    return {
        "ising_coefficient_min": float(stats["coefficient_min"]),
        "ising_coefficient_max": float(stats["coefficient_max"]),
        "ising_coefficient_abs_max": float(stats["coefficient_abs_max"]),
        "ising_int8_feasible": bool(stats["int8_feasible"]),
        "ising_precision": float(bit_width["precision"]),
        "ising_multiplier": float(bit_width["multiplier"]),
        "qubo_bit_width_feasible": qubo_bit_width_feasible,
    }


def adapt_q1_matrix_for_platform_int8(
    travel_time: pd.DataFrame,
    customer_ids: list[int],
) -> tuple[np.ndarray, Q1PenaltyConfig, str, float | None]:
    """Build a Q1 matrix that satisfies the cloud platform 8-bit integer range.

    The default high penalties are useful for local SDK solving but produce
    coefficients around +/-2000. For matrix upload we first use a Q1-specific
    penalty calibration chosen so that both the uploaded QUBO and Kaiwu's
    QUBO-to-Ising converted matrix stay within the 8-bit range. If future data
    still exceeds the platform range, fall back to dynamic range compression
    with integer rounding.
    """

    platform_penalties = Q1PenaltyConfig(
        customer_penalty=Q1_PLATFORM_INT8_PENALTY,
        position_penalty=Q1_PLATFORM_INT8_PENALTY,
    )
    platform_matrix = build_q1_qubo_matrix(travel_time, customer_ids, penalties=platform_penalties)
    stats = matrix_precision_stats(platform_matrix)
    platform_matrix = kw.qubo.adjust_qubo_matrix_precision(platform_matrix)
    stats = matrix_precision_stats(platform_matrix)
    ising_stats = qubo_to_ising_precision_stats(platform_matrix)
    if (
        stats["int8_feasible"]
        and ising_stats["ising_int8_feasible"]
        and ising_stats["qubo_bit_width_feasible"]
    ):
        return platform_matrix.astype(int), platform_penalties, "kaiwu_adjust_qubo_matrix_precision", None

    abs_max = max(float(stats["coefficient_abs_max"]), float(ising_stats["ising_coefficient_abs_max"]))
    if abs_max == 0:
        return platform_matrix.astype(int), platform_penalties, "platform_penalty_calibration", None

    scale_factor = INT8_MAX / abs_max
    for _ in range(20):
        compressed = np.rint(platform_matrix * scale_factor)
        compressed = np.clip(compressed, INT8_MIN, INT8_MAX).astype(int)
        compressed = kw.qubo.adjust_qubo_matrix_precision(compressed).astype(int)
        compressed_stats = matrix_precision_stats(compressed)
        compressed_ising_stats = qubo_to_ising_precision_stats(compressed)
        if (
            compressed_stats["int8_feasible"]
            and compressed_ising_stats["ising_int8_feasible"]
            and compressed_ising_stats["qubo_bit_width_feasible"]
        ):
            return compressed, platform_penalties, "dynamic_range_compression_round", float(scale_factor)
        scale_factor *= 0.95

    return compressed, platform_penalties, "dynamic_range_compression_round_nearest", float(scale_factor)


def build_q1_tsp_model(
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    penalties: Q1PenaltyConfig | None = None,
):
    fallback_penalties = penalties or Q1PenaltyConfig()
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
    objective = start_cost + inter_cost + end_cost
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

    return model, x


def decode_q1_route(x_matrix: np.ndarray, customer_ids: list[int]) -> list[int]:
    order: list[int] = []
    for pos in range(x_matrix.shape[1]):
        row = int(np.argmax(x_matrix[:, pos]))
        order.append(customer_ids[row])
    return order


def solve_q1_tsp(
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    backend: str = "sa",
    sdk_txt_path: str | None = None,
    penalties: Q1PenaltyConfig | None = None,
    sa_config: ClassicalSolverConfig | None = None,
    cim_config: CimSolverConfig | None = None,
) -> Q1SolveResult:
    model, x = build_q1_tsp_model(travel_time, customer_ids, penalties=penalties)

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
    route_order = decode_q1_route(np.array(x_val, dtype=int), customer_ids)
    route = [0] + route_order + [0]
    _, travel_cost, _ = evaluate_single_route(route, nodes, travel_time)
    objective_value = float(kw.core.get_val(model.objective, sol_dict))

    return Q1SolveResult(
        route=route,
        route_order=route_order,
        travel_time=travel_cost,
        objective_value=objective_value,
        qubo_value=float(qubo_val),
        unsatisfied_count=int(unsatisfied_count),
        constraint_values=constraint_values,
        x_matrix=np.array(x_val, dtype=int).tolist(),
    )


def export_q1_qubo_matrix_csv(
    travel_time: pd.DataFrame,
    customer_ids: list[int],
    csv_path: str,
    penalties: Q1PenaltyConfig | None = None,
    platform_int8: bool = True,
) -> Q1ExportResult:
    raw_mat = build_q1_qubo_matrix(travel_time, customer_ids, penalties=penalties)
    raw_stats = matrix_precision_stats(raw_mat)
    raw_ising_stats = qubo_to_ising_precision_stats(raw_mat)
    if platform_int8:
        auto_penalties = estimate_q1_auto_penalties(
            travel_time=travel_time,
            customer_ids=customer_ids,
            fallback=penalties or Q1PenaltyConfig(),
        )
        auto_matrix = build_q1_qubo_matrix(travel_time, customer_ids, penalties=auto_penalties)
        auto_matrix = kw.qubo.adjust_qubo_matrix_precision(auto_matrix).astype(int)
        auto_stats = matrix_precision_stats(auto_matrix)
        auto_ising_stats = qubo_to_ising_precision_stats(auto_matrix)
        if (
            auto_stats["int8_feasible"]
            and auto_ising_stats["ising_int8_feasible"]
            and auto_ising_stats["qubo_bit_width_feasible"]
        ):
            qubo_mat = auto_matrix
            export_penalties = auto_penalties
            method = "kaiwu_get_min_penalty_then_kaiwu_adjust_qubo_matrix_precision"
            scale_factor = None
        else:
            qubo_mat, export_penalties, method, scale_factor = adapt_q1_matrix_for_platform_int8(
                travel_time=travel_time,
                customer_ids=customer_ids,
            )
            method = f"fallback_manual_{method}"
        export_profile = "platform_int8"
    else:
        export_penalties = penalties or Q1PenaltyConfig()
        qubo_mat = raw_mat
        method = "raw_no_precision_adaption"
        scale_factor = None
        export_profile = "raw"

    adapted_stats = matrix_precision_stats(qubo_mat)
    adapted_ising_stats = qubo_to_ising_precision_stats(qubo_mat)
    csv_target = Path(csv_path)
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(qubo_mat).to_csv(csv_target, index=False, header=False)

    ising_csv_path: str | None = None
    if platform_int8:
        ising_matrix, _ = kw.conversion.qubo_matrix_to_ising_matrix(qubo_mat)
        ising_matrix = kw.ising.adjust_ising_matrix_precision(ising_matrix).astype(int)
        ising_target = csv_target.with_name(csv_target.stem.replace("qubo", "ising") + "_ising.csv")
        pd.DataFrame(ising_matrix).to_csv(ising_target, index=False, header=False)
        ising_csv_path = str(ising_target)

    return Q1ExportResult(
        customer_ids=customer_ids,
        matrix_shape=(int(qubo_mat.shape[0]), int(qubo_mat.shape[1])),
        qubo_csv_path=str(csv_target),
        ising_csv_path=ising_csv_path,
        export_profile=export_profile,
        precision_adaption_method=method,
        platform_penalties={
            "customer_penalty": float(export_penalties.customer_penalty),
            "position_penalty": float(export_penalties.position_penalty),
        },
        coefficient_min=float(adapted_stats["coefficient_min"]),
        coefficient_max=float(adapted_stats["coefficient_max"]),
        coefficient_abs_max=float(adapted_stats["coefficient_abs_max"]),
        int8_feasible=bool(adapted_stats["int8_feasible"]),
        raw_coefficient_min=float(raw_stats["coefficient_min"]),
        raw_coefficient_max=float(raw_stats["coefficient_max"]),
        raw_coefficient_abs_max=float(raw_stats["coefficient_abs_max"]),
        raw_int8_feasible=bool(raw_stats["int8_feasible"]),
        ising_coefficient_min=float(adapted_ising_stats["ising_coefficient_min"]),
        ising_coefficient_max=float(adapted_ising_stats["ising_coefficient_max"]),
        ising_coefficient_abs_max=float(adapted_ising_stats["ising_coefficient_abs_max"]),
        ising_int8_feasible=bool(adapted_ising_stats["ising_int8_feasible"]),
        ising_precision=float(adapted_ising_stats["ising_precision"]),
        ising_multiplier=float(adapted_ising_stats["ising_multiplier"]),
        qubo_bit_width_feasible=bool(adapted_ising_stats["qubo_bit_width_feasible"]),
        raw_ising_coefficient_min=float(raw_ising_stats["ising_coefficient_min"]),
        raw_ising_coefficient_max=float(raw_ising_stats["ising_coefficient_max"]),
        raw_ising_coefficient_abs_max=float(raw_ising_stats["ising_coefficient_abs_max"]),
        raw_ising_int8_feasible=bool(raw_ising_stats["ising_int8_feasible"]),
        raw_ising_precision=float(raw_ising_stats["ising_precision"]),
        raw_ising_multiplier=float(raw_ising_stats["ising_multiplier"]),
        raw_qubo_bit_width_feasible=bool(raw_ising_stats["qubo_bit_width_feasible"]),
        scale_factor=scale_factor,
    )
