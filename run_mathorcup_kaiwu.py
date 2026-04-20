from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CimSolverConfig
from data import load_problem_data
from evaluation import evaluate_single_route
from io_utils import dump_json, dump_markdown
from q1_tsp import Q1SolveResult, export_q1_qubo_matrix_csv, solve_q1_tsp
from q2_tsp import Q2ExportResult, Q2SolveResult, export_q2_qubo_matrix_csv, solve_q2_tsp
from q3_tsp import Q3Config, Q3SolveResult, export_q3_subproblem_matrices, solve_q3_tsp
from q4_vrp import Q4Config, Q4SolveResult, export_q4_subproblem_matrices, solve_q4_vrp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MathorCup A KaiwuSDK framework")
    parser.add_argument("--question", choices=["q1", "q2", "q3", "q4"], required=True)
    parser.add_argument("--backend", choices=["auto", "sa", "cim", "matrix"], default="auto")
    parser.add_argument("--with-cim", action="store_true")
    parser.add_argument("--excel", default="参考算例.xlsx")
    parser.add_argument("--sdk-txt", default="sdk.txt")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--subset-size", type=int, default=15)
    parser.add_argument("--task-name", default="")
    parser.add_argument("--project-no", default=None)
    parser.add_argument("--task-mode", default="quota")
    parser.add_argument("--sample-number", type=int, default=10)
    parser.add_argument("--precision-bits", type=int, default=8)
    parser.add_argument("--checkpoint-dir", default="./tmp")
    parser.add_argument("--qubo-csv", default="")
    parser.add_argument("--sa-runs", type=int, default=20)
    return parser


def render_q1_output(result: Q1SolveResult, visits_payload: list[dict]) -> dict:
    return {
        "route": result.route,
        "route_order": result.route_order,
        "travel_time": result.travel_time,
        "objective_value": result.objective_value,
        "qubo_value": result.qubo_value,
        "unsatisfied_count": result.unsatisfied_count,
        "constraint_values": result.constraint_values,
        "x_matrix": result.x_matrix,
        "customer_visits": visits_payload,
    }


def render_q2_output(result: Q2SolveResult, visits_payload: list[dict]) -> dict:
    return {
        "selected_nodes": result.selected_nodes,
        "route": result.route,
        "route_order": result.route_order,
        "travel_time": result.travel_time,
        "time_window_penalty": result.time_window_penalty,
        "total_objective": result.total_objective,
        "approximate_objective_value": result.approximate_objective_value,
        "qubo_value": result.qubo_value,
        "unsatisfied_count": result.unsatisfied_count,
        "constraint_values": result.constraint_values,
        "x_matrix": result.x_matrix,
        "position_expectation_time": result.position_expectation_time,
        "position_penalty_matrix": result.position_penalty_matrix,
        "customer_visits": visits_payload,
    }


def render_q3_output(result: Q3SolveResult, visits_payload: list[dict]) -> dict:
    return {
        "selected_nodes": result.selected_nodes,
        "initial_route": result.initial_route,
        "route": result.route,
        "route_order": result.route_order,
        "initial_travel_time": result.initial_travel_time,
        "initial_time_window_penalty": result.initial_time_window_penalty,
        "initial_total_objective": result.initial_total_objective,
        "travel_time": result.travel_time,
        "time_window_penalty": result.time_window_penalty,
        "total_objective": result.total_objective,
        "iterations_completed": result.iterations_completed,
        "accepted_window_moves": result.accepted_window_moves,
        "window_size": result.window_size,
        "step_size": result.step_size,
        "initial_method": result.initial_method,
        "window_history": result.window_history,
        "iteration_history": result.iteration_history,
        "customer_visits": visits_payload,
    }


def render_q4_output(result: Q4SolveResult) -> dict:
    return {
        "selected_nodes": result.selected_nodes,
        "actual_vehicle_count": result.actual_vehicle_count,
        "vehicle_limit": result.vehicle_limit,
        "initial_vehicle_count": result.initial_vehicle_count,
        "travel_time": result.travel_time,
        "time_window_penalty": result.time_window_penalty,
        "vehicle_penalty": result.vehicle_penalty,
        "total_objective": result.total_objective,
        "gamma": result.gamma,
        "vehicle_plans": [
            {
                "vehicle_id": plan.vehicle_id,
                "customer_ids": plan.customer_ids,
                "route": plan.route,
                "load": plan.load,
                "travel_time": plan.travel_time,
                "time_window_penalty": plan.time_window_penalty,
                "total_objective": plan.total_objective,
                "method": plan.method,
            }
            for plan in result.vehicle_plans
        ],
        "sensitivity_results": result.sensitivity_results,
    }


def route_to_text(route: list[int]) -> str:
    return " -> ".join(str(node) for node in route)


def determine_execution_plan(backend: str, with_cim: bool) -> tuple[bool, bool, bool]:
    if backend == "auto":
        return True, True, with_cim
    if backend == "sa":
        return True, False, False
    if backend == "matrix":
        return False, True, False
    if backend == "cim":
        return False, False, True
    raise ValueError(f"unsupported backend: {backend}")


def get_question_output_dir(root_output_dir: Path, question: str) -> Path:
    question_dir = root_output_dir / question
    question_dir.mkdir(parents=True, exist_ok=True)
    return question_dir


def q1_result_sort_key(result: Q1SolveResult) -> tuple[int, float, float]:
    return (
        int(result.unsatisfied_count),
        float(result.travel_time),
        float(result.qubo_value),
    )


def q2_result_sort_key(result: Q2SolveResult) -> tuple[int, int, int, float]:
    return (
        int(result.unsatisfied_count),
        int(result.total_objective),
        int(result.travel_time),
        float(result.qubo_value),
    )


def q3_result_sort_key(result: Q3SolveResult) -> tuple[int, int, int]:
    return (
        int(result.total_objective),
        int(result.travel_time),
        -int(result.accepted_window_moves),
    )


def q4_result_sort_key(result: Q4SolveResult) -> tuple[int, int, int]:
    return (
        int(result.total_objective),
        int(result.actual_vehicle_count),
        int(result.travel_time),
    )


def render_progress_bar(current: int, total: int, width: int = 24) -> str:
    if total <= 0:
        total = 1
    current = max(0, min(current, total))
    filled = int(width * current / total)
    return f"[{'#' * filled}{'-' * (width - filled)}] {current}/{total}"


def print_progress(label: str, current: int, total: int, extra: str = "") -> None:
    bar = render_progress_bar(current, total)
    suffix = f" {extra}" if extra else ""
    sys.stdout.write(f"\r{label} {bar}{suffix}")
    if current >= total:
        sys.stdout.write("\n")
    sys.stdout.flush()


def run_q1_sa_best_of_n(
    nodes,
    travel_time,
    customer_ids: list[int],
    sa_runs: int,
) -> tuple[Q1SolveResult, list[dict]]:
    if sa_runs <= 0:
        raise ValueError("--sa-runs must be positive")

    history: list[dict] = []
    best_result: Q1SolveResult | None = None

    for run_idx in range(1, sa_runs + 1):
        result = solve_q1_tsp(
            nodes=nodes,
            travel_time=travel_time,
            customer_ids=customer_ids,
            backend="sa",
        )
        history.append(
            {
                "run_index": run_idx,
                "route": result.route,
                "travel_time": result.travel_time,
                "objective_value": result.objective_value,
                "qubo_value": result.qubo_value,
                "unsatisfied_count": result.unsatisfied_count,
            }
        )
        if best_result is None or q1_result_sort_key(result) < q1_result_sort_key(best_result):
            best_result = result
        best_travel = best_result.travel_time if best_result is not None else result.travel_time
        print_progress("Q1 SA", run_idx, sa_runs, extra=f"best_travel={best_travel}")

    assert best_result is not None
    return best_result, history


def run_q2_sa_best_of_n(
    nodes,
    travel_time,
    customer_ids: list[int],
    sa_runs: int,
) -> tuple[Q2SolveResult, list[dict]]:
    if sa_runs <= 0:
        raise ValueError("--sa-runs must be positive")

    history: list[dict] = []
    best_result: Q2SolveResult | None = None

    for run_idx in range(1, sa_runs + 1):
        result = solve_q2_tsp(
            nodes=nodes,
            travel_time=travel_time,
            customer_ids=customer_ids,
            backend="sa",
        )
        history.append(
            {
                "run_index": run_idx,
                "route": result.route,
                "travel_time": result.travel_time,
                "time_window_penalty": result.time_window_penalty,
                "total_objective": result.total_objective,
                "approximate_objective_value": result.approximate_objective_value,
                "qubo_value": result.qubo_value,
                "unsatisfied_count": result.unsatisfied_count,
            }
        )
        if best_result is None or q2_result_sort_key(result) < q2_result_sort_key(best_result):
            best_result = result
        best_total = best_result.total_objective if best_result is not None else result.total_objective
        print_progress("Q2 SA", run_idx, sa_runs, extra=f"best_total={best_total}")

    assert best_result is not None
    return best_result, history


def run_q3_sa_best_of_n(
    nodes,
    travel_time,
    customer_ids: list[int],
    sa_runs: int,
) -> tuple[Q3SolveResult, list[dict]]:
    if sa_runs <= 0:
        raise ValueError("--sa-runs must be positive")

    history: list[dict] = []
    best_result: Q3SolveResult | None = None

    for run_idx in range(1, sa_runs + 1):
        result = solve_q3_tsp(
            nodes=nodes,
            travel_time=travel_time,
            customer_ids=customer_ids,
            backend="sa",
            config=Q3Config(),
        )
        history.append(
            {
                "run_index": run_idx,
                "route": result.route,
                "travel_time": result.travel_time,
                "time_window_penalty": result.time_window_penalty,
                "total_objective": result.total_objective,
                "iterations_completed": result.iterations_completed,
                "accepted_window_moves": result.accepted_window_moves,
            }
        )
        if best_result is None or q3_result_sort_key(result) < q3_result_sort_key(best_result):
            best_result = result
        best_total = best_result.total_objective if best_result is not None else result.total_objective
        print_progress("Q3 SA", run_idx, sa_runs, extra=f"best_total={best_total}")

    assert best_result is not None
    return best_result, history


def run_q4_sa_best_of_n(
    nodes,
    travel_time,
    customer_ids: list[int],
    capacity: int,
    sa_runs: int,
) -> tuple[Q4SolveResult, list[dict]]:
    if sa_runs <= 0:
        raise ValueError("--sa-runs must be positive")

    history: list[dict] = []
    best_result: Q4SolveResult | None = None

    for run_idx in range(1, sa_runs + 1):
        try:
            result = solve_q4_vrp(
                nodes=nodes,
                travel_time=travel_time,
                customer_ids=customer_ids,
                capacity=capacity,
                backend="sa",
                config=Q4Config(),
            )
        except Exception as exc:  # Keep long best-of-N runs alive if one stochastic run fails.
            best_total = best_result.total_objective if best_result is not None else "NA"
            history.append(
                {
                    "run_index": run_idx,
                    "status": "failed",
                    "error": repr(exc),
                }
            )
            print_progress(
                "Q4 SA",
                run_idx,
                sa_runs,
                extra=f"failed={type(exc).__name__} best_total={best_total}",
            )
            continue
        history.append(
            {
                "run_index": run_idx,
                "status": "ok",
                "actual_vehicle_count": result.actual_vehicle_count,
                "travel_time": result.travel_time,
                "time_window_penalty": result.time_window_penalty,
                "vehicle_penalty": result.vehicle_penalty,
                "total_objective": result.total_objective,
            }
        )
        if best_result is None or q4_result_sort_key(result) < q4_result_sort_key(best_result):
            best_result = result
        best_total = best_result.total_objective if best_result is not None else result.total_objective
        print_progress("Q4 SA", run_idx, sa_runs, extra=f"best_total={best_total}")

    if best_result is None:
        raise RuntimeError("all Q4 SA runs failed; see q4_sa_history output for error details")
    return best_result, history


def build_q1_paper_ready_payload(
    result: Q1SolveResult,
    backend: str,
    customer_ids: list[int],
    visits_payload: list[dict],
    time_window_penalty: int,
    sa_runs: int | None = None,
) -> dict:
    route_text = route_to_text(result.route)
    route_order_text = " -> ".join(str(node) for node in result.route_order)
    is_feasible = result.unsatisfied_count == 0
    customer_visit_table = [
        {
            "visit_order": visit_idx,
            "customer_id": item["customer_id"],
            "start_time": item["start_time"],
            "early_violation": item["early_violation"],
            "late_violation": item["late_violation"],
            "time_window_penalty": item["penalty"],
        }
        for visit_idx, item in enumerate(visits_payload, start=1)
    ]
    return {
        "question_title": "问题一：无约束单车辆路径规划",
        "backend": backend,
        "customer_set_text": f"1~{len(customer_ids)}",
        "route_text": route_text,
        "route_order_text": route_order_text,
        "is_feasible": is_feasible,
        "summary_sentence": (
            f"问题一在前 {len(customer_ids)} 个客户上得到一条"
            f"{'满足全部硬约束' if is_feasible else '存在约束违反'}的单车路径，"
            f"路线为 {route_text}，总运输时间为 {result.travel_time}，"
            f"QUBO 能量值为 {result.qubo_value:.0f}，未满足约束数为 {result.unsatisfied_count}"
            f"{f'，该结果来自 {sa_runs} 次模拟退火重复求解中的最优解' if sa_runs else ''}。"
        ),
        "core_metrics": {
            "customer_count": len(customer_ids),
            "qubo_variable_count": len(customer_ids) ** 2,
            "travel_time": result.travel_time,
            "qubo_value": result.qubo_value,
            "objective_value": result.objective_value,
            "unsatisfied_count": result.unsatisfied_count,
            "time_window_penalty_for_reference": time_window_penalty,
            "sa_runs": sa_runs,
        },
        "table_row": {
            "question": "Q1",
            "backend": backend,
            "customer_set": f"1~{len(customer_ids)}",
            "best_route": route_text,
            "travel_time": result.travel_time,
            "qubo_variables": len(customer_ids) ** 2,
            "qubo_energy": result.qubo_value,
            "unsatisfied_count": result.unsatisfied_count,
            "is_feasible": "是" if is_feasible else "否",
        },
        "suggested_table_columns": [
            "question",
            "backend",
            "customer_set",
            "best_route",
            "travel_time",
            "qubo_variables",
            "qubo_energy",
            "unsatisfied_count",
            "is_feasible",
        ],
        "customer_visit_table": customer_visit_table,
        "customer_visit_table_columns": [
            "visit_order",
            "customer_id",
            "start_time",
            "early_violation",
            "late_violation",
            "time_window_penalty",
        ],
    }


def build_q1_matrix_paper_ready_payload(export_result) -> dict:
    return {
        "question_title": "问题一：QUBO矩阵导出",
        "summary_sentence": (
            f"已按问题一目标模型导出维度为 {export_result.matrix_shape[0]} x {export_result.matrix_shape[1]} "
            f"的 QUBO 系数矩阵，当前导出配置为 {export_result.export_profile}，"
            f"QUBO 系数范围为 [{export_result.coefficient_min:.0f}, {export_result.coefficient_max:.0f}]，"
            f"转 Ising 后系数范围为 "
            f"[{export_result.ising_coefficient_min:.1f}, {export_result.ising_coefficient_max:.1f}]，"
            f"官方位宽校验为 {'通过' if export_result.qubo_bit_width_feasible else '未通过'}，"
            f"{'满足' if export_result.int8_feasible and export_result.ising_int8_feasible and export_result.qubo_bit_width_feasible else '不满足'}"
            "平台 8bit INT [-128,127] 要求。"
        ),
        "precision_note": (
            "Q1 的 SDK 求解仍使用理论惩罚参数；平台 CSV 默认使用低惩罚校准方式，"
            "并使用 Kaiwu 官方 adjust_qubo_matrix_precision/check_qubo_matrix_bit_width "
            "校验上传 QUBO 以及 QUBO->Ising 后的 8bit 位宽，"
            "同时导出一份可在平台选择 Ising 类型上传的 Ising CSV。"
        ),
        "table_row": {
            "question": "Q1",
            "customer_set": f"1~{len(export_result.customer_ids)}",
            "qubo_matrix_shape": f"{export_result.matrix_shape[0]} x {export_result.matrix_shape[1]}",
            "qubo_csv_path": export_result.qubo_csv_path,
            "ising_csv_path": export_result.ising_csv_path,
            "export_profile": export_result.export_profile,
            "precision_adaption_method": export_result.precision_adaption_method,
            "coefficient_min": export_result.coefficient_min,
            "coefficient_max": export_result.coefficient_max,
            "coefficient_abs_max": export_result.coefficient_abs_max,
            "int8_feasible": "是" if export_result.int8_feasible else "否",
            "ising_coefficient_abs_max": export_result.ising_coefficient_abs_max,
            "ising_int8_feasible": "是" if export_result.ising_int8_feasible else "否",
            "ising_precision": export_result.ising_precision,
            "ising_multiplier": export_result.ising_multiplier,
            "qubo_bit_width_feasible": "是" if export_result.qubo_bit_width_feasible else "否",
            "raw_coefficient_abs_max": export_result.raw_coefficient_abs_max,
            "raw_int8_feasible": "是" if export_result.raw_int8_feasible else "否",
            "raw_ising_coefficient_abs_max": export_result.raw_ising_coefficient_abs_max,
            "raw_ising_int8_feasible": "是" if export_result.raw_ising_int8_feasible else "否",
        },
        "suggested_table_columns": [
            "question",
            "customer_set",
            "qubo_matrix_shape",
            "qubo_csv_path",
            "ising_csv_path",
            "export_profile",
            "precision_adaption_method",
            "coefficient_abs_max",
            "int8_feasible",
            "ising_coefficient_abs_max",
            "ising_int8_feasible",
            "qubo_bit_width_feasible",
        ],
    }


def build_q2_paper_ready_payload(
    result: Q2SolveResult,
    backend: str,
    visits_payload: list[dict],
    sa_runs: int | None = None,
) -> dict:
    route_text = route_to_text(result.route)
    is_feasible = result.unsatisfied_count == 0
    customer_visit_table = [
        {
            "customer_id": item["customer_id"],
            "start_time": item["start_time"],
            "time_window": f"[{item['window_lower']}, {item['window_upper']}]",
            "early_violation": item["early_violation"],
            "late_violation": item["late_violation"],
            "time_window_penalty": item["penalty"],
        }
        for item in visits_payload
    ]
    return {
        "question_title": "问题二：带时间窗惩罚的单车辆路径规划",
        "backend": backend,
        "selected_nodes_text": f"{result.selected_nodes[0]}~{result.selected_nodes[-1]}",
        "route_text": route_text,
        "summary_sentence": (
            f"问题二在前 {len(result.selected_nodes)} 个客户上得到一条"
            f"{'满足全部硬约束' if is_feasible else '存在约束违反'}的单车路径，"
            f"路线为 {route_text}，总运输时间为 {result.travel_time}，"
            f"精确时间窗惩罚为 {result.time_window_penalty}，综合目标值为 {result.total_objective}"
            f"{f'，该结果来自 {sa_runs} 次模拟退火重复求解中的最优解' if sa_runs else ''}。"
        ),
        "core_metrics": {
            "customer_count": len(result.selected_nodes),
            "qubo_variable_count": len(result.selected_nodes) ** 2,
            "travel_time": result.travel_time,
            "time_window_penalty": result.time_window_penalty,
            "total_objective": result.total_objective,
            "approximate_objective_value": result.approximate_objective_value,
            "qubo_value": result.qubo_value,
            "unsatisfied_count": result.unsatisfied_count,
            "sa_runs": sa_runs,
        },
        "table_row": {
            "question": "Q2",
            "backend": backend,
            "selected_nodes": f"{result.selected_nodes[0]}~{result.selected_nodes[-1]}",
            "best_route": route_text,
            "travel_time": result.travel_time,
            "time_window_penalty": result.time_window_penalty,
            "total_objective": result.total_objective,
            "unsatisfied_count": result.unsatisfied_count,
            "is_feasible": "是" if is_feasible else "否",
        },
        "customer_visit_table": customer_visit_table,
    }


def build_q2_matrix_paper_ready_payload(export_result: Q2ExportResult) -> dict:
    return {
        "question_title": "问题二：QUBO矩阵导出",
        "summary_sentence": (
            f"已按问题二近似时间窗 QUBO 模型导出维度为 "
            f"{export_result.matrix_shape[0]} x {export_result.matrix_shape[1]} 的系数矩阵，"
            f"QUBO 系数范围为 [{export_result.coeff_min:.0f}, {export_result.coeff_max:.0f}]，"
            f"转 Ising 后系数范围为 [{export_result.ising_coeff_min:.0f}, {export_result.ising_coeff_max:.0f}]，"
            f"官方位宽校验为 {'通过' if export_result.qubo_bit_width_feasible else '未通过'}。"
        ),
        "table_row": {
            "question": "Q2",
            "selected_nodes": f"{export_result.customer_ids[0]}~{export_result.customer_ids[-1]}",
            "qubo_matrix_shape": f"{export_result.matrix_shape[0]} x {export_result.matrix_shape[1]}",
            "qubo_csv_path": export_result.qubo_csv_path,
            "ising_csv_path": export_result.ising_csv_path,
            "precision_adaption_method": export_result.precision_adaption_method,
            "coefficient_abs_max": export_result.coeff_abs_max,
            "int8_feasible": "是" if export_result.int8_feasible else "否",
            "ising_coefficient_abs_max": export_result.ising_coeff_abs_max,
            "ising_precision": export_result.ising_precision,
            "ising_multiplier": export_result.ising_multiplier,
            "qubo_bit_width_feasible": "是" if export_result.qubo_bit_width_feasible else "否",
        },
    }


def build_q3_matrix_paper_ready_payload(matrix_payload: dict) -> dict:
    window_exports = matrix_payload["window_exports"]
    return {
        "question_title": "问题三：滑动窗口子问题矩阵导出",
        "summary_sentence": (
            f"问题三已基于初始路径导出 {matrix_payload['total_windows']} 个滑动窗口子问题矩阵，"
            f"其中通过平台 8bit 位宽校验的窗口数为 {matrix_payload['int8_feasible_windows']}，"
            f"最大绝对系数为 {matrix_payload['max_abs_coefficient']:.2f}。"
        ),
        "core_metrics": {
            "initial_route": route_to_text(matrix_payload["initial_route"]),
            "total_windows": matrix_payload["total_windows"],
            "int8_feasible_windows": matrix_payload["int8_feasible_windows"],
            "max_abs_coefficient": matrix_payload["max_abs_coefficient"],
        },
        "platform_checklist": [
            "按 window_index 顺序上传子问题矩阵。",
            "平台矩阵类型选 QUBO 时上传 qubo_csv_path。",
            "平台矩阵类型选 Ising 时上传 ising_csv_path。",
            "所有窗口均已调用 Kaiwu 官方精度适配与位宽校验。",
        ],
        "subproblem_table_columns": [
            "window_index",
            "start",
            "end",
            "anchor_prev",
            "anchor_next",
            "matrix_shape",
            "coefficient_abs_max",
            "int8_feasible",
            "ising_coefficient_abs_max",
            "qubo_bit_width_feasible",
            "qubo_csv_path",
            "ising_csv_path",
        ],
        "subproblem_table": [
            {
                "window_index": item["window_index"],
                "start": item["start"],
                "end": item["end"],
                "anchor_prev": item["anchor_prev"],
                "anchor_next": item["anchor_next"],
                "matrix_shape": f"{item['matrix_shape'][0]} x {item['matrix_shape'][1]}",
                "coefficient_abs_max": item["coefficient_abs_max"],
                "int8_feasible": "是" if item["int8_feasible"] else "否",
                "ising_coefficient_abs_max": item["ising_coefficient_abs_max"],
                "qubo_bit_width_feasible": "是" if item["qubo_bit_width_feasible"] else "否",
                "qubo_csv_path": item["qubo_csv_path"],
                "ising_csv_path": item["ising_csv_path"],
            }
            for item in window_exports
        ],
    }


def build_q4_matrix_paper_ready_payload(matrix_payload: dict) -> dict:
    sensitivity_exports = matrix_payload["sensitivity_exports"]
    vehicle_rows: list[dict] = []
    int8_ok = 0
    total_subproblems = 0
    max_abs = 0.0
    for sensitivity in sensitivity_exports:
        for vehicle in sensitivity["vehicle_exports"]:
            if vehicle["subproblem_type"] == "q2_full_qubo":
                total_subproblems += 1
                max_abs = max(max_abs, float(vehicle["coefficient_abs_max"]))
                if (
                    vehicle["int8_feasible"]
                    and vehicle.get("ising_int8_feasible", False)
                    and vehicle.get("qubo_bit_width_feasible", False)
                ):
                    int8_ok += 1
                vehicle_rows.append(
                    {
                        "vehicle_limit": sensitivity["vehicle_limit"],
                        "vehicle_id": vehicle["vehicle_id"],
                        "subproblem_type": vehicle["subproblem_type"],
                        "load": vehicle["load"],
                        "matrix_or_windows": f"{vehicle['matrix_shape'][0]} x {vehicle['matrix_shape'][1]}",
                        "coefficient_abs_max": vehicle["coefficient_abs_max"],
                        "int8_feasible": "是" if vehicle["int8_feasible"] else "否",
                        "qubo_bit_width_feasible": "是" if vehicle.get("qubo_bit_width_feasible") else "否",
                        "qubo_csv_path": vehicle.get("qubo_csv_path"),
                        "ising_csv_path": vehicle.get("ising_csv_path"),
                    }
                )
            else:
                total_subproblems += len(vehicle["window_exports"])
                for item in vehicle["window_exports"]:
                    max_abs = max(max_abs, float(item["coefficient_abs_max"]))
                    if item["int8_feasible"] and item["ising_int8_feasible"] and item["qubo_bit_width_feasible"]:
                        int8_ok += 1
                vehicle_rows.append(
                    {
                        "vehicle_limit": sensitivity["vehicle_limit"],
                        "vehicle_id": vehicle["vehicle_id"],
                        "subproblem_type": vehicle["subproblem_type"],
                        "load": vehicle["load"],
                        "matrix_or_windows": f"{len(vehicle['window_exports'])} windows",
                        "coefficient_abs_max": max(
                            float(item["coefficient_abs_max"]) for item in vehicle["window_exports"]
                        ) if vehicle["window_exports"] else 0.0,
                        "int8_feasible": (
                            "是"
                            if all(
                                item["int8_feasible"]
                                and item["ising_int8_feasible"]
                                and item["qubo_bit_width_feasible"]
                                for item in vehicle["window_exports"]
                            )
                            else "否"
                        ),
                        "qubo_bit_width_feasible": (
                            "是"
                            if all(item["qubo_bit_width_feasible"] for item in vehicle["window_exports"])
                            else "否"
                        ),
                    }
                )
    return {
        "question_title": "问题四：分车子问题矩阵导出",
        "summary_sentence": (
            f"问题四已按不同车辆数限制导出分解子问题矩阵，共 {total_subproblems} 个子问题，"
            f"其中通过平台 8bit 位宽校验的子问题数为 {int8_ok}，最大绝对系数为 {max_abs:.2f}。"
        ),
        "core_metrics": {
            "capacity": matrix_payload["capacity"],
            "vehicle_limit_max": matrix_payload["vehicle_limit_max"],
            "total_subproblem_count": total_subproblems,
            "int8_feasible_subproblem_count": int8_ok,
            "max_abs_coefficient": max_abs,
        },
        "platform_checklist": [
            "先按 vehicle_limit 分类查看各车辆子问题。",
            "小规模车辆子问题直接上传对应 q2_full_qubo CSV。",
            "q3_sliding_window_qubo 需要按窗口顺序逐个上传。",
            "平台类型选 QUBO 时上传 qubo_csv_path；平台类型选 Ising 时上传 ising_csv_path。",
        ],
        "subproblem_table_columns": [
            "vehicle_limit",
            "vehicle_id",
            "subproblem_type",
            "load",
            "matrix_or_windows",
            "coefficient_abs_max",
            "int8_feasible",
            "qubo_bit_width_feasible",
        ],
        "subproblem_table": vehicle_rows,
    }


def build_q3_paper_ready_payload(
    result: Q3SolveResult,
    visits_payload: list[dict],
    sa_runs: int | None = None,
) -> dict:
    iteration_table = [
        {
            "iteration": item["iteration"],
            "travel_time": item["travel_time"],
            "time_window_penalty": item["time_window_penalty"],
            "total_objective": item["total_objective"],
            "accepted_window_moves": item["accepted_window_moves"],
        }
        for item in result.iteration_history
    ]
    return {
        "question_title": "问题三：大规模单车辆路径规划",
        "route_text": route_to_text(result.route),
        "summary_sentence": (
            f"问题三采用“改进节约初解 + 滑动窗口 QUBO 局部优化”后，得到完整 50 客户单车路径 "
            f"{route_to_text(result.route)}，总运输时间为 {result.travel_time}，"
            f"总时间窗惩罚为 {result.time_window_penalty}，综合目标值为 {result.total_objective}，"
            f"共完成 {result.iterations_completed} 轮窗口滑动，接受 {result.accepted_window_moves} 次窗口改进"
            f"{f'，该结果来自 {sa_runs} 次独立 SA 运行中的最优解' if sa_runs else ''}。"
        ),
        "table_row": {
            "question": "Q3",
            "initial_total_objective": result.initial_total_objective,
            "best_route": route_to_text(result.route),
            "travel_time": result.travel_time,
            "time_window_penalty": result.time_window_penalty,
            "total_objective": result.total_objective,
            "iterations_completed": result.iterations_completed,
            "accepted_window_moves": result.accepted_window_moves,
        },
        "core_metrics": {
            "customer_count": len(result.selected_nodes),
            "window_size": result.window_size,
            "step_size": result.step_size,
            "initial_travel_time": result.initial_travel_time,
            "initial_time_window_penalty": result.initial_time_window_penalty,
            "initial_total_objective": result.initial_total_objective,
            "travel_time": result.travel_time,
            "time_window_penalty": result.time_window_penalty,
            "total_objective": result.total_objective,
            "iterations_completed": result.iterations_completed,
            "accepted_window_moves": result.accepted_window_moves,
            "sa_runs": sa_runs,
        },
        "suggested_table_columns": [
            "question",
            "initial_total_objective",
            "best_route",
            "travel_time",
            "time_window_penalty",
            "total_objective",
            "iterations_completed",
            "accepted_window_moves",
        ],
        "iteration_table_columns": [
            "iteration",
            "travel_time",
            "time_window_penalty",
            "total_objective",
            "accepted_window_moves",
        ],
        "iteration_table": iteration_table,
        "customer_visit_table_columns": [
            "customer_id",
            "start_time",
            "window_lower",
            "window_upper",
            "early_violation",
            "late_violation",
            "penalty",
        ],
        "customer_visit_table": visits_payload,
    }


def build_q4_paper_ready_payload(
    result: Q4SolveResult,
    sa_runs: int | None = None,
) -> dict:
    vehicle_plan_table = [
        {
            "vehicle_id": plan.vehicle_id,
            "route_text": route_to_text(plan.route),
            "load": plan.load,
            "travel_time": plan.travel_time,
            "time_window_penalty": plan.time_window_penalty,
            "total_objective": plan.total_objective,
            "method": plan.method,
        }
        for plan in result.vehicle_plans
    ]
    return {
        "question_title": "问题四：多车辆路径规划",
        "summary_sentence": (
            f"问题四采用“容量约束分配 + 分车路径 QUBO 优化”后，最终使用 {result.actual_vehicle_count} 辆车，"
            f"总运输时间为 {result.travel_time}，总时间窗惩罚为 {result.time_window_penalty}，"
            f"车辆使用惩罚为 {result.vehicle_penalty}，综合目标值为 {result.total_objective}"
            f"{f'，该结果来自 {sa_runs} 次独立 SA 运行中的最优解' if sa_runs else ''}。"
        ),
        "table_row": {
            "question": "Q4",
            "actual_vehicle_count": result.actual_vehicle_count,
            "travel_time": result.travel_time,
            "time_window_penalty": result.time_window_penalty,
            "vehicle_penalty": result.vehicle_penalty,
            "total_objective": result.total_objective,
        },
        "core_metrics": {
            "actual_vehicle_count": result.actual_vehicle_count,
            "vehicle_limit": result.vehicle_limit,
            "initial_vehicle_count": result.initial_vehicle_count,
            "travel_time": result.travel_time,
            "time_window_penalty": result.time_window_penalty,
            "vehicle_penalty": result.vehicle_penalty,
            "total_objective": result.total_objective,
            "gamma": result.gamma,
            "sa_runs": sa_runs,
        },
        "vehicle_plan_table_columns": [
            "vehicle_id",
            "route_text",
            "load",
            "travel_time",
            "time_window_penalty",
            "total_objective",
            "method",
        ],
        "vehicle_plan_table": vehicle_plan_table,
        "sensitivity_table_columns": [
            "vehicle_limit",
            "actual_vehicle_count",
            "travel_time",
            "time_window_penalty",
            "vehicle_penalty",
            "total_objective",
            "is_feasible",
        ],
        "sensitivity_table": [
            {
                "vehicle_limit": item["vehicle_limit"],
                "actual_vehicle_count": item["actual_vehicle_count"],
                "travel_time": item["travel_time"],
                "time_window_penalty": item["time_window_penalty"],
                "vehicle_penalty": item["vehicle_penalty"],
                "total_objective": item["total_objective"],
                "is_feasible": "是" if item["is_feasible"] else "否",
            }
            for item in result.sensitivity_results
        ],
    }


def render_q1_markdown(
    customer_ids: list[int],
    sdk_result: Q1SolveResult | None,
    cim_result: Q1SolveResult | None,
    sa_runs: int | None = None,
) -> str:
    lines = [
        "# 问题一结果摘要",
        "",
        f"- 选取节点：{customer_ids[0]}~{customer_ids[-1]}",
    ]
    if sdk_result is not None:
        lines.extend(
            [
                "",
                "## SDK 模拟退火结果",
                "",
                *( [f"- 重复求解次数：`{sa_runs}`"] if sa_runs else [] ),
                f"- 行驶路线：`{route_to_text(sdk_result.route)}`",
                f"- 总运输时间：`{sdk_result.travel_time}`",
            ]
        )
    if cim_result is not None:
        lines.extend(
            [
                "",
                "## 真机入口结果",
                "",
                f"- 行驶路线：`{route_to_text(cim_result.route)}`",
                f"- 总运输时间：`{cim_result.travel_time}`",
            ]
        )
    return "\n".join(lines) + "\n"


def render_q2_markdown(
    customer_ids: list[int],
    sdk_result: Q2SolveResult | None,
    cim_result: Q2SolveResult | None,
    sdk_visits: list[dict] | None = None,
    cim_visits: list[dict] | None = None,
    sa_runs: int | None = None,
) -> str:
    lines = [
        "# 问题二结果摘要",
        "",
        f"- 选取节点：{customer_ids[0]}~{customer_ids[-1]}",
    ]

    if sdk_result is not None and sdk_visits is not None:
        lines.extend(
            [
                "",
                "## SDK 模拟退火结果",
                "",
                *( [f"- 重复求解次数：`{sa_runs}`"] if sa_runs else [] ),
                f"- 行驶路线：`{route_to_text(sdk_result.route)}`",
                f"- 总运输时间：`{sdk_result.travel_time}`",
                f"- 总时间窗惩罚：`{sdk_result.time_window_penalty}`",
                f"- 综合目标值：`{sdk_result.total_objective}`",
                "",
                "| 客户编号 | 开始服务时间 | 时间窗违反程度 |",
                "| --- | --- | --- |",
            ]
        )
        for item in sdk_visits:
            violation = f"早到 {item['early_violation']} / 晚到 {item['late_violation']}"
            lines.append(f"| {item['customer_id']} | {item['start_time']} | {violation} |")

    if cim_result is not None and cim_visits is not None:
        lines.extend(
            [
                "",
                "## 真机入口结果",
                "",
                f"- 行驶路线：`{route_to_text(cim_result.route)}`",
                f"- 总运输时间：`{cim_result.travel_time}`",
                f"- 总时间窗惩罚：`{cim_result.time_window_penalty}`",
                f"- 综合目标值：`{cim_result.total_objective}`",
            ]
        )

    return "\n".join(lines) + "\n"


def render_framework_markdown(question: str, framework, customer_ids: list[int] | None = None) -> str:
    raise RuntimeError("framework markdown renderer should not be used after independent solvers are implemented")


def render_q3_markdown(
    customer_ids: list[int],
    sdk_result: Q3SolveResult,
    visits_payload: list[dict],
    sa_runs: int | None = None,
) -> str:
    lines = [
        "# 问题三结果摘要",
        "",
        f"- 选取节点：{customer_ids[0]}~{customer_ids[-1]}",
        "",
        "## SDK 模拟退火结果",
        "",
        *( [f"- 重复求解次数：`{sa_runs}`"] if sa_runs else [] ),
        f"- 初始路线：`{route_to_text(sdk_result.initial_route)}`",
        f"- 优化后路线：`{route_to_text(sdk_result.route)}`",
        f"- 总运输时间：`{sdk_result.travel_time}`",
        f"- 总时间窗惩罚：`{sdk_result.time_window_penalty}`",
        f"- 综合目标值：`{sdk_result.total_objective}`",
        f"- 滑动窗口迭代轮数：`{sdk_result.iterations_completed}`",
        f"- 接受的窗口改进次数：`{sdk_result.accepted_window_moves}`",
        "",
        "| 客户编号 | 开始服务时间 | 时间窗违反程度 |",
        "| --- | --- | --- |",
    ]
    for item in visits_payload:
        violation = f"早到 {item['early_violation']} / 晚到 {item['late_violation']}"
        lines.append(f"| {item['customer_id']} | {item['start_time']} | {violation} |")
    return "\n".join(lines) + "\n"


def render_q4_markdown(
    customer_ids: list[int],
    sdk_result: Q4SolveResult,
    sa_runs: int | None = None,
) -> str:
    lines = [
        "# 问题四结果摘要",
        "",
        f"- 选取节点：{customer_ids[0]}~{customer_ids[-1]}",
        "",
        "## SDK 模拟退火结果",
        "",
        *( [f"- 重复求解次数：`{sa_runs}`"] if sa_runs else [] ),
        f"- 实际使用车辆数：`{sdk_result.actual_vehicle_count}`",
        f"- 总运输时间：`{sdk_result.travel_time}`",
        f"- 总时间窗惩罚：`{sdk_result.time_window_penalty}`",
        f"- 车辆使用惩罚：`{sdk_result.vehicle_penalty}`",
        f"- 综合目标值：`{sdk_result.total_objective}`",
        "",
        "| 车辆编号 | 行驶路线 | 总载重 | 总运输时间 | 时间窗惩罚 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for plan in sdk_result.vehicle_plans:
        lines.append(
            f"| {plan.vehicle_id} | {route_to_text(plan.route)} | {plan.load} | "
            f"{plan.travel_time} | {plan.time_window_penalty} |"
        )
    lines.extend(
        [
            "",
            "## 车辆数敏感性分析",
            "",
            "| 可用车辆数 K | 实际使用车辆数 | 总运输时间 | 时间窗惩罚 | 车辆惩罚 | 综合目标值 | 是否可行 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in sdk_result.sensitivity_results:
        lines.append(
            f"| {item['vehicle_limit']} | {item['actual_vehicle_count']} | {item['travel_time']} | "
            f"{item['time_window_penalty']} | {item['vehicle_penalty']} | {item['total_objective']} | "
            f"{'是' if item['is_feasible'] else '否'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parent
    data = load_problem_data(project_root / args.excel)
    node_table = data.nodes.set_index("节点ID")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root_dir = project_root / args.output_dir
    output_root_dir.mkdir(parents=True, exist_ok=True)

    if args.question == "q1":
        output_dir = get_question_output_dir(output_root_dir, "q1")
        customer_ids = data.customer_subset(args.subset_size)
        run_sa, run_matrix, run_cim = determine_execution_plan(args.backend, args.with_cim)

        sdk_result: Q1SolveResult | None = None
        cim_result: Q1SolveResult | None = None

        if run_matrix:
            csv_name = args.qubo_csv or f"q1_matrix_{timestamp}.csv"
            csv_path = output_dir / csv_name
            export_result = export_q1_qubo_matrix_csv(
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                csv_path=str(csv_path),
            )
            payload = {
                "question": "Q1",
                "backend": "matrix",
                "customer_ids": export_result.customer_ids,
                "matrix_shape": list(export_result.matrix_shape),
                "qubo_csv_path": export_result.qubo_csv_path,
                "ising_csv_path": export_result.ising_csv_path,
                "export_profile": export_result.export_profile,
                "precision_adaption_method": export_result.precision_adaption_method,
                "platform_penalties": export_result.platform_penalties,
                "coefficient_min": export_result.coefficient_min,
                "coefficient_max": export_result.coefficient_max,
                "coefficient_abs_max": export_result.coefficient_abs_max,
                "int8_feasible": export_result.int8_feasible,
                "ising_coefficient_min": export_result.ising_coefficient_min,
                "ising_coefficient_max": export_result.ising_coefficient_max,
                "ising_coefficient_abs_max": export_result.ising_coefficient_abs_max,
                "ising_int8_feasible": export_result.ising_int8_feasible,
                "ising_precision": export_result.ising_precision,
                "ising_multiplier": export_result.ising_multiplier,
                "qubo_bit_width_feasible": export_result.qubo_bit_width_feasible,
                "raw_coefficient_min": export_result.raw_coefficient_min,
                "raw_coefficient_max": export_result.raw_coefficient_max,
                "raw_coefficient_abs_max": export_result.raw_coefficient_abs_max,
                "raw_int8_feasible": export_result.raw_int8_feasible,
                "raw_ising_coefficient_min": export_result.raw_ising_coefficient_min,
                "raw_ising_coefficient_max": export_result.raw_ising_coefficient_max,
                "raw_ising_coefficient_abs_max": export_result.raw_ising_coefficient_abs_max,
                "raw_ising_int8_feasible": export_result.raw_ising_int8_feasible,
                "raw_ising_precision": export_result.raw_ising_precision,
                "raw_ising_multiplier": export_result.raw_ising_multiplier,
                "raw_qubo_bit_width_feasible": export_result.raw_qubo_bit_width_feasible,
                "scale_factor": export_result.scale_factor,
                "message": "Q1 platform-ready QUBO matrix CSV exported.",
                "paper_ready": build_q1_matrix_paper_ready_payload(export_result),
            }
            matrix_output_path = output_dir / f"q1_matrix_export_{timestamp}.json"
            dump_json(payload, matrix_output_path)
            print(f"saved matrix metadata to: {matrix_output_path}")
            print(f"saved qubo csv to: {export_result.qubo_csv_path}")
            if export_result.ising_csv_path:
                print(f"saved ising csv to: {export_result.ising_csv_path}")
            print(f"matrix_shape: {export_result.matrix_shape}")
            print(
                "coefficient_range: "
                f"[{export_result.coefficient_min}, {export_result.coefficient_max}], "
                f"int8_feasible={export_result.int8_feasible}"
            )
            print(
                "ising_coefficient_range_after_conversion: "
                f"[{export_result.ising_coefficient_min}, {export_result.ising_coefficient_max}], "
                f"ising_int8_feasible={export_result.ising_int8_feasible}, "
                f"qubo_bit_width_feasible={export_result.qubo_bit_width_feasible}"
            )

        cim_config = None
        if run_cim:
            task_name = args.task_name or f"mathorcup_a_q1_{timestamp}"
            cim_config = CimSolverConfig(
                task_name=task_name,
                project_no=args.project_no,
                task_mode=args.task_mode,
                sample_number=args.sample_number,
                precision_bits=args.precision_bits,
                checkpoint_dir=args.checkpoint_dir,
            )

        if run_sa:
            sdk_result, sa_history = run_q1_sa_best_of_n(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                sa_runs=args.sa_runs,
            )
            visits, _, penalty_cost = evaluate_single_route(sdk_result.route, data.nodes, data.travel_time)
            payload = render_q1_output(
                sdk_result,
                visits_payload=[
                    {
                        "customer_id": item.customer_id,
                        "start_time": item.start_time,
                        "early_violation": item.early_violation,
                        "late_violation": item.late_violation,
                        "penalty": item.penalty,
                    }
                    for item in visits
                ],
            )
            payload["time_window_penalty"] = penalty_cost
            payload["note"] = "Q1 objective ignores time-window penalties; this field is exported only for report reuse."
            payload["question"] = "Q1"
            payload["backend"] = "sa"
            payload["customer_ids"] = customer_ids
            payload["sa_runs"] = args.sa_runs
            payload["sa_run_history"] = sa_history
            payload["paper_ready"] = build_q1_paper_ready_payload(
                result=sdk_result,
                backend="sa",
                customer_ids=customer_ids,
                visits_payload=payload["customer_visits"],
                time_window_penalty=penalty_cost,
                sa_runs=args.sa_runs,
            )
            sa_output_path = output_dir / f"q1_sa_{timestamp}.json"
            dump_json(payload, sa_output_path)
            print(f"saved sa result to: {sa_output_path}")
            print(f"sa runs: {args.sa_runs}")
            print(f"sa best route: {sdk_result.route}")
            print(f"sa best travel_time: {sdk_result.travel_time}")
            print(f"sa qubo_value: {sdk_result.qubo_value}")
            print(f"sa unsatisfied_count: {sdk_result.unsatisfied_count}")

        if run_cim:
            cim_result = solve_q1_tsp(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                backend="cim",
                sdk_txt_path=str(project_root / args.sdk_txt),
                cim_config=cim_config,
            )
            visits, _, penalty_cost = evaluate_single_route(cim_result.route, data.nodes, data.travel_time)
            payload = render_q1_output(
                cim_result,
                visits_payload=[
                    {
                        "customer_id": item.customer_id,
                        "start_time": item.start_time,
                        "early_violation": item.early_violation,
                        "late_violation": item.late_violation,
                        "penalty": item.penalty,
                    }
                    for item in visits
                ],
            )
            payload["time_window_penalty"] = penalty_cost
            payload["note"] = "Q1 objective ignores time-window penalties; this field is exported only for report reuse."
            payload["question"] = "Q1"
            payload["backend"] = "cim"
            payload["customer_ids"] = customer_ids
            payload["paper_ready"] = build_q1_paper_ready_payload(
                result=cim_result,
                backend="cim",
                customer_ids=customer_ids,
                visits_payload=payload["customer_visits"],
                time_window_penalty=penalty_cost,
            )
            cim_output_path = output_dir / f"q1_cim_{timestamp}.json"
            dump_json(payload, cim_output_path)
            print(f"saved cim result to: {cim_output_path}")
            print(f"cim route: {cim_result.route}")
            print(f"cim travel_time: {cim_result.travel_time}")
            print(f"cim qubo_value: {cim_result.qubo_value}")
            print(f"cim unsatisfied_count: {cim_result.unsatisfied_count}")
            print(f"precision_bits: {args.precision_bits}")
            print(f"checkpoint_dir: {args.checkpoint_dir}")

        md_output_path = output_dir / f"q1_result_{timestamp}.md"
        dump_markdown(
            render_q1_markdown(
                customer_ids=customer_ids,
                sdk_result=sdk_result,
                cim_result=cim_result,
                sa_runs=args.sa_runs if run_sa else None,
            ),
            md_output_path,
        )
        print(f"saved markdown summary to: {md_output_path}")
        return

    if args.question == "q2":
        output_dir = get_question_output_dir(output_root_dir, "q2")
        customer_ids = data.customer_subset(args.subset_size)
        run_sa, run_matrix, run_cim = determine_execution_plan(args.backend, args.with_cim)

        sdk_result: Q2SolveResult | None = None
        cim_result: Q2SolveResult | None = None
        sdk_visits_payload: list[dict] | None = None
        cim_visits_payload: list[dict] | None = None

        if run_matrix:
            csv_name = args.qubo_csv or f"q2_matrix_{timestamp}.csv"
            csv_path = output_dir / csv_name
            export_result = export_q2_qubo_matrix_csv(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                csv_path=str(csv_path),
            )
            payload = {
                "question": "Q2",
                "backend": "matrix",
                "customer_ids": export_result.customer_ids,
                "matrix_shape": list(export_result.matrix_shape),
                "position_expectation_time": export_result.position_expectation_time,
                "qubo_csv_path": export_result.qubo_csv_path,
                "ising_csv_path": export_result.ising_csv_path,
                "precision_adaption_method": export_result.precision_adaption_method,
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
                "raw_coefficient_min": export_result.raw_coeff_min,
                "raw_coefficient_max": export_result.raw_coeff_max,
                "raw_coefficient_abs_max": export_result.raw_coeff_abs_max,
                "raw_int8_feasible": export_result.raw_int8_feasible,
                "raw_ising_coefficient_min": export_result.raw_ising_coeff_min,
                "raw_ising_coefficient_max": export_result.raw_ising_coeff_max,
                "raw_ising_coefficient_abs_max": export_result.raw_ising_coeff_abs_max,
                "raw_ising_int8_feasible": export_result.raw_ising_int8_feasible,
                "message": "QUBO matrix CSV exported for platform upload.",
                "paper_ready": build_q2_matrix_paper_ready_payload(export_result),
            }
            matrix_output_path = output_dir / f"q2_matrix_export_{timestamp}.json"
            dump_json(payload, matrix_output_path)
            print(f"saved matrix metadata to: {matrix_output_path}")
            print(f"saved qubo csv to: {export_result.qubo_csv_path}")
            print(f"saved ising csv to: {export_result.ising_csv_path}")
            print(f"matrix_shape: {export_result.matrix_shape}")
            print(
                "coefficient_range: "
                f"[{export_result.coeff_min}, {export_result.coeff_max}], "
                f"int8_feasible={export_result.int8_feasible}"
            )
            print(
                "ising_coefficient_range_after_conversion: "
                f"[{export_result.ising_coeff_min}, {export_result.ising_coeff_max}], "
                f"ising_int8_feasible={export_result.ising_int8_feasible}, "
                f"qubo_bit_width_feasible={export_result.qubo_bit_width_feasible}"
            )

        cim_config = None
        if run_cim:
            task_name = args.task_name or f"mathorcup_a_q2_{timestamp}"
            cim_config = CimSolverConfig(
                task_name=task_name,
                project_no=args.project_no,
                task_mode=args.task_mode,
                sample_number=args.sample_number,
                precision_bits=args.precision_bits,
                checkpoint_dir=args.checkpoint_dir,
            )

        if run_sa:
            sdk_result, sa_history = run_q2_sa_best_of_n(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                sa_runs=args.sa_runs,
            )
            visits, _, _ = evaluate_single_route(sdk_result.route, data.nodes, data.travel_time)
            sdk_visits_payload = [
                {
                    "customer_id": item.customer_id,
                    "start_time": item.start_time,
                    "window_lower": int(node_table.loc[item.customer_id, "开始服务时间下界"]),
                    "window_upper": int(node_table.loc[item.customer_id, "开始服务时间上界"]),
                    "early_violation": item.early_violation,
                    "late_violation": item.late_violation,
                    "penalty": item.penalty,
                }
                for item in visits
            ]
            payload = render_q2_output(sdk_result, sdk_visits_payload)
            payload["question"] = "Q2"
            payload["backend"] = "sa"
            payload["sa_runs"] = args.sa_runs
            payload["sa_run_history"] = sa_history
            payload["paper_ready"] = build_q2_paper_ready_payload(
                result=sdk_result,
                backend="sa",
                visits_payload=sdk_visits_payload,
                sa_runs=args.sa_runs,
            )
            sa_output_path = output_dir / f"q2_sa_{timestamp}.json"
            dump_json(payload, sa_output_path)
            print(f"saved sa result to: {sa_output_path}")
            print(f"sa runs: {args.sa_runs}")
            print(f"sa best route: {sdk_result.route}")
            print(f"sa best travel_time: {sdk_result.travel_time}")
            print(f"sa best time_window_penalty: {sdk_result.time_window_penalty}")
            print(f"sa best total_objective: {sdk_result.total_objective}")
            print(f"sa unsatisfied_count: {sdk_result.unsatisfied_count}")

        if run_cim:
            cim_result = solve_q2_tsp(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                backend="cim",
                sdk_txt_path=str(project_root / args.sdk_txt),
                cim_config=cim_config,
            )
            visits, _, _ = evaluate_single_route(cim_result.route, data.nodes, data.travel_time)
            cim_visits_payload = [
                {
                    "customer_id": item.customer_id,
                    "start_time": item.start_time,
                    "window_lower": int(node_table.loc[item.customer_id, "开始服务时间下界"]),
                    "window_upper": int(node_table.loc[item.customer_id, "开始服务时间上界"]),
                    "early_violation": item.early_violation,
                    "late_violation": item.late_violation,
                    "penalty": item.penalty,
                }
                for item in visits
            ]
            payload = render_q2_output(cim_result, cim_visits_payload)
            payload["question"] = "Q2"
            payload["backend"] = "cim"
            payload["paper_ready"] = build_q2_paper_ready_payload(
                result=cim_result,
                backend="cim",
                visits_payload=cim_visits_payload,
            )
            cim_output_path = output_dir / f"q2_cim_{timestamp}.json"
            dump_json(payload, cim_output_path)
            print(f"saved cim result to: {cim_output_path}")
            print(f"cim route: {cim_result.route}")
            print(f"cim travel_time: {cim_result.travel_time}")
            print(f"cim time_window_penalty: {cim_result.time_window_penalty}")
            print(f"cim total_objective: {cim_result.total_objective}")
            print(f"precision_bits: {args.precision_bits}")
            print(f"checkpoint_dir: {args.checkpoint_dir}")

        md_output_path = output_dir / f"q2_result_{timestamp}.md"
        dump_markdown(
            render_q2_markdown(
                customer_ids=customer_ids,
                sdk_result=sdk_result,
                cim_result=cim_result,
                sdk_visits=sdk_visits_payload,
                cim_visits=cim_visits_payload,
                sa_runs=args.sa_runs if run_sa else None,
            ),
            md_output_path,
        )
        print(f"saved markdown summary to: {md_output_path}")
        return

    if args.question == "q3":
        output_dir = get_question_output_dir(output_root_dir, "q3")
        customer_ids = data.customer_ids
        run_sa, run_matrix, run_cim = determine_execution_plan(args.backend, args.with_cim)
        sdk_result: Q3SolveResult | None = None
        cim_result: Q3SolveResult | None = None
        sa_history: list[dict] | None = None
        sdk_visits_payload: list[dict] | None = None
        cim_visits_payload: list[dict] | None = None

        if run_matrix:
            matrix_export_dir = output_dir / f"q3_matrix_{timestamp}"
            export_result = export_q3_subproblem_matrices(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                export_dir=matrix_export_dir,
                config=Q3Config(),
            )
            matrix_payload = {
                "question": "Q3",
                "backend": "matrix",
                "selected_nodes": customer_ids,
                "initial_route": export_result.initial_route,
                "total_windows": export_result.total_windows,
                "int8_feasible_windows": export_result.int8_feasible_windows,
                "max_abs_coefficient": export_result.max_abs_coefficient,
                "window_exports": export_result.window_exports,
                "message": "Q3 subproblem QUBO matrices exported for platform upload.",
                "paper_ready": build_q3_matrix_paper_ready_payload(
                    {
                        "initial_route": export_result.initial_route,
                        "total_windows": export_result.total_windows,
                        "int8_feasible_windows": export_result.int8_feasible_windows,
                        "max_abs_coefficient": export_result.max_abs_coefficient,
                        "window_exports": export_result.window_exports,
                    }
                ),
            }
            matrix_output_path = output_dir / f"q3_matrix_export_{timestamp}.json"
            dump_json(matrix_payload, matrix_output_path)
            print(f"saved matrix metadata to: {matrix_output_path}")

        cim_config = None
        if run_cim:
            cim_config = CimSolverConfig(
                task_name=args.task_name or f"mathorcup_a_q3_{timestamp}",
                project_no=args.project_no,
                task_mode=args.task_mode,
                sample_number=args.sample_number,
                precision_bits=args.precision_bits,
                checkpoint_dir=args.checkpoint_dir,
            )

        if run_sa:
            sdk_result, sa_history = run_q3_sa_best_of_n(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                sa_runs=args.sa_runs,
            )
            visits, _, _ = evaluate_single_route(sdk_result.route, data.nodes, data.travel_time)
            sdk_visits_payload = [
                {
                    "customer_id": item.customer_id,
                    "start_time": item.start_time,
                    "window_lower": int(node_table.loc[item.customer_id, "开始服务时间下界"]),
                    "window_upper": int(node_table.loc[item.customer_id, "开始服务时间上界"]),
                    "early_violation": item.early_violation,
                    "late_violation": item.late_violation,
                    "penalty": item.penalty,
                }
                for item in visits
            ]
            payload = render_q3_output(sdk_result, sdk_visits_payload)
            payload["question"] = "Q3"
            payload["backend"] = "sa"
            payload["sa_runs"] = args.sa_runs
            payload["sa_run_history"] = sa_history
            payload["paper_ready"] = build_q3_paper_ready_payload(
                result=sdk_result,
                visits_payload=sdk_visits_payload,
                sa_runs=args.sa_runs,
            )
            output_path = output_dir / f"q3_sa_{timestamp}.json"
            dump_json(payload, output_path)
            print(f"saved sa result to: {output_path}")

        if run_cim:
            cim_result = solve_q3_tsp(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                backend="cim",
                config=Q3Config(),
                sdk_txt_path=str(project_root / args.sdk_txt),
                cim_config=cim_config,
            )
            visits, _, _ = evaluate_single_route(cim_result.route, data.nodes, data.travel_time)
            cim_visits_payload = [
                {
                    "customer_id": item.customer_id,
                    "start_time": item.start_time,
                    "window_lower": int(node_table.loc[item.customer_id, "开始服务时间下界"]),
                    "window_upper": int(node_table.loc[item.customer_id, "开始服务时间上界"]),
                    "early_violation": item.early_violation,
                    "late_violation": item.late_violation,
                    "penalty": item.penalty,
                }
                for item in visits
            ]
            payload = render_q3_output(cim_result, cim_visits_payload)
            payload["question"] = "Q3"
            payload["backend"] = "cim"
            payload["paper_ready"] = build_q3_paper_ready_payload(
                result=cim_result,
                visits_payload=cim_visits_payload,
            )
            output_path = output_dir / f"q3_cim_{timestamp}.json"
            dump_json(payload, output_path)
            print(f"saved cim result to: {output_path}")

        md_output_path = output_dir / f"q3_result_{timestamp}.md"
        if sdk_result is not None:
            md_text = render_q3_markdown(
                customer_ids=customer_ids,
                sdk_result=sdk_result,
                visits_payload=sdk_visits_payload or [],
                sa_runs=args.sa_runs,
            )
        elif cim_result is not None and cim_visits_payload is not None:
            md_text = render_q3_markdown(
                customer_ids=customer_ids,
                sdk_result=cim_result,
                visits_payload=cim_visits_payload,
                sa_runs=None,
            )
        else:
            md_text = (
                "# 问题三结果摘要\n\n"
                f"- 选取节点：{customer_ids[0]}~{customer_ids[-1]}\n"
                "- 已导出滑动窗口子问题 QUBO 矩阵，请查看同目录下的 `q3_matrix_export_*.json`。\n"
            )
        dump_markdown(md_text, md_output_path)
        print(f"saved markdown summary to: {md_output_path}")
        if sdk_result is not None:
            print(f"q3 best route: {sdk_result.route}")
            print(f"q3 total_objective: {sdk_result.total_objective}")
        elif cim_result is not None:
            print(f"q3 cim route: {cim_result.route}")
            print(f"q3 cim total_objective: {cim_result.total_objective}")
        return

    if args.question == "q4":
        output_dir = get_question_output_dir(output_root_dir, "q4")
        customer_ids = data.customer_ids
        run_sa, run_matrix, run_cim = determine_execution_plan(args.backend, args.with_cim)
        sdk_result: Q4SolveResult | None = None
        cim_result: Q4SolveResult | None = None
        sa_history: list[dict] | None = None

        if run_matrix:
            matrix_export_dir = output_dir / f"q4_matrix_{timestamp}"
            export_payload = export_q4_subproblem_matrices(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                capacity=data.capacity,
                export_dir=matrix_export_dir,
                config=Q4Config(),
            )
            matrix_output_path = output_dir / f"q4_matrix_export_{timestamp}.json"
            dump_json(
                {
                    "question": "Q4",
                    "backend": "matrix",
                    **export_payload,
                    "message": "Q4 decomposed subproblem QUBO matrices exported for platform upload.",
                    "paper_ready": build_q4_matrix_paper_ready_payload(export_payload),
                },
                matrix_output_path,
            )
            print(f"saved matrix metadata to: {matrix_output_path}")

        cim_config = None
        if run_cim:
            cim_config = CimSolverConfig(
                task_name=args.task_name or f"mathorcup_a_q4_{timestamp}",
                project_no=args.project_no,
                task_mode=args.task_mode,
                sample_number=args.sample_number,
                precision_bits=args.precision_bits,
                checkpoint_dir=args.checkpoint_dir,
            )

        if run_sa:
            sdk_result, sa_history = run_q4_sa_best_of_n(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                capacity=data.capacity,
                sa_runs=args.sa_runs,
            )
            payload = render_q4_output(sdk_result)
            payload["question"] = "Q4"
            payload["backend"] = "sa"
            payload["sa_runs"] = args.sa_runs
            payload["sa_run_history"] = sa_history
            payload["paper_ready"] = build_q4_paper_ready_payload(
                result=sdk_result,
                sa_runs=args.sa_runs,
            )
            output_path = output_dir / f"q4_sa_{timestamp}.json"
            dump_json(payload, output_path)
            print(f"saved sa result to: {output_path}")

        if run_cim:
            cim_result = solve_q4_vrp(
                nodes=data.nodes,
                travel_time=data.travel_time,
                customer_ids=customer_ids,
                capacity=data.capacity,
                backend="cim",
                config=Q4Config(),
                sdk_txt_path=str(project_root / args.sdk_txt),
                cim_config=cim_config,
            )
            payload = render_q4_output(cim_result)
            payload["question"] = "Q4"
            payload["backend"] = "cim"
            payload["paper_ready"] = build_q4_paper_ready_payload(result=cim_result)
            output_path = output_dir / f"q4_cim_{timestamp}.json"
            dump_json(payload, output_path)
            print(f"saved cim result to: {output_path}")

        md_output_path = output_dir / f"q4_result_{timestamp}.md"
        if sdk_result is not None:
            md_text = render_q4_markdown(
                customer_ids=customer_ids,
                sdk_result=sdk_result,
                sa_runs=args.sa_runs,
            )
        elif cim_result is not None:
            md_text = render_q4_markdown(
                customer_ids=customer_ids,
                sdk_result=cim_result,
                sa_runs=None,
            )
        else:
            md_text = (
                "# 问题四结果摘要\n\n"
                f"- 选取节点：{customer_ids[0]}~{customer_ids[-1]}\n"
                "- 已导出分解后各车辆/窗口子问题 QUBO 矩阵，请查看同目录下的 `q4_matrix_export_*.json`。\n"
            )
        dump_markdown(md_text, md_output_path)
        print(f"saved markdown summary to: {md_output_path}")
        if sdk_result is not None:
            print(f"q4 actual_vehicle_count: {sdk_result.actual_vehicle_count}")
            print(f"q4 total_objective: {sdk_result.total_objective}")
        elif cim_result is not None:
            print(f"q4 cim actual_vehicle_count: {cim_result.actual_vehicle_count}")
            print(f"q4 cim total_objective: {cim_result.total_objective}")
        return


if __name__ == "__main__":
    main()
