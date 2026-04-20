from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import pandas as pd

from evaluation import EARLY_PENALTY, LATE_PENALTY, evaluate_single_route, total_demand


SERVICE_TIME = 2


@dataclass(slots=True)
class SavingsRoute:
    customers: list[int]
    load: int


def evaluate_route_order(
    customer_order: list[int],
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
) -> tuple[list, int, int, int]:
    route = [0] + customer_order + [0]
    visits, travel_cost, penalty_cost = evaluate_single_route(route, nodes, travel_time)
    return visits, travel_cost, penalty_cost, int(travel_cost + penalty_cost)


def compute_prefix_anchor_times(
    customer_order: list[int],
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
) -> list[int]:
    node_table = nodes.set_index("节点ID")
    anchor_times = [0]
    current_time = 0
    prev = 0
    for customer_id in customer_order:
        current_time += int(travel_time.loc[prev, customer_id])
        current_time += int(node_table.loc[customer_id, "服务时间"])
        anchor_times.append(int(current_time))
        prev = customer_id
    return anchor_times


def build_route_start_times(
    customer_order: list[int],
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
) -> dict[int, int]:
    visits, _, _, _ = evaluate_route_order(customer_order, nodes, travel_time)
    return {int(item.customer_id): int(item.start_time) for item in visits}


def estimate_pair_time_window_penalty(
    predecessor: int,
    successor: int,
    predecessor_start: int,
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
) -> float:
    node_table = nodes.set_index("节点ID")
    predicted_start = (
        predecessor_start
        + int(node_table.loc[predecessor, "服务时间"])
        + int(travel_time.loc[predecessor, successor])
    )
    lower = int(node_table.loc[successor, "开始服务时间下界"])
    upper = int(node_table.loc[successor, "开始服务时间上界"])
    early = max(0, lower - predicted_start)
    late = max(0, predicted_start - upper)
    return float(EARLY_PENALTY * early * early + LATE_PENALTY * late * late)


def modified_savings_score(
    left_route: list[int],
    right_route: list[int],
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    beta: float,
) -> float:
    left_end = left_route[-1]
    right_start = right_route[0]
    savings = (
        float(travel_time.loc[left_end, 0])
        + float(travel_time.loc[0, right_start])
        - float(travel_time.loc[left_end, right_start])
    )
    start_times = build_route_start_times(left_route, nodes, travel_time)
    predecessor_start = start_times[left_end]
    penalty_hat = estimate_pair_time_window_penalty(
        predecessor=left_end,
        successor=right_start,
        predecessor_start=predecessor_start,
        nodes=nodes,
        travel_time=travel_time,
    )
    return float(savings - beta * penalty_hat)


def build_modified_savings_single_route(
    customer_ids: list[int],
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    beta: float,
) -> list[int]:
    routes = [SavingsRoute(customers=[customer_id], load=0) for customer_id in customer_ids]

    while len(routes) > 1:
        best_pair: tuple[int, int] | None = None
        best_score: float | None = None

        for left_idx, left_route in enumerate(routes):
            for right_idx, right_route in enumerate(routes):
                if left_idx == right_idx:
                    continue
                score = modified_savings_score(
                    left_route.customers,
                    right_route.customers,
                    nodes=nodes,
                    travel_time=travel_time,
                    beta=beta,
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_pair = (left_idx, right_idx)

        if best_pair is None:
            break

        left_idx, right_idx = best_pair
        if left_idx > right_idx:
            left_idx, right_idx = right_idx, left_idx

        merged = routes[left_idx].customers + routes[right_idx].customers
        routes[left_idx] = SavingsRoute(customers=merged, load=0)
        routes.pop(right_idx)

    return routes[0].customers if routes else []


def build_capacity_savings_routes(
    customer_ids: list[int],
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    capacity: int,
    beta: float,
) -> list[SavingsRoute]:
    node_table = nodes.set_index("节点ID")
    routes = [
        SavingsRoute(customers=[customer_id], load=int(node_table.loc[customer_id, "需求量"]))
        for customer_id in customer_ids
    ]

    improved = True
    while improved and len(routes) > 1:
        improved = False
        best_pair: tuple[int, int] | None = None
        best_score: float | None = None

        for left_idx, left_route in enumerate(routes):
            for right_idx, right_route in enumerate(routes):
                if left_idx == right_idx:
                    continue
                if left_route.load + right_route.load > capacity:
                    continue
                score = modified_savings_score(
                    left_route.customers,
                    right_route.customers,
                    nodes=nodes,
                    travel_time=travel_time,
                    beta=beta,
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_pair = (left_idx, right_idx)

        if best_pair is None:
            break

        left_idx, right_idx = best_pair
        if left_idx > right_idx:
            left_idx, right_idx = right_idx, left_idx
        merged_customers = routes[left_idx].customers + routes[right_idx].customers
        merged_load = routes[left_idx].load + routes[right_idx].load
        routes[left_idx] = SavingsRoute(customers=merged_customers, load=merged_load)
        routes.pop(right_idx)
        improved = True

    return routes


def split_route_for_target(
    route: SavingsRoute,
    nodes: pd.DataFrame,
) -> tuple[SavingsRoute, SavingsRoute]:
    node_table = nodes.set_index("节点ID")
    customers = route.customers
    if len(customers) <= 1:
        return route, SavingsRoute(customers=[], load=0)

    mid = len(customers) // 2
    left = customers[:mid]
    right = customers[mid:]
    left_load = sum(int(node_table.loc[cust_id, "需求量"]) for cust_id in left)
    right_load = sum(int(node_table.loc[cust_id, "需求量"]) for cust_id in right)
    return SavingsRoute(customers=left, load=left_load), SavingsRoute(customers=right, load=right_load)


def first_fit_partition_for_k(
    customer_ids: list[int],
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    capacity: int,
    k_target: int,
) -> list[SavingsRoute]:
    node_table = nodes.set_index("节点ID")
    ordered_customers = sorted(
        customer_ids,
        key=lambda customer_id: (
            int(node_table.loc[customer_id, "开始服务时间下界"]),
            float(travel_time.loc[0, customer_id]),
            -int(node_table.loc[customer_id, "需求量"]),
        ),
    )
    routes = [SavingsRoute(customers=[], load=0) for _ in range(k_target)]
    for customer_id in ordered_customers:
        demand = int(node_table.loc[customer_id, "需求量"])
        placed = False
        for route in routes:
            if route.load + demand <= capacity:
                route.customers.append(customer_id)
                route.load += demand
                placed = True
                break
        if not placed:
            raise ValueError("failed to construct a feasible partition for the requested vehicle count")
    return [route for route in routes if route.customers]


def adjust_routes_to_target_k(
    routes: list[SavingsRoute],
    customer_ids: list[int],
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
    capacity: int,
    k_target: int,
) -> list[SavingsRoute]:
    routes = [SavingsRoute(customers=list(route.customers), load=route.load) for route in routes]
    if not routes:
        return []

    while len(routes) < k_target:
        split_idx = max(range(len(routes)), key=lambda idx: len(routes[idx].customers))
        left, right = split_route_for_target(routes[split_idx], nodes)
        if not right.customers:
            break
        routes[split_idx] = left
        routes.insert(split_idx + 1, right)

    while len(routes) > k_target:
        best_pair: tuple[int, int] | None = None
        best_merged_load: int | None = None
        for left_idx in range(len(routes)):
            for right_idx in range(left_idx + 1, len(routes)):
                merged_load = routes[left_idx].load + routes[right_idx].load
                if merged_load > capacity:
                    continue
                if best_merged_load is None or merged_load < best_merged_load:
                    best_merged_load = merged_load
                    best_pair = (left_idx, right_idx)
        if best_pair is None:
            return first_fit_partition_for_k(customer_ids, nodes, travel_time, capacity, k_target)
        left_idx, right_idx = best_pair
        routes[left_idx] = SavingsRoute(
            customers=routes[left_idx].customers + routes[right_idx].customers,
            load=routes[left_idx].load + routes[right_idx].load,
        )
        routes.pop(right_idx)

    return routes


def minimal_vehicle_count(customer_ids: list[int], nodes: pd.DataFrame, capacity: int) -> int:
    return int(ceil(total_demand(customer_ids, nodes) / capacity))
