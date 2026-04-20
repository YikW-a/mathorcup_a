from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


EARLY_PENALTY = 10
LATE_PENALTY = 20


@dataclass(slots=True)
class CustomerVisit:
    customer_id: int
    start_time: int
    early_violation: int
    late_violation: int
    penalty: int


def compute_route_travel_time(route: list[int], travel_time: pd.DataFrame) -> int:
    return int(sum(travel_time.loc[route[idx], route[idx + 1]] for idx in range(len(route) - 1)))


def evaluate_single_route(
    route: list[int],
    nodes: pd.DataFrame,
    travel_time: pd.DataFrame,
) -> tuple[list[CustomerVisit], int, int]:
    node_table = nodes.set_index("节点ID")
    visits: list[CustomerVisit] = []
    current_time = 0

    for prev_node, node in zip(route[:-1], route[1:]):
        current_time += int(travel_time.loc[prev_node, node])
        if node == 0:
            break

        lower = int(node_table.loc[node, "开始服务时间下界"])
        upper = int(node_table.loc[node, "开始服务时间上界"])
        service_time = int(node_table.loc[node, "服务时间"])
        start_time = current_time

        early = max(0, lower - start_time)
        late = max(0, start_time - upper)
        penalty = EARLY_PENALTY * early * early + LATE_PENALTY * late * late

        visits.append(
            CustomerVisit(
                customer_id=int(node),
                start_time=int(start_time),
                early_violation=int(early),
                late_violation=int(late),
                penalty=int(penalty),
            )
        )
        current_time += service_time

    travel_cost = compute_route_travel_time(route, travel_time)
    penalty_cost = int(sum(item.penalty for item in visits))
    return visits, travel_cost, penalty_cost


def total_demand(customer_ids: Iterable[int], nodes: pd.DataFrame) -> int:
    node_table = nodes.set_index("节点ID")
    return int(sum(int(node_table.loc[cust_id, "需求量"]) for cust_id in customer_ids))
