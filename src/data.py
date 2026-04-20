from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(slots=True)
class ProblemData:
    nodes: pd.DataFrame
    travel_time: pd.DataFrame
    capacity: int

    @property
    def customer_ids(self) -> list[int]:
        return sorted(self.nodes.loc[self.nodes["节点ID"] != 0, "节点ID"].astype(int).tolist())

    def customer_subset(self, count: int) -> list[int]:
        return self.customer_ids[:count]

    def travel_matrix_for_nodes(self, node_ids: list[int]) -> np.ndarray:
        return self.travel_time.loc[node_ids, node_ids].to_numpy(dtype=int)

    def node_records(self, node_ids: list[int]) -> pd.DataFrame:
        return (
            self.nodes[self.nodes["节点ID"].isin(node_ids)]
            .copy()
            .sort_values("节点ID")
            .reset_index(drop=True)
        )


def load_problem_data(excel_path: str | Path) -> ProblemData:
    excel_path = Path(excel_path)
    nodes = pd.read_excel(excel_path, sheet_name="节点属性信息").copy()
    travel = pd.read_excel(excel_path, sheet_name="旅行时间矩阵").copy()
    travel = travel.rename(columns={travel.columns[0]: "节点ID"}).set_index("节点ID")
    travel.index = travel.index.astype(int)
    travel.columns = [int(col) for col in travel.columns]

    nodes["节点ID"] = nodes["节点ID"].astype(int)
    capacity = int(nodes["车容量"].dropna().iloc[0])

    return ProblemData(nodes=nodes, travel_time=travel, capacity=capacity)
