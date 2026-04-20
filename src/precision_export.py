from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import kaiwu as kw
import numpy as np
import pandas as pd


INT8_MIN = -128
INT8_MAX = 127


@dataclass(slots=True)
class PlatformMatrixExport:
    matrix_shape: tuple[int, int]
    qubo_csv_path: str
    ising_csv_path: str
    precision_adaption_method: str
    coefficient_min: float
    coefficient_max: float
    coefficient_abs_max: float
    int8_feasible: bool
    ising_coefficient_min: float
    ising_coefficient_max: float
    ising_coefficient_abs_max: float
    ising_int8_feasible: bool
    ising_precision: float
    ising_multiplier: float
    qubo_bit_width_feasible: bool
    raw_coefficient_min: float
    raw_coefficient_max: float
    raw_coefficient_abs_max: float
    raw_int8_feasible: bool
    raw_ising_coefficient_min: float
    raw_ising_coefficient_max: float
    raw_ising_coefficient_abs_max: float
    raw_ising_int8_feasible: bool
    raw_ising_precision: float
    raw_ising_multiplier: float
    raw_qubo_bit_width_feasible: bool


def matrix_precision_stats(matrix: np.ndarray) -> dict[str, float | bool]:
    if matrix.size == 0:
        return {
            "coefficient_min": 0.0,
            "coefficient_max": 0.0,
            "coefficient_abs_max": 0.0,
            "int8_feasible": True,
        }
    return {
        "coefficient_min": float(matrix.min()),
        "coefficient_max": float(matrix.max()),
        "coefficient_abs_max": float(np.abs(matrix).max()),
        "int8_feasible": bool((matrix >= INT8_MIN).all() and (matrix <= INT8_MAX).all()),
    }


def qubo_to_ising_precision_stats(qubo_matrix: np.ndarray) -> dict[str, float | bool]:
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


def adapt_qubo_for_platform_int8(qubo_matrix: np.ndarray) -> tuple[np.ndarray, str]:
    """Use Kaiwu's official QUBO precision adapter and bit-width check."""

    adjusted = kw.qubo.adjust_qubo_matrix_precision(np.asarray(qubo_matrix)).astype(int)
    adjusted_stats = matrix_precision_stats(adjusted)
    try:
        kw.qubo.check_qubo_matrix_bit_width(adjusted)
        if adjusted_stats["int8_feasible"]:
            return adjusted, "kaiwu_adjust_qubo_matrix_precision"
    except ValueError:
        pass

    abs_max = float(np.abs(adjusted).max()) if adjusted.size else 0.0
    if abs_max == 0:
        return adjusted, "kaiwu_adjust_qubo_matrix_precision_zero"

    scale_factor = INT8_MAX / abs_max
    for _ in range(20):
        compressed = np.rint(adjusted * scale_factor)
        compressed = np.clip(compressed, INT8_MIN, INT8_MAX).astype(int)
        compressed = kw.qubo.adjust_qubo_matrix_precision(compressed).astype(int)
        compressed_stats = matrix_precision_stats(compressed)
        try:
            kw.qubo.check_qubo_matrix_bit_width(compressed)
            if compressed_stats["int8_feasible"]:
                return compressed, "dynamic_range_compression_then_kaiwu_adjust"
        except ValueError:
            pass
        scale_factor *= 0.95

    return compressed, "dynamic_range_compression_then_kaiwu_adjust_unverified"


def ising_csv_path_for(qubo_csv_path: Path) -> Path:
    stem = qubo_csv_path.stem
    ising_stem = stem.replace("qubo", "ising") if "qubo" in stem else f"{stem}_ising"
    return qubo_csv_path.with_name(f"{ising_stem}.csv")


def export_platform_matrix_pair(
    qubo_matrix: np.ndarray,
    qubo_csv_path: str | Path,
    platform_int8: bool = True,
) -> PlatformMatrixExport:
    raw_matrix = np.asarray(qubo_matrix)
    raw_stats = matrix_precision_stats(raw_matrix)
    raw_ising_stats = qubo_to_ising_precision_stats(raw_matrix)

    if platform_int8:
        export_matrix, method = adapt_qubo_for_platform_int8(raw_matrix)
    else:
        export_matrix = raw_matrix
        method = "raw_no_precision_adaption"

    qubo_target = Path(qubo_csv_path)
    qubo_target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(export_matrix).to_csv(qubo_target, index=False, header=False)

    ising_matrix, _ = kw.conversion.qubo_matrix_to_ising_matrix(export_matrix)
    ising_matrix = kw.ising.adjust_ising_matrix_precision(ising_matrix).astype(int)
    ising_target = ising_csv_path_for(qubo_target)
    pd.DataFrame(ising_matrix).to_csv(ising_target, index=False, header=False)

    adapted_stats = matrix_precision_stats(export_matrix)
    adapted_ising_stats = qubo_to_ising_precision_stats(export_matrix)

    return PlatformMatrixExport(
        matrix_shape=(int(export_matrix.shape[0]), int(export_matrix.shape[1])),
        qubo_csv_path=str(qubo_target),
        ising_csv_path=str(ising_target),
        precision_adaption_method=method,
        coefficient_min=float(adapted_stats["coefficient_min"]),
        coefficient_max=float(adapted_stats["coefficient_max"]),
        coefficient_abs_max=float(adapted_stats["coefficient_abs_max"]),
        int8_feasible=bool(adapted_stats["int8_feasible"]),
        ising_coefficient_min=float(adapted_ising_stats["ising_coefficient_min"]),
        ising_coefficient_max=float(adapted_ising_stats["ising_coefficient_max"]),
        ising_coefficient_abs_max=float(adapted_ising_stats["ising_coefficient_abs_max"]),
        ising_int8_feasible=bool(adapted_ising_stats["ising_int8_feasible"]),
        ising_precision=float(adapted_ising_stats["ising_precision"]),
        ising_multiplier=float(adapted_ising_stats["ising_multiplier"]),
        qubo_bit_width_feasible=bool(adapted_ising_stats["qubo_bit_width_feasible"]),
        raw_coefficient_min=float(raw_stats["coefficient_min"]),
        raw_coefficient_max=float(raw_stats["coefficient_max"]),
        raw_coefficient_abs_max=float(raw_stats["coefficient_abs_max"]),
        raw_int8_feasible=bool(raw_stats["int8_feasible"]),
        raw_ising_coefficient_min=float(raw_ising_stats["ising_coefficient_min"]),
        raw_ising_coefficient_max=float(raw_ising_stats["ising_coefficient_max"]),
        raw_ising_coefficient_abs_max=float(raw_ising_stats["ising_coefficient_abs_max"]),
        raw_ising_int8_feasible=bool(raw_ising_stats["ising_int8_feasible"]),
        raw_ising_precision=float(raw_ising_stats["ising_precision"]),
        raw_ising_multiplier=float(raw_ising_stats["ising_multiplier"]),
        raw_qubo_bit_width_feasible=bool(raw_ising_stats["qubo_bit_width_feasible"]),
    )
