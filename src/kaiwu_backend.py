from __future__ import annotations

import ast
from pathlib import Path

import kaiwu as kw
from kaiwu.common import CheckpointManager as ckpt

from config import CimSolverConfig, ClassicalSolverConfig


def create_sa_solver(config: ClassicalSolverConfig | None = None):
    config = config or ClassicalSolverConfig()
    optimizer = kw.classical.SimulatedAnnealingOptimizer(
        initial_temperature=config.initial_temperature,
        alpha=config.alpha,
        cutoff_temperature=config.cutoff_temperature,
        iterations_per_t=config.iterations_per_t,
        size_limit=config.size_limit,
    )
    return kw.solver.SimpleSolver(optimizer)


def load_sdk_credentials(sdk_txt_path: str | Path) -> tuple[str, str]:
    sdk_txt_path = Path(sdk_txt_path)
    text = sdk_txt_path.read_text(encoding="utf-8").strip()
    entries = {}
    for raw_part in text.split(","):
        part = raw_part.strip()
        if not part:
            continue
        key, raw_value = part.split("=", 1)
        entries[key.strip()] = ast.literal_eval(raw_value.strip())

    user_id = entries["user_id"]
    sdk_code = entries["sdk_code"]
    return str(user_id), str(sdk_code)


def ensure_kaiwu_license(sdk_txt_path: str | Path) -> None:
    user_id, sdk_code = load_sdk_credentials(sdk_txt_path)
    kw.license.init(user_id, sdk_code)
    kw.license.ensure_license()


def create_cim_solver(config: CimSolverConfig, sdk_txt_path: str | Path):
    ensure_kaiwu_license(sdk_txt_path)
    ckpt.save_dir = config.checkpoint_dir
    optimizer = kw.cim.CIMOptimizer(
        task_name=config.task_name,
        wait=config.wait,
        interval=config.interval,
        project_no=config.project_no,
        task_mode=config.task_mode,
        sample_number=config.sample_number,
    )
    optimizer = kw.cim.PrecisionReducer(optimizer, config.precision_bits)
    return kw.solver.SimpleSolver(optimizer)
