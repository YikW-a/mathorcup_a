from dataclasses import dataclass


@dataclass(slots=True)
class ClassicalSolverConfig:
    initial_temperature: float = 100.0
    alpha: float = 0.99
    cutoff_temperature: float = 0.001
    iterations_per_t: int = 100
    size_limit: int = 100


@dataclass(slots=True)
class CimSolverConfig:
    task_name: str
    wait: bool = True
    interval: int = 1
    project_no: str | None = None
    task_mode: str = "quota"
    sample_number: int = 10
    precision_bits: int = 8
    checkpoint_dir: str = "./tmp"
