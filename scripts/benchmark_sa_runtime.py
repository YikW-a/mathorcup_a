from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


QUESTION_FIELDS = {
    "q1": ["travel_time", "unsatisfied_count"],
    "q2": ["travel_time", "time_window_penalty", "total_objective", "unsatisfied_count"],
    "q3": [
        "travel_time",
        "time_window_penalty",
        "total_objective",
        "iterations_completed",
        "accepted_window_moves",
    ],
    "q4": [
        "actual_vehicle_count",
        "travel_time",
        "time_window_penalty",
        "vehicle_penalty",
        "total_objective",
    ],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark SA wall-clock runtime for MathorCup A questions."
    )
    parser.add_argument(
        "--questions",
        default="q1,q2,q3,q4",
        help="Comma-separated questions to benchmark, e.g. q1,q2 or q1,q2,q3,q4.",
    )
    parser.add_argument(
        "--sa-runs-list",
        default="1,5,20",
        help="Comma-separated --sa-runs values to test, e.g. 1,5,20.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count per question and sa-runs.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Timeout seconds for each command. Default: no timeout.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to run run_mathorcup_kaiwu.py.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/benchmark",
        help="Directory for benchmark CSV/JSON/Markdown outputs.",
    )
    parser.add_argument(
        "--solver-output-dir",
        default="outputs/benchmark/solver_outputs",
        help="Directory passed to run_mathorcup_kaiwu.py --output-dir.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining benchmark cases when one command fails.",
    )
    return parser


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_int_list(value: str) -> list[int]:
    items = []
    for item in parse_csv_list(value):
        number = int(item)
        if number <= 0:
            raise ValueError("--sa-runs-list values must be positive")
        items.append(number)
    return items


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def tail_text(text: str, max_chars: int = 4000) -> str:
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def find_saved_sa_result(stdout: str) -> str | None:
    for line in stdout.splitlines():
        marker = "saved sa result to:"
        if marker in line:
            return line.split(marker, 1)[1].strip()
    return None


def load_metrics(question: str, result_path: str | None) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if not result_path:
        return metrics

    path = Path(result_path)
    if not path.exists():
        return metrics

    payload = json.loads(path.read_text(encoding="utf-8"))
    for field in QUESTION_FIELDS[question]:
        if field in payload:
            metrics[field] = payload[field]
    return metrics


def run_case(
    *,
    project_root: Path,
    python_executable: str,
    solver_output_dir: Path,
    question: str,
    sa_runs: int,
    repeat_index: int,
    timeout: float | None,
) -> dict[str, Any]:
    command = [
        python_executable,
        str(project_root / "run_mathorcup_kaiwu.py"),
        "--question",
        question,
        "--backend",
        "sa",
        "--sa-runs",
        str(sa_runs),
        "--output-dir",
        str(solver_output_dir),
    ]

    started_at = datetime.now().isoformat(timespec="seconds")
    start = time.perf_counter()
    timed_out = False
    try:
        completed = subprocess.run(
            command,
            cwd=project_root,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        returncode = completed.returncode
        stdout = completed.stdout
        stderr = completed.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        returncode = -1
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""

    elapsed = time.perf_counter() - start
    result_path = find_saved_sa_result(stdout)
    metrics = load_metrics(question, result_path)
    status = "timeout" if timed_out else ("ok" if returncode == 0 else "failed")

    record: dict[str, Any] = {
        "question": question,
        "sa_runs": sa_runs,
        "repeat_index": repeat_index,
        "status": status,
        "returncode": returncode,
        "elapsed_seconds": round(elapsed, 3),
        "seconds_per_sa_run": round(elapsed / sa_runs, 3),
        "started_at": started_at,
        "result_path": result_path or "",
        "command": " ".join(command),
        "stdout_tail": tail_text(stdout),
        "stderr_tail": tail_text(stderr),
    }
    record.update(metrics)
    return record


def write_csv(records: list[dict[str, Any]], csv_path: Path) -> None:
    base_fields = [
        "question",
        "sa_runs",
        "repeat_index",
        "status",
        "returncode",
        "elapsed_seconds",
        "seconds_per_sa_run",
        "started_at",
        "result_path",
    ]
    metric_fields = sorted({field for fields in QUESTION_FIELDS.values() for field in fields})
    fields = base_fields + metric_fields + ["command", "stdout_tail", "stderr_tail"]

    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field, "") for field in fields})


def write_markdown(records: list[dict[str, Any]], md_path: Path) -> None:
    lines = [
        "# SA Runtime Benchmark",
        "",
        "| Question | SA runs | Repeat | Status | Time(s) | s/run | Main metrics |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for record in records:
        metric_parts = []
        for field in QUESTION_FIELDS[record["question"]]:
            if field in record:
                metric_parts.append(f"{field}={record[field]}")
        metrics = "; ".join(metric_parts) if metric_parts else "-"
        lines.append(
            "| {question} | {sa_runs} | {repeat_index} | {status} | "
            "{elapsed_seconds} | {seconds_per_sa_run} | {metrics} |".format(
                metrics=metrics,
                **record,
            )
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    project_root = get_project_root()
    questions = parse_csv_list(args.questions)
    sa_runs_list = parse_int_list(args.sa_runs_list)

    valid_questions = set(QUESTION_FIELDS)
    invalid = [item for item in questions if item not in valid_questions]
    if invalid:
        raise ValueError(f"unsupported questions: {invalid}")
    if args.repeat <= 0:
        raise ValueError("--repeat must be positive")

    output_dir = project_root / args.output_dir
    solver_output_dir = project_root / args.solver_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    solver_output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    records: list[dict[str, Any]] = []

    total_cases = len(questions) * len(sa_runs_list) * args.repeat
    case_index = 0
    for question in questions:
        for sa_runs in sa_runs_list:
            for repeat_index in range(1, args.repeat + 1):
                case_index += 1
                print(
                    f"[{case_index}/{total_cases}] question={question} "
                    f"sa_runs={sa_runs} repeat={repeat_index}"
                )
                record = run_case(
                    project_root=project_root,
                    python_executable=args.python,
                    solver_output_dir=solver_output_dir,
                    question=question,
                    sa_runs=sa_runs,
                    repeat_index=repeat_index,
                    timeout=args.timeout,
                )
                records.append(record)
                print(
                    f"  status={record['status']} elapsed={record['elapsed_seconds']}s "
                    f"result={record.get('result_path') or '-'}"
                )
                if record["status"] != "ok" and not args.continue_on_error:
                    break
            if records and records[-1]["status"] != "ok" and not args.continue_on_error:
                break
        if records and records[-1]["status"] != "ok" and not args.continue_on_error:
            break

    json_path = output_dir / f"sa_runtime_{timestamp}.json"
    csv_path = output_dir / f"sa_runtime_{timestamp}.csv"
    md_path = output_dir / f"sa_runtime_{timestamp}.md"

    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(records, csv_path)
    write_markdown(records, md_path)

    print(f"saved json: {json_path}")
    print(f"saved csv: {csv_path}")
    print(f"saved markdown: {md_path}")


if __name__ == "__main__":
    main()
