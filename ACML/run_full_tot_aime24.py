from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> None:
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Game24, IMO examples, then full AIME24 baseline vs ToT comparison."
    )
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32", "auto"])
    parser.add_argument("--device-map", default=None, help="Use e.g. 'auto' only if you want accelerate device_map.")
    parser.add_argument("--output-dir", default=None)

    parser.add_argument("--skip-game24", action="store_true")
    parser.add_argument("--skip-imo", action="store_true")
    parser.add_argument("--skip-aime", action="store_true")

    parser.add_argument("--game24-beam-width", type=int, default=15)

    parser.add_argument("--imo-max-depth", type=int, default=5)
    parser.add_argument("--imo-beam-width", type=int, default=3)
    parser.add_argument("--imo-branches", type=int, default=3)
    parser.add_argument("--imo-pruning-threshold", type=float, default=3.5)
    parser.add_argument("--imo-judge-repeats", type=int, default=1)
    parser.add_argument("--imo-final-candidates", type=int, default=3)

    parser.add_argument("--aime-dataset", default="math-ai/aime24")
    parser.add_argument("--aime-split", default="test")
    parser.add_argument("--aime-local-path", default=None)
    parser.add_argument("--aime-limit", type=int, default=None, help="Default is full dataset.")
    parser.add_argument("--baseline-samples", type=int, default=1)
    parser.add_argument("--tot-max-depth", type=int, default=4)
    parser.add_argument("--tot-beam-width", type=int, default=3)
    parser.add_argument("--tot-branches", type=int, default=3)
    parser.add_argument("--tot-pruning-threshold", type=float, default=3.5)
    parser.add_argument("--tot-judge-repeats", type=int, default=1)
    parser.add_argument("--tot-final-candidates", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="Skip AIME items already present in JSONL log.")
    return parser.parse_args()


def setup_environment(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        cuda_is_initialized = False
        if hasattr(torch, "cuda") and hasattr(torch.cuda, "is_initialized"):
            cuda_is_initialized = bool(torch.cuda.is_initialized())
        if cuda_is_initialized:
            raise RuntimeError(
                "torch CUDA was initialized before CUDA_VISIBLE_DEVICES was set. "
                "Start a fresh process, or set CUDA_VISIBLE_DEVICES before python, e.g.:\n"
                f"  CUDA_VISIBLE_DEVICES={args.gpu_index} python run_full_tot_aime24.py --gpu-index 0 ..."
            )
        print("Warning: torch was imported before setup, but CUDA is not initialized yet; continuing.")


def check_torch_installation() -> None:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed in the active Python environment.\n\n"
            "Install the pinned server environment first:\n"
            "  python -m pip install --force-reinstall --no-cache-dir -r requirements-server-cu124.txt\n\n"
            "Then verify:\n"
            "  python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\"\n"
        ) from exc

    print(f"PyTorch import OK: torch={torch.__version__}, cuda_available={torch.cuda.is_available()}")


def check_transformers_stack() -> None:
    modules = [
        "numpy",
        "scipy",
        "sklearn",
        "transformers",
        "accelerate",
        "huggingface_hub",
        "datasets",
        "pandas",
    ]
    versions = {}
    try:
        for module_name in modules:
            module = importlib.import_module(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
    except Exception as exc:
        raise RuntimeError(
            "The Python ML stack is installed but internally inconsistent. "
            "Most likely numpy/scipy/scikit-learn versions do not match.\n\n"
            "Repair the active environment with:\n"
            "  python -m pip install --force-reinstall --no-cache-dir -r requirements-server-cu124.txt\n\n"
            "Then verify:\n"
            "  python - <<'PY'\n"
            "  import torch, numpy, scipy, sklearn, transformers\n"
            "  print(torch.__version__, torch.cuda.is_available())\n"
            "  print(numpy.__version__, scipy.__version__, sklearn.__version__, transformers.__version__)\n"
            "  PY\n"
        ) from exc

    print("Python ML stack import OK:")
    for module_name in modules:
        print(f"  {module_name}={versions[module_name]}")


def setup_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_slug = args.model_id.replace("/", "_").replace(":", "_")
        output_dir = Path("runs") / f"tot_aime24_{model_slug}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def install_tee(output_dir: Path):
    log_file = (output_dir / "run.log").open("a", buffering=1)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)
    return log_file, original_stdout, original_stderr


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(to_jsonable(data), ensure_ascii=False, indent=2))


def append_jsonl(path: Path, data: Any) -> None:
    with path.open("a") as f:
        f.write(json.dumps(to_jsonable(data), ensure_ascii=False) + "\n")


def to_jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [to_jsonable(v) for v in value]
    return value


def save_records_csv(records: list[Any], path: Path) -> None:
    rows = [to_jsonable(record) for record in records]
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        item_id = payload.get("item_id")
        if item_id is not None:
            completed.add(str(item_id))
    return completed


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def record_field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def game24_examples() -> list[list[int]]:
    return [
        [4, 4, 4, 4],
        [8, 8, 3, 3],
        [1, 2, 3, 4],
    ]


def imo_examples() -> list[dict[str, str]]:
    return [
        {
            "name": "Professor Oak bowls",
            "problem": """
Professor Oak is feeding his 100 Pokemon. Each Pokemon has a bowl whose capacity is a positive real number of kilograms.
These capacities are known to Professor Oak. The total capacity of all the bowls is 100 kilograms.
Professor Oak distributes 100 kilograms of food in such a way that each Pokemon receives a non-negative integer number of kilograms of food, which may be larger than the capacity of their bowl.
The dissatisfaction level of a Pokemon who received N kilograms of food and whose bowl has a capacity of C kilograms is equal to |N-C|.
Find the smallest real number D such that, regardless of the capacities of the bowls, Professor Oak can distribute the food in a way that the sum of the dissatisfaction levels over all the 100 Pokemon is at most D.
""".strip(),
        },
        {
            "name": "Signed consecutive subsequence",
            "problem": """
Determine the maximal length L of a sequence a_1, ..., a_L of positive integers satisfying both properties:
1. every term in the sequence is less than or equal to 2^2023;
2. there does not exist a consecutive subsequence a_i, a_{i+1}, ..., a_j with a choice of signs s_i, ..., s_j in {1, -1} for which s_i a_i + s_{i+1} a_{i+1} + ... + s_j a_j = 0.
""".strip(),
        },
    ]


def run_game24(runner: Any, args: argparse.Namespace, output_dir: Path) -> None:
    from tot_math_tools import bfs_game24_solve

    print("\n" + "#" * 100)
    print("GAME24 EXAMPLES")
    print("#" * 100)

    results = []
    for puzzle in game24_examples():
        print("\n" + "=" * 80)
        print(f"Game24 puzzle: {puzzle}")
        start = time.time()
        solution = bfs_game24_solve(runner, puzzle, beam_width=args.game24_beam_width)
        elapsed = time.time() - start
        record = {
            "puzzle": puzzle,
            "success": solution is not None,
            "solution": solution,
            "elapsed_sec": elapsed,
        }
        results.append(record)
        write_json(output_dir / "game24_results.json", results)
        print(f"Game24 success={record['success']} elapsed={elapsed:.1f}s")


def run_imo(runner: Any, args: argparse.Namespace, output_dir: Path) -> None:
    from tot_math_tools import tot_math_solve

    print("\n" + "#" * 100)
    print("IMO EXAMPLES")
    print("#" * 100)

    results = []
    for item in imo_examples():
        print("\n" + "=" * 100)
        print(f"IMO example: {item['name']}")
        result = tot_math_solve(
            runner,
            item["problem"],
            max_depth=args.imo_max_depth,
            beam_width=args.imo_beam_width,
            branches_per_state=args.imo_branches,
            pruning_threshold=args.imo_pruning_threshold,
            judge_repeats=args.imo_judge_repeats,
            final_candidate_count=args.imo_final_candidates,
            verbose=True,
        )
        payload = {
            "name": item["name"],
            "problem": item["problem"],
            "final_answer": result.final_answer,
            "final_response": result.final_response,
            "best_score": result.best_state.score,
            "best_evaluation": result.best_state.evaluation,
            "trajectory": result.best_state.trajectory,
            "final_candidates": result.final_candidates,
            "elapsed_sec": result.elapsed_sec,
        }
        results.append(payload)
        write_json(output_dir / "imo_results.json", results)
        (output_dir / f"imo_{len(results)}_{item['name'].lower().replace(' ', '_')}.txt").write_text(
            format_imo_text(payload)
        )
        print(f"IMO final_answer={result.final_answer} elapsed={result.elapsed_sec:.1f}s")


def format_imo_text(payload: dict[str, Any]) -> str:
    lines = [
        payload["name"],
        "=" * len(payload["name"]),
        "",
        "Problem:",
        payload["problem"],
        "",
        f"Best score: {payload['best_score']}",
        f"Final answer: {payload['final_answer']}",
        "",
        "Trajectory:",
    ]
    for idx, step in enumerate(payload["trajectory"], start=1):
        lines.extend(["", f"Step {idx}:", step])
    lines.extend(["", "Final response:", payload["final_response"]])
    return "\n".join(lines)


def run_aime24(runner: Any, args: argparse.Namespace, output_dir: Path) -> None:
    from tot_math_tools import (
        BenchmarkRecord,
        baseline_solve,
        is_correct,
        load_aime24,
        normalize_answer,
        tot_math_solve,
    )

    print("\n" + "#" * 100)
    print("FULL AIME24 BASELINE VS TOT")
    print("#" * 100)

    items = load_aime24(
        dataset_name=args.aime_dataset,
        split=args.aime_split,
        limit=args.aime_limit,
        local_path=args.aime_local_path,
    )
    print(f"Loaded AIME items: {len(items)}")

    jsonl_path = output_dir / "aime24_records.jsonl"
    csv_path = output_dir / "aime24_records.csv"
    summary_path = output_dir / "aime24_summary.json"
    completed_ids = load_completed_ids(jsonl_path) if args.resume else set()
    records: list[Any] = load_jsonl_records(jsonl_path) if args.resume else []

    if completed_ids:
        print(f"Resume mode: {len(completed_ids)} completed item ids will be skipped.")

    for idx, item in enumerate(items, start=1):
        if str(item.item_id) in completed_ids:
            print(f"\n[{idx}/{len(items)}] Skipping completed id={item.item_id}")
            continue

        gold = normalize_answer(item.answer)
        print("\n" + "=" * 100)
        print(f"[{idx}/{len(items)}] AIME id={item.item_id} gold={gold}")
        print(item.problem[:1200] + ("..." if len(item.problem) > 1200 else ""))

        start = time.time()
        baseline_answer, baseline_response = baseline_solve(
            runner,
            item.problem,
            n_samples=args.baseline_samples,
            temperature=0.0 if args.baseline_samples == 1 else 0.7,
        )
        baseline_time = time.time() - start
        baseline_ok = is_correct(baseline_answer, gold)
        print(f"Baseline answer={baseline_answer} correct={baseline_ok} time={baseline_time:.1f}s")

        tot_result = tot_math_solve(
            runner,
            item.problem,
            max_depth=args.tot_max_depth,
            beam_width=args.tot_beam_width,
            branches_per_state=args.tot_branches,
            pruning_threshold=args.tot_pruning_threshold,
            judge_repeats=args.tot_judge_repeats,
            final_candidate_count=args.tot_final_candidates,
            verbose=True,
        )
        tot_ok = is_correct(tot_result.final_answer, gold)
        print(f"ToT answer={tot_result.final_answer} correct={tot_ok} time={tot_result.elapsed_sec:.1f}s")

        record = BenchmarkRecord(
            item_id=item.item_id,
            problem=item.problem,
            gold=gold or "",
            baseline_answer=baseline_answer,
            baseline_correct=baseline_ok,
            baseline_response=baseline_response,
            baseline_time_sec=baseline_time,
            tot_answer=tot_result.final_answer,
            tot_correct=tot_ok,
            tot_response=tot_result.final_response,
            tot_score=tot_result.best_state.score,
            tot_steps=len(tot_result.best_state.trajectory),
            tot_time_sec=tot_result.elapsed_sec,
            tot_final_candidates=tot_result.final_candidates,
        )
        records.append(record)
        append_jsonl(jsonl_path, record)
        save_records_csv(records, csv_path)
        write_json(summary_path, make_summary(records))
        print_summary(records)

    write_json(summary_path, make_summary(records))
    save_records_csv(records, csv_path)
    print("\nAIME24 finished.")
    print(f"CSV: {csv_path}")
    print(f"JSONL: {jsonl_path}")
    print(f"Summary: {summary_path}")


def make_summary(records: list[Any]) -> dict[str, Any]:
    total = len(records)
    baseline_correct = sum(bool(record_field(record, "baseline_correct")) for record in records)
    tot_correct = sum(bool(record_field(record, "tot_correct")) for record in records)
    return {
        "total": total,
        "baseline_correct": baseline_correct,
        "tot_correct": tot_correct,
        "baseline_accuracy": baseline_correct / total if total else 0.0,
        "tot_accuracy": tot_correct / total if total else 0.0,
        "delta_accuracy": (tot_correct - baseline_correct) / total if total else 0.0,
    }


def print_summary(records: list[Any]) -> None:
    summary = make_summary(records)
    print("\nCurrent summary")
    print(
        f"Baseline accuracy: {summary['baseline_accuracy']:.3f} "
        f"({summary['baseline_correct']}/{summary['total']})"
    )
    print(
        f"ToT accuracy:      {summary['tot_accuracy']:.3f} "
        f"({summary['tot_correct']}/{summary['total']})"
    )
    print(f"Delta:             {summary['delta_accuracy']:+.3f}")


def main() -> None:
    args = parse_args()
    setup_environment(args)
    output_dir = setup_output_dir(args)
    log_file, original_stdout, original_stderr = install_tee(output_dir)

    try:
        print(f"Output dir: {output_dir}")
        print("Arguments:")
        print(json.dumps(vars(args), ensure_ascii=False, indent=2))
        write_json(output_dir / "config.json", vars(args))
        check_torch_installation()
        check_transformers_stack()

        from tot_math_tools import load_qwen_runner

        runner = load_qwen_runner(
            model_id=args.model_id,
            device=args.device,
            dtype=args.dtype,
            device_map=args.device_map,
        )

        if not args.skip_game24:
            run_game24(runner, args, output_dir)
        if not args.skip_imo:
            run_imo(runner, args, output_dir)
        if not args.skip_aime:
            run_aime24(runner, args, output_dir)

        print("\nDone.")
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()


if __name__ == "__main__":
    main()
