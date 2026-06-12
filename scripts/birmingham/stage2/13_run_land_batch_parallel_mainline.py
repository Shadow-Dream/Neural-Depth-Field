#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from writeback_common import center_mask_from_row, load_mask, resolve_source_invalid_local


WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
DEVELOP = WORKSPACE / "outputs/birmingham/stage2/develop"
LABELS_JSON = DEVELOP / "batch9_all_closed_loop_input_v1/tables/window_tile_type_labels.json"
START_CANVAS = DEVELOP / "sea_outer_bfs_loop_mainline_v1_round19_writeback/canvas"
ENV_FILE = WORKSPACE / "run_configs/image_backend.env"
BACKEND_POOL = WORKSPACE / "run_configs/image_backend_pool_wuyinkeji_only_concurrency8.json"
BOOTSTRAP_SUMMARY = DEVELOP / "land_completion_mainline_v1_round00_writeback/summary.json"
BOOTSTRAP_RUN_RESULTS = DEVELOP / "land_completion_mainline_v1_round00_run/closed_loop_results.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Land mainline loop: select -> export -> parallel closed-loop review -> writeback until land is complete."
    )
    parser.add_argument("--run-name", default="land_completion_mainline_v1")
    parser.add_argument("--start-canvas-root", type=Path, default=START_CANVAS)
    parser.add_argument("--labels-json", type=Path, default=LABELS_JSON)
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    parser.add_argument("--backend-pool-file", type=Path, default=BACKEND_POOL)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-count", type=int, default=0)
    parser.add_argument("--max-rounds", type=int, default=0, help="0 means run until all land windows are handled.")
    parser.add_argument("--max-candidates-per-window", type=int, default=3)
    parser.add_argument("--retry-max-candidates-per-window", type=int, default=8)
    parser.add_argument("--retry-candidates-after-failures", type=int, default=2)
    parser.add_argument("--upstream-max-retries", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bootstrap-round00", action="store_true", default=True)
    parser.add_argument("--no-bootstrap-round00", dest="bootstrap_round00", action="store_false")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(WORKSPACE), text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def run_dir(run_name: str) -> Path:
    return DEVELOP / run_name


def clean_run_targets(name: str) -> None:
    prefix = f"{name}_round"
    for path in DEVELOP.glob(f"{prefix}*"):
        if path.is_dir():
            shutil.rmtree(path)
    state = run_dir(name)
    if state.exists():
        shutil.rmtree(state)


def round_paths(name: str, round_index: int) -> dict[str, Path]:
    prefix = f"{name}_round{round_index:02d}"
    return {
        "batch_root": DEVELOP / f"{prefix}_windows",
        "input_root": DEVELOP / f"{prefix}_inputs",
        "run_root": DEVELOP / f"{prefix}_run",
        "writeback_root": DEVELOP / f"{prefix}_writeback",
    }


def all_land_window_indices(labels_json: Path) -> list[int]:
    labels_data = load_json(labels_json)
    labels = labels_data["labels"] if isinstance(labels_data, dict) and "labels" in labels_data else labels_data
    return sorted(int(row["window_index"]) for row in labels if str(row.get("tile_type", "")).lower() == "land")


def completed_window_indices(summary_paths: list[Path]) -> set[int]:
    completed: set[int] = set()
    for path in summary_paths:
        if not path.exists():
            continue
        data = load_json(path)
        for item in data.get("applied_windows", []):
            completed.add(int(item["window_index"]))
    return completed


def failed_window_counts(summary_paths: list[Path]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for path in summary_paths:
        if not path.exists():
            continue
        data = load_json(path)
        for item in data.get("skipped_windows", []):
            idx = int(item["window_index"])
            counts[idx] = counts.get(idx, 0) + 1
    return counts


def least_failed_candidate_tier(window_indices: list[int], summary_paths: list[Path]) -> tuple[list[int], int]:
    if not window_indices:
        return [], 0
    failures = failed_window_counts(summary_paths)
    min_failures = min(int(failures.get(int(idx), 0)) for idx in window_indices)
    return [int(idx) for idx in window_indices if int(failures.get(int(idx), 0)) == min_failures], min_failures


def write_candidate_file(name: str, window_indices: list[int], payload: dict) -> Path:
    path = run_dir(name) / "land_candidate_window_indices.json"
    save_json(path, {**payload, "window_indices": [int(x) for x in window_indices]})
    return path


def land_center_branch_pixels(row: dict) -> int:
    exported_writeback = load_mask(row["outputs"]["writeback_mask"])
    source_invalid = resolve_source_invalid_local(row)
    center = center_mask_from_row(row, exported_writeback.shape)
    return int((center & (source_invalid | exported_writeback)).sum())


def filter_manifest_to_writeable_land(manifest_path: Path) -> list[int]:
    manifest = load_json(manifest_path)
    kept: list[dict] = []
    no_op_rows: list[dict] = []
    for row in manifest.get("selected", []):
        pixels = land_center_branch_pixels(row)
        row["land_center_branch_pixels"] = pixels
        if pixels > 0:
            kept.append(row)
        else:
            no_op_rows.append(
                {
                    "window_index": int(row["window_index"]),
                    "tile_index": int(row["index"]),
                    "xyxy": [int(row["x0"]), int(row["y0"]), int(row["x1"]), int(row["y1"])],
                    "reason": "land_center_branch_pixels_is_zero",
                    "land_center_branch_pixels": pixels,
                    "review": row.get("review"),
                }
            )
    if no_op_rows:
        manifest["selected_before_no_op_filter_count"] = len(manifest.get("selected", []))
        manifest["selected"] = kept
        manifest["selected_count"] = len(kept)
        manifest["land_no_op_windows"] = no_op_rows
        manifest["land_no_op_policy"] = (
            "A land window with zero center_mask & (source_invalid | writeback_mask) has no canvas pixels "
            "that can be written by the land branch; it is marked handled without generation."
        )
        save_json(manifest_path, manifest)
    return [int(row["window_index"]) for row in no_op_rows]


def bootstrap_state(args: argparse.Namespace) -> tuple[list[Path], Path, list[dict], int, dict]:
    if args.bootstrap_round00 and BOOTSTRAP_SUMMARY.exists():
        summary = load_json(BOOTSTRAP_SUMMARY)
        canvas = Path(summary["outputs"]["rgb_canvas"]).parent.resolve()
        record = {
            "round": 0,
            "phase": "land",
            "selected_count": int(summary.get("applied_window_count", 0)) + int(summary.get("skipped_window_count", 0)),
            "selected_windows": [int(item["window_index"]) for item in summary.get("applied_windows", []) + summary.get("skipped_windows", [])],
            "applied_window_count": int(summary.get("applied_window_count", 0)),
            "skipped_window_count": int(summary.get("skipped_window_count", 0)),
            "summary": str(BOOTSTRAP_SUMMARY.resolve()),
            "run_results": str(BOOTSTRAP_RUN_RESULTS.resolve()) if BOOTSTRAP_RUN_RESULTS.exists() else None,
            "canvas": str(canvas),
            "five_panel_dir": summary.get("outputs", {}).get("five_panel_dir"),
            "bootstrap_source": "existing confirmed land round00",
        }
        state = {
            "run_name": args.run_name,
            "start_canvas_root": str(args.start_canvas_root.resolve()),
            "current_canvas": str(canvas),
            "rounds": [record],
            "no_op_land_window_indices": [],
            "phase": "land",
        }
        return [BOOTSTRAP_SUMMARY.resolve()], canvas, [record], 1, state

    current_canvas = args.start_canvas_root.resolve()
    state = {
        "run_name": args.run_name,
        "start_canvas_root": str(current_canvas),
        "current_canvas": str(current_canvas),
        "rounds": [],
        "no_op_land_window_indices": [],
        "phase": "land",
    }
    return [], current_canvas, [], 0, state


def load_resume_state(name: str) -> tuple[list[Path], Path, list[dict], int, dict]:
    state_path = run_dir(name) / "state.json"
    if not state_path.exists():
        raise SystemExit(f"missing resume state: {state_path}")
    state = load_json(state_path)
    rounds = [dict(r) for r in state.get("rounds", [])]
    summaries = [Path(r["summary"]) for r in rounds if int(r.get("selected_count", 0)) > 0 and r.get("summary")]
    for summary in summaries:
        if not summary.exists():
            raise SystemExit(f"missing summary from resume state: {summary}")
    current_canvas = Path(state["current_canvas"]).resolve()
    if not (current_canvas / "rgb_canvas.png").exists():
        raise SystemExit(f"missing resume canvas rgb_canvas.png: {current_canvas}")
    next_round = max([int(r.get("round", -1)) for r in rounds], default=-1) + 1
    return summaries, current_canvas, rounds, next_round, state


def main() -> int:
    args = parse_args()
    args.start_canvas_root = args.start_canvas_root.resolve()
    if args.clean and args.resume:
        raise SystemExit("--clean and --resume are mutually exclusive")
    if args.clean:
        clean_run_targets(args.run_name)

    if args.resume:
        summaries, current_canvas, rounds, round_index, state = load_resume_state(args.run_name)
    else:
        summaries, current_canvas, rounds, round_index, state = bootstrap_state(args)

    all_land = set(all_land_window_indices(args.labels_json))
    no_op = {int(x) for x in state.get("no_op_land_window_indices", [])}

    while True:
        if int(args.max_rounds) > 0 and round_index >= int(args.max_rounds):
            break

        completed = completed_window_indices(summaries)
        remaining = sorted(all_land - completed - no_op)
        if not remaining:
            rounds.append(
                {
                    "round": round_index,
                    "phase": "land",
                    "selected_count": 0,
                    "selected_windows": [],
                    "status": "no_land_windows_remaining",
                    "canvas": str(current_canvas.resolve()),
                }
            )
            break

        candidate_indices, retry_tier_failures = least_failed_candidate_tier(remaining, summaries)
        candidate_file = write_candidate_file(
            args.run_name,
            candidate_indices,
            {
                "phase": "land",
                "retry_tier_failed_attempt_count": retry_tier_failures,
                "remaining_land_indices": remaining,
                "no_op_land_window_indices": sorted(no_op),
                "policy": "Select the least-failed tier among remaining land windows; no-op center-empty windows are excluded.",
            },
        )

        paths = round_paths(args.run_name, round_index)
        selected_json = paths["batch_root"] / "tables/selected_batch.json"
        manifest_json = paths["input_root"] / "manifest.json"

        select_cmd = [
            sys.executable,
            "scripts/stage2/11_select_typed_window_batch.py",
            "--labels-json",
            str(args.labels_json.resolve()),
            "--tile-type",
            "land",
            "--outdir",
            str(DEVELOP.resolve()),
            "--name",
            paths["batch_root"].name,
            "--max-count",
            str(max(0, int(args.max_count))),
            "--outer-bfs-scale",
            "0",
            "--candidate-window-indices-json",
            str(candidate_file.resolve()),
        ]
        for summary in summaries:
            select_cmd.extend(["--exclude-summary", str(summary.resolve())])
        run(select_cmd)

        selected = load_json(selected_json)
        selected_count = int(selected.get("selected_batch_size", 0))
        selected_windows = [int(x) for x in selected.get("selected_batch_window_indices", [])]
        print(f"round {round_index:02d} selected {selected_count}: {selected_windows}", flush=True)
        if selected_count <= 0:
            rounds.append(
                {
                    "round": round_index,
                    "phase": "land",
                    "selected_count": 0,
                    "selected_windows": [],
                    "status": "no_batch_selectable_for_land",
                    "canvas": str(current_canvas.resolve()),
                }
            )
            break

        run(
            [
                sys.executable,
                "scripts/stage2/07_export_next_round_batch_inputs.py",
                "--canvas-root",
                str(current_canvas.resolve()),
                "--selected-batch-json",
                str(selected_json.resolve()),
                "--outdir",
                str(paths["input_root"].resolve()),
                "--clean",
            ]
        )

        round_no_ops = filter_manifest_to_writeable_land(manifest_json)
        no_op.update(round_no_ops)
        if round_no_ops:
            print(f"round {round_index:02d} no-op land windows: {round_no_ops}", flush=True)
        manifest = load_json(manifest_json)
        runnable_count = len(manifest.get("selected", []))
        if runnable_count <= 0:
            round_record = {
                "round": round_index,
                "phase": "land",
                "selected_count": selected_count,
                "selected_windows": selected_windows,
                "applied_window_count": 0,
                "skipped_window_count": 0,
                "no_op_window_count": len(round_no_ops),
                "no_op_windows": round_no_ops,
                "canvas": str(current_canvas.resolve()),
                "status": "all_selected_windows_no_op",
            }
            rounds.append(round_record)
            state.update(
                {
                    "current_canvas": str(current_canvas.resolve()),
                    "rounds": rounds,
                    "no_op_land_window_indices": sorted(no_op),
                    "remaining_land_indices": sorted(all_land - completed_window_indices(summaries) - no_op),
                }
            )
            save_json(run_dir(args.run_name) / "state.json", state)
            round_index += 1
            continue

        round_candidates = (
            int(args.retry_max_candidates_per_window)
            if int(retry_tier_failures) >= int(args.retry_candidates_after_failures)
            else int(args.max_candidates_per_window)
        )
        run(
            [
                sys.executable,
                "scripts/stage2/10_run_parallel_window_closed_loop.py",
                "--manifest",
                str(manifest_json.resolve()),
                "--outdir",
                str(paths["run_root"].resolve()),
                "--workers",
                str(max(1, int(args.workers))),
                "--env-file",
                str(args.env_file.resolve()),
                "--backend-pool-file",
                str(args.backend_pool_file.resolve()),
                "--backend-max-parallel-backends",
                "1",
                "--generation-workers-per-window",
                "1",
                "--review-workers-per-window",
                "1",
                "--max-candidates-per-window",
                str(max(1, round_candidates)),
                "--upstream-max-retries",
                str(max(0, int(args.upstream_max_retries))),
                "--hard-edge-vlm-gate-policy",
                "auto",
                "--force",
                "--clean",
                "--writeback-outdir",
                str(paths["writeback_root"].resolve()),
                "--writeback-mode",
                "center_only",
            ]
        )

        summary_path = paths["writeback_root"] / "summary.json"
        summary = load_json(summary_path)
        applied = int(summary.get("applied_window_count", 0))
        skipped = int(summary.get("skipped_window_count", 0))
        summaries.append(summary_path)
        current_canvas = paths["writeback_root"] / "canvas"
        round_record = {
            "round": round_index,
            "phase": "land",
            "selected_count": selected_count,
            "runnable_count": runnable_count,
            "selected_windows": selected_windows,
            "applied_window_count": applied,
            "skipped_window_count": skipped,
            "no_op_window_count": len(round_no_ops),
            "no_op_windows": round_no_ops,
            "retry_tier_failed_attempt_count": retry_tier_failures,
            "max_candidates_per_window": round_candidates,
            "summary": str(summary_path.resolve()),
            "run_results": str((paths["run_root"] / "closed_loop_results.json").resolve()),
            "canvas": str(current_canvas.resolve()),
            "five_panel_dir": summary.get("outputs", {}).get("five_panel_dir"),
        }
        rounds.append(round_record)
        completed_after = completed_window_indices(summaries)
        state.update(
            {
                "run_name": args.run_name,
                "start_canvas_root": str(args.start_canvas_root.resolve()),
                "current_canvas": str(current_canvas.resolve()),
                "rounds": rounds,
                "phase": "land",
                "no_op_land_window_indices": sorted(no_op),
                "remaining_land_indices": sorted(all_land - completed_after - no_op),
                "completed_land_window_count": len(all_land & completed_after),
                "total_land_window_count": len(all_land),
            }
        )
        save_json(run_dir(args.run_name) / "state.json", state)
        print(json.dumps(round_record, ensure_ascii=False, indent=2), flush=True)
        round_index += 1

    completed_final = completed_window_indices(summaries)
    final_state = {
        **state,
        "run_name": args.run_name,
        "start_canvas_root": str(args.start_canvas_root.resolve()),
        "current_canvas": str(current_canvas.resolve()),
        "rounds": rounds,
        "phase": "land",
        "no_op_land_window_indices": sorted(no_op),
        "remaining_land_indices": sorted(all_land - completed_final - no_op),
        "completed_land_window_count": len(all_land & completed_final),
        "total_land_window_count": len(all_land),
        "completed": not bool(all_land - completed_final - no_op),
    }
    save_json(run_dir(args.run_name) / "state.json", final_state)
    print(json.dumps(final_state, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
