#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
DEVELOP = WORKSPACE / "outputs/birmingham/stage2/develop"
LABELS_JSON = DEVELOP / "batch9_all_closed_loop_input_v1/tables/window_tile_type_labels.json"
START_CANVAS = DEVELOP / "final_center_only_mainline_complete_v1/canvas"
ENV_FILE = WORKSPACE / "run_configs/image_backend.env"
BACKEND_POOL = WORKSPACE / "run_configs/image_backend_pool_wuyinkeji_only_concurrency8.json"
LAND_PROMPT = WORKSPACE / "assets/stage2/nb2_prompts/prompt_magenta_land_v1.txt"
REMAINING_SEA_AS_LAND_POLICY = (
    "After the frozen outer layer is complete, all remaining sea windows are selected by their sea labels "
    "but exported as land tiles, using the land prompt and land writeback/review semantics; sea gate is disabled."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sea outer-BFS mainline loop: select -> export -> parallel closed-loop review -> "
            "writeback, repeated from a clean start canvas until no outer sea windows remain."
        )
    )
    parser.add_argument("--run-name", default="sea_outer_bfs_loop_mainline_v1")
    parser.add_argument("--start-canvas-root", type=Path, default=START_CANVAS)
    parser.add_argument("--labels-json", type=Path, default=LABELS_JSON)
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    parser.add_argument("--backend-pool-file", type=Path, default=BACKEND_POOL)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-count", type=int, default=0)
    parser.add_argument("--max-rounds", type=int, default=0, help="0 means run until selection is empty.")
    parser.add_argument("--outer-bfs-scale", type=int, default=16)
    parser.add_argument("--max-candidates-per-window", type=int, default=3)
    parser.add_argument("--upstream-max-retries", type=int, default=0)
    parser.add_argument("--clean", action="store_true", help="Remove existing artifacts for this run-name before starting.")
    parser.add_argument("--resume", action="store_true", help="Resume from this run-name state.json instead of starting at round00.")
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


def write_state(name: str, state: dict) -> None:
    save_json(run_dir(name) / "state.json", state)


def load_resume_state(name: str) -> tuple[list[Path], Path, list[dict], int, dict]:
    state_path = run_dir(name) / "state.json"
    if not state_path.exists():
        raise SystemExit(f"missing resume state: {state_path}")
    state = load_json(state_path)
    rounds = [dict(r) for r in state.get("rounds", [])]
    completed_rounds = [r for r in rounds if int(r.get("selected_count", 0)) > 0 and r.get("summary")]
    summaries = [Path(r["summary"]) for r in completed_rounds]
    for summary in summaries:
        if not summary.exists():
            raise SystemExit(f"missing summary from resume state: {summary}")
    current_canvas = Path(state["current_canvas"]).resolve()
    if not (current_canvas / "rgb_canvas.png").exists():
        raise SystemExit(f"missing resume canvas rgb_canvas.png: {current_canvas}")
    next_round = max([int(r.get("round", -1)) for r in completed_rounds], default=-1) + 1
    return summaries, current_canvas, rounds, next_round, state


def completed_window_indices(summary_paths: list[Path]) -> set[int]:
    completed: set[int] = set()
    for path in summary_paths:
        data = load_json(path)
        for item in data.get("applied_windows", []):
            completed.add(int(item["window_index"]))
    return completed


def failed_window_counts(summary_paths: list[Path]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for path in summary_paths:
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


def all_sea_window_indices(labels_json: Path) -> list[int]:
    labels_data = load_json(labels_json)
    labels = labels_data["labels"] if isinstance(labels_data, dict) and "labels" in labels_data else labels_data
    return sorted(int(row["window_index"]) for row in labels if str(row.get("tile_type", "")).lower() == "sea")


def write_candidate_file(name: str, filename: str, window_indices: list[int], payload: dict) -> Path:
    layer_path = run_dir(name) / filename
    payload = {
        **payload,
        "window_indices": [int(x) for x in window_indices],
    }
    save_json(layer_path, payload)
    return layer_path


def compute_new_active_layer(args: argparse.Namespace, summaries: list[Path], state: dict) -> list[int]:
    layer_index = int(state.get("active_layer_index", -1)) + 1
    probe_name = f"{args.run_name}_layer{layer_index:02d}_outer_probe"
    probe_json = DEVELOP / probe_name / "tables/selected_batch.json"
    select_cmd = [
        sys.executable,
        "scripts/stage2/11_select_typed_window_batch.py",
        "--labels-json",
        str(args.labels_json.resolve()),
        "--tile-type",
        "sea",
        "--outdir",
        str(DEVELOP.resolve()),
        "--name",
        probe_name,
        "--max-count",
        "0",
        "--outer-bfs-scale",
        str(max(0, int(args.outer_bfs_scale))),
    ]
    for summary in summaries:
        select_cmd.extend(["--exclude-summary", str(summary.resolve())])
    run(select_cmd)
    selected = load_json(probe_json)
    layer = [int(x) for x in selected.get("candidate_pool_window_indices", [])]
    state["active_layer_index"] = layer_index
    state["active_layer_indices"] = layer
    state["active_layer_probe"] = str(probe_json.resolve())
    state["active_layer_policy"] = (
        "BFS is used only to create this layer. Later batches are restricted to "
        "active_layer_indices until all of them are successfully applied."
    )
    return layer


def ensure_active_layer(args: argparse.Namespace, summaries: list[Path], state: dict) -> list[int]:
    if state.get("active_layer_indices") is None:
        if summaries:
            raise SystemExit(
                "resume state has completed summaries but no frozen active_layer_indices; "
                "refusing to recompute dynamic BFS inside an unfinished layer"
            )
        return compute_new_active_layer(args, summaries, state)

    active = {int(x) for x in state.get("active_layer_indices", [])}
    completed = completed_window_indices(summaries)
    remaining_in_layer = sorted(active - completed)
    if remaining_in_layer:
        state["active_layer_remaining_indices"] = remaining_in_layer
        return sorted(active)

    state["active_layer_remaining_indices"] = []
    return []


def main() -> int:
    args = parse_args()
    args.start_canvas_root = args.start_canvas_root.resolve()
    if not (args.start_canvas_root / "rgb_canvas.png").exists():
        raise SystemExit(f"missing start canvas rgb_canvas.png: {args.start_canvas_root}")
    if not (args.start_canvas_root / "invalid_mask.png").exists():
        raise SystemExit(f"missing start canvas invalid_mask.png: {args.start_canvas_root}")
    if args.clean:
        clean_run_targets(args.run_name)

    if args.clean and args.resume:
        raise SystemExit("--clean and --resume are mutually exclusive")

    if args.resume:
        summaries, current_canvas, rounds, round_index, state = load_resume_state(args.run_name)
        print(
            f"resuming {args.run_name}: next round {round_index:02d}, "
            f"{len(summaries)} prior summaries, canvas {current_canvas}",
            flush=True,
        )
    else:
        summaries = []
        current_canvas = args.start_canvas_root
        rounds = []
        round_index = 0
        state = {
            "run_name": args.run_name,
            "start_canvas_root": str(args.start_canvas_root),
            "current_canvas": str(current_canvas.resolve()),
            "rounds": rounds,
            "phase": "outer_frozen",
        }

    while True:
        if int(args.max_rounds) > 0 and round_index >= int(args.max_rounds):
            break

        paths = round_paths(args.run_name, round_index)
        selected_json = paths["batch_root"] / "tables/selected_batch.json"
        manifest_json = paths["input_root"] / "manifest.json"

        phase = str(state.get("phase") or "outer_frozen")
        force_export_args: list[str] = []
        if phase == "outer_frozen":
            active_layer = ensure_active_layer(args, summaries, state)
            if active_layer:
                active_remaining = [int(x) for x in state.get("active_layer_remaining_indices", active_layer)]
                candidate_indices, retry_tier_failures = least_failed_candidate_tier(active_remaining, summaries)
                candidate_file = write_candidate_file(
                    args.run_name,
                    "active_layer_window_indices.json",
                    candidate_indices,
                    {
                        "phase": "outer_frozen",
                        "active_layer_index": int(state.get("active_layer_index", 0)),
                        "retry_tier_failed_attempt_count": retry_tier_failures,
                        "active_layer_remaining_indices": active_remaining,
                        "policy": (
                            "Frozen outer layer: select from the least-failed remaining retry tier first. "
                            "Repeated failures are not removed; they are deferred until lower-failure peers have been attempted."
                        ),
                    },
                )
            else:
                phase = "remaining_sea_as_land"
                state["phase"] = phase
                state["remaining_sea_as_land_policy"] = REMAINING_SEA_AS_LAND_POLICY

        if phase == "remaining_sea_as_land":
            state["remaining_sea_as_land_policy"] = state.get("remaining_sea_as_land_policy") or REMAINING_SEA_AS_LAND_POLICY
            completed = completed_window_indices(summaries)
            remaining_sea = sorted(set(all_sea_window_indices(args.labels_json)) - completed)
            state["remaining_sea_as_land_indices"] = remaining_sea
            if not remaining_sea:
                rounds.append(
                    {
                        "round": round_index,
                        "phase": phase,
                        "selected_count": 0,
                        "selected_windows": [],
                        "status": "no_sea_windows_remaining",
                        "canvas": str(current_canvas.resolve()),
                    }
                )
                break
            candidate_indices, retry_tier_failures = least_failed_candidate_tier(remaining_sea, summaries)
            candidate_file = write_candidate_file(
                args.run_name,
                "remaining_sea_as_land_window_indices.json",
                candidate_indices,
                {
                    "phase": phase,
                    "retry_tier_failed_attempt_count": retry_tier_failures,
                    "remaining_sea_indices": remaining_sea,
                    "policy": (
                        "Select the least-failed tier among remaining sea-labeled windows, then force-export them as land "
                        "to disable sea gate. Failed windows remain eligible in later retry tiers."
                    ),
                },
            )
            force_export_args = [
                "--force-tile-type",
                "land",
                "--force-prompt-path",
                str(LAND_PROMPT.resolve()),
            ]

        select_cmd = [
            sys.executable,
            "scripts/stage2/11_select_typed_window_batch.py",
            "--labels-json",
            str(args.labels_json.resolve()),
            "--tile-type",
            "sea",
            "--outdir",
            str(DEVELOP.resolve()),
            "--name",
            paths["batch_root"].name,
            "--max-count",
            str(max(0, int(args.max_count))),
            "--outer-bfs-scale",
            str(max(0, int(args.outer_bfs_scale))),
            "--candidate-window-indices-json",
            str(candidate_file.resolve()),
        ]
        for summary in summaries:
            select_cmd.extend(["--exclude-summary", str(summary.resolve())])
        run(select_cmd)

        selected = load_json(selected_json)
        selected_count = int(selected.get("selected_batch_size", 0))
        selected_windows = selected.get("selected_batch_window_indices", [])
        print(f"round {round_index:02d} phase {phase} selected {selected_count}: {selected_windows}", flush=True)
        if selected_count <= 0:
            rounds.append(
                {
                    "round": round_index,
                    "phase": phase,
                    "selected_count": 0,
                    "selected_windows": [],
                    "status": "no_batch_selectable_for_phase",
                    "canvas": str(current_canvas.resolve()),
                }
            )
            break

        export_cmd = [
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
        export_cmd.extend(force_export_args)
        run(export_cmd)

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
                str(max(1, int(args.max_candidates_per_window))),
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
        post_completed = completed_window_indices(summaries + [summary_path])
        post_active_remaining = sorted(set(int(x) for x in state.get("active_layer_indices", [])) - post_completed)
        post_phase = "outer_frozen" if post_active_remaining and phase == "outer_frozen" else "remaining_sea_as_land"
        round_record = {
            "round": round_index,
            "phase": phase,
            "active_layer_index": int(state.get("active_layer_index", 0)),
            "selected_count": selected_count,
            "selected_windows": selected_windows,
            "applied_window_count": applied,
            "skipped_window_count": skipped,
            "summary": str(summary_path.resolve()),
            "run_results": str((paths["run_root"] / "closed_loop_results.json").resolve()),
            "canvas": str((paths["writeback_root"] / "canvas").resolve()),
            "five_panel_dir": summary.get("outputs", {}).get("five_panel_dir"),
        }
        rounds.append(round_record)
        write_state(
            args.run_name,
            {
                "run_name": args.run_name,
                "start_canvas_root": str(args.start_canvas_root),
                "current_canvas": round_record["canvas"],
                "rounds": rounds,
                "phase": post_phase,
                "active_layer_index": int(state.get("active_layer_index", 0)),
                "active_layer_indices": [int(x) for x in state.get("active_layer_indices", [])],
                "active_layer_remaining_indices": post_active_remaining,
                "active_layer_policy": state.get("active_layer_policy"),
                "active_layer_probe": state.get("active_layer_probe"),
                "remaining_sea_as_land_indices": sorted(set(all_sea_window_indices(args.labels_json)) - post_completed),
                "remaining_sea_as_land_policy": state.get("remaining_sea_as_land_policy"),
            },
        )
        print(json.dumps(round_record, ensure_ascii=False, indent=2), flush=True)

        summaries.append(summary_path)
        current_canvas = paths["writeback_root"] / "canvas"
        state["rounds"] = rounds
        state["current_canvas"] = str(current_canvas.resolve())
        state["active_layer_remaining_indices"] = post_active_remaining
        state["phase"] = post_phase
        round_index += 1

        if applied <= 0:
            print("round made no successful writebacks; stopping to avoid repeating the same failed outer layer", flush=True)
            break

    final_state = {
        "run_name": args.run_name,
        "start_canvas_root": str(args.start_canvas_root),
        "current_canvas": str(current_canvas.resolve()),
        "rounds": rounds,
        "phase": state.get("phase", "outer_frozen"),
        "active_layer_index": int(state.get("active_layer_index", 0)),
        "active_layer_indices": [int(x) for x in state.get("active_layer_indices", [])],
        "active_layer_remaining_indices": sorted(
            set(int(x) for x in state.get("active_layer_indices", [])) - completed_window_indices(summaries)
        ),
        "active_layer_policy": state.get("active_layer_policy"),
        "active_layer_probe": state.get("active_layer_probe"),
        "remaining_sea_as_land_indices": sorted(set(all_sea_window_indices(args.labels_json)) - completed_window_indices(summaries)),
        "remaining_sea_as_land_policy": state.get("remaining_sea_as_land_policy"),
        "completed": bool(rounds and rounds[-1].get("status") == "no_sea_windows_remaining"),
    }
    write_state(args.run_name, final_state)
    print(json.dumps(final_state, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
