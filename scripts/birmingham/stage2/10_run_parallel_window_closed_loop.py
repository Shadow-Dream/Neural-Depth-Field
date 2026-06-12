#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


WORKSPACE = Path("/data/data_jyz/uav/generation_workspace")
DEFAULT_ENV_FILE = WORKSPACE / "run_configs/image_backend.env"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an exported Stage 2 batch by splitting windows into parallel closed-loop processes."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--backend-pool-file", type=Path, default=None)
    parser.add_argument("--backend-max-parallel-backends", type=int, default=1)
    parser.add_argument("--generation-workers-per-window", type=int, default=1)
    parser.add_argument("--review-workers-per-window", type=int, default=1)
    parser.add_argument("--max-candidates-per-window", type=int, default=3)
    parser.add_argument("--upstream-max-retries", type=int, default=0)
    parser.add_argument(
        "--hard-edge-vlm-gate-policy",
        choices=("auto", "enable", "disable"),
        default="auto",
        help="auto enables hard-edge VLM only for sea/estuary rows and disables it for land/river rows.",
    )
    parser.add_argument(
        "--disable-hard-edge-vlm-gate",
        action="store_true",
        help="Compatibility alias for --hard-edge-vlm-gate-policy disable.",
    )
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--writeback-outdir", type=Path, default=None)
    parser.add_argument("--writeback-mode", choices=("center_only", "sam_blend"), default="center_only")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def split_manifest(source: dict[str, Any], row: dict[str, Any], outpath: Path) -> None:
    payload = dict(source)
    payload["selected"] = [row]
    payload["selected_count"] = 1
    save_json(outpath, payload)


def run_cmd(cmd: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(WORKSPACE),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def hard_edge_enabled_for_row(row: dict[str, Any], args: argparse.Namespace) -> bool:
    if args.disable_hard_edge_vlm_gate or args.hard_edge_vlm_gate_policy == "disable":
        return False
    if args.hard_edge_vlm_gate_policy == "enable":
        return True
    tile_type = str(row.get("tile_type", "")).strip().lower()
    return tile_type in {"sea", "estuary"}


def run_one(row: dict[str, Any], source: dict[str, Any], args: argparse.Namespace, env: dict[str, str]) -> dict[str, Any]:
    window_index = int(row["window_index"])
    run_dir = args.outdir / f"win{window_index:04d}"
    manifest_path = args.outdir / "manifests" / f"win{window_index:04d}.manifest.json"
    split_manifest(source, row, manifest_path)

    cmd = [
        sys.executable,
        "scripts/stage2/04_run_nb2_closed_loop_review.py",
        "--manifest",
        str(manifest_path.resolve()),
        "--outdir",
        str(run_dir.resolve()),
        "--env-file",
        str(args.env_file.resolve()),
        "--generation-workers",
        str(max(1, int(args.generation_workers_per_window))),
        "--review-workers",
        str(max(1, int(args.review_workers_per_window))),
        "--backend-max-parallel-backends",
        str(max(1, int(args.backend_max_parallel_backends))),
        "--max-candidates-per-window",
        str(max(1, int(args.max_candidates_per_window))),
        "--upstream-max-retries",
        str(max(0, int(args.upstream_max_retries))),
    ]
    hard_edge_enabled = hard_edge_enabled_for_row(row, args)
    if not hard_edge_enabled:
        cmd.append("--disable-hard-edge-vlm-gate")
    if args.backend_pool_file is not None:
        cmd.extend(["--backend-pool-file", str(args.backend_pool_file.resolve())])
    if args.force:
        cmd.append("--force")
    if args.clean:
        cmd.extend(["--clean", "--no-resume"])

    proc = run_cmd(cmd, env)
    log_dir = args.outdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"win{window_index:04d}.stdout.log").write_text(proc.stdout, encoding="utf-8")
    (log_dir / f"win{window_index:04d}.stderr.log").write_text(proc.stderr, encoding="utf-8")

    result_path = run_dir / "closed_loop_results.json"
    if proc.returncode not in {0, 1} or not result_path.exists():
        return {
            "window_index": window_index,
            "returncode": proc.returncode,
            "status": "runner_failed",
            "tile_type": str(row.get("tile_type", "")).strip().lower(),
            "hard_edge_vlm_gate_enabled": hard_edge_enabled,
            "result_path": str(result_path.resolve()),
        }
    data = load_json(result_path)
    tile = (data.get("tiles") or [{}])[0]
    return {
        "window_index": window_index,
        "returncode": proc.returncode,
        "status": tile.get("status", "missing_tile"),
        "tile_type": str(row.get("tile_type", "")).strip().lower(),
        "hard_edge_vlm_gate_enabled": hard_edge_enabled,
        "result_path": str(result_path.resolve()),
    }


def merge_results(source: dict[str, Any], outdir: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    tiles: list[dict[str, Any]] = []
    for item in sorted(results, key=lambda x: int(x["window_index"])):
        path = Path(item["result_path"])
        if not path.exists():
            continue
        data = load_json(path)
        tiles.extend(data.get("tiles") or [])

    manifest = {
        "method": "parallel per-window closed-loop runner; each window is processed by one 04_run_nb2_closed_loop_review.py process",
        "source_manifest": str(Path(source.get("manifest_path", "")).resolve()) if source.get("manifest_path") else None,
        "prompt_catalog": source.get("prompt_catalog"),
        "default_prompt": source.get("prompt"),
        "review_gate_policy": {
            "hard_edge_vlm_gate": "auto_by_tile_type: enabled for sea/estuary, disabled for land/river unless overridden",
        },
        "window_results": sorted(results, key=lambda x: int(x["window_index"])),
        "tiles": sorted(tiles, key=lambda t: int(t.get("index", 0))),
    }
    manifest["completed_count"] = sum(1 for tile in manifest["tiles"] if tile.get("status") == "completed")
    manifest["failed_count"] = sum(1 for tile in manifest["tiles"] if tile.get("status") != "completed")
    candidates = [
        candidate
        for tile in manifest["tiles"]
        for wave in tile.get("waves", [])
        for candidate in wave.get("candidates", [])
    ]
    manifest["candidate_generation_failed_count"] = sum(1 for c in candidates if c.get("status") == "failed")
    manifest["candidate_upstream_failure_attempt_count"] = sum(int(c.get("upstream_failure_count") or 0) for c in candidates)
    manifest["candidate_review_reject_count"] = sum(
        1
        for c in candidates
        if c.get("status") == "completed" and not bool((c.get("screening_review") or {}).get("keep"))
    )
    save_json(outdir / "closed_loop_results.json", manifest)
    return manifest


def run_writeback(args: argparse.Namespace) -> None:
    if args.writeback_outdir is None:
        return
    cmd = [
        sys.executable,
        "scripts/stage2/08_writeback_next_round_branch_results.py",
        "--manifest",
        str(args.manifest.resolve()),
        "--run-results",
        str((args.outdir / "closed_loop_results.json").resolve()),
        "--outdir",
        str(args.writeback_outdir.resolve()),
        "--mode",
        args.writeback_mode,
        "--clean",
    ]
    proc = subprocess.run(cmd, cwd=str(WORKSPACE), text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"writeback failed with code {proc.returncode}: {' '.join(cmd)}")


def main() -> int:
    args = parse_args()
    args.outdir = args.outdir.resolve()
    if args.clean and args.outdir.exists():
        shutil.rmtree(args.outdir)
    args.outdir.mkdir(parents=True, exist_ok=True)

    source = load_json(args.manifest.resolve())
    source["manifest_path"] = str(args.manifest.resolve())
    rows = list(source.get("selected") or [])
    if not rows:
        raise SystemExit("manifest has no selected rows")

    env = os.environ.copy()
    if args.env_file.exists():
        for raw in args.env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" in line:
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip().strip('"').strip("'")

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = [executor.submit(run_one, row, source, args, env) for row in rows]
        for future in as_completed(futures):
            item = future.result()
            results.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)

    merged = merge_results(source, args.outdir, results)
    run_writeback(args)
    print(
        json.dumps(
            {
                "outdir": str(args.outdir),
                "closed_loop_results": str((args.outdir / "closed_loop_results.json").resolve()),
                "completed_count": merged["completed_count"],
                "failed_count": merged["failed_count"],
                "writeback_outdir": str(args.writeback_outdir.resolve()) if args.writeback_outdir else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
