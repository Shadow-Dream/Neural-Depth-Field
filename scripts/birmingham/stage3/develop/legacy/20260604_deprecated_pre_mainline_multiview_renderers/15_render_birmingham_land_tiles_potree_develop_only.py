#!/usr/bin/env python3
from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/data/data_jyz/uav/generation_workspace")
DEFAULT_PLAN = ROOT / "outputs/birmingham/stage3/develop/20260602_birmingham_land_tiles_1024_fourview_develop_only_v1/plan.json"
DEFAULT_VIEWER = ROOT / "outputs/birmingham/stage3/12_birmingham_full_scene_potree_v1/benchmark_fullres/viewer/index.html"
DEFAULT_NODE = ROOT / "tools/potree_bench/render_potree_camera_batch.js"
DEFAULT_SERVER = ROOT / "tools/potree_bench/range_http_server.py"
DEFAULT_CHROME = Path("/usr/bin/google-chrome")
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260602_birmingham_land_tiles_1024_fourview_develop_only_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Develop-only Birmingham land-tile batch renderer. Render every 1024x1024 land tile from four "
            "60-degree oblique Potree camera views, then run a small concurrency probe. "
            "This temporary branch must not become the default configuration."
        )
    )
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--viewer-html", type=Path, default=DEFAULT_VIEWER)
    parser.add_argument("--node-script", type=Path, default=DEFAULT_NODE)
    parser.add_argument("--server-script", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--chrome-path", type=Path, default=DEFAULT_CHROME)
    parser.add_argument("--workspace-root", type=Path, default=ROOT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--settle-ms", type=int, default=1200)
    parser.add_argument("--timeout-ms", type=int, default=180000)
    parser.add_argument("--budget", type=int, default=5_000_000)
    parser.add_argument("--display", default=":402")
    parser.add_argument(
        "--xauthority",
        type=Path,
        default=Path("/file/share/data_jyz/surgery/dejavu_deploy/runtime/xauth-nvidia-402"),
    )
    parser.add_argument("--headless", choices=["true", "false"], default="false")
    parser.add_argument(
        "--chrome-arg",
        action="append",
        default=["--use-angle=vulkan"],
        help="Repeatable extra Chrome arg. Default uses Vulkan ANGLE on the NVIDIA X display.",
    )
    parser.add_argument("--full-workers", type=int, default=1)
    parser.add_argument("--concurrency-workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--concurrency-task-limit", type=int, default=32)
    parser.add_argument("--skip-full-render", action="store_true")
    parser.add_argument("--skip-concurrency-probe", action="store_true")
    return parser.parse_args()


def run_batch(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    workers: int,
    task_limit: int | None,
    no_resume: bool,
) -> dict:
    rel_viewer = args.viewer_html.resolve().relative_to(args.workspace_root.resolve()).as_posix()
    url = (
        f"http://{args.host}:{args.port}/{rel_viewer}"
        f"?budget={args.budget}"
        f"&edl=0"
        f"&background=black"
        f"&pcPointSize=1"
        f"&pcPointSizeType=fixed"
        f"&pcPointShape=square"
    )
    command = [
        "node",
        str(args.node_script),
        "--url",
        url,
        "--plan",
        str(args.plan),
        "--output-dir",
        str(output_dir),
        "--chrome-path",
        str(args.chrome_path),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--settle-ms",
        str(args.settle_ms),
        "--timeout-ms",
        str(args.timeout_ms),
        "--workers",
        str(workers),
        "--budget",
        str(args.budget),
        "--headless",
        args.headless,
    ]
    if task_limit is not None:
        command.extend(["--task-limit", str(task_limit)])
    if no_resume:
        command.append("--no-resume")
    for chrome_arg in args.chrome_arg:
        command.extend(["--chrome-arg", chrome_arg])

    env = os.environ.copy()
    env["DISPLAY"] = args.display
    env["XAUTHORITY"] = str(args.xauthority)

    started = time.perf_counter()
    subprocess.run(command, check=True, env=env)
    elapsed_s = time.perf_counter() - started
    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["wrapper_elapsed_s"] = elapsed_s
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def wait_for_server_ready(*, host: str, port: int, timeout_s: float) -> None:
    deadline = time.perf_counter() + timeout_s
    last_error: Exception | None = None
    while time.perf_counter() < deadline:
        conn = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2.0)
            conn.request(
                "GET",
                "/outputs/birmingham/stage3/12_birmingham_full_scene_potree_v1/benchmark_fullres/octree.bin",
                headers={"Range": "bytes=0-0"},
            )
            resp = conn.getresponse()
            if resp.status == 206:
                resp.read()
                return
            last_error = RuntimeError(f"Server on {host}:{port} responded with status {resp.status}, expected 206")
            resp.read()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        finally:
            if conn is not None:
                conn.close()
        time.sleep(0.5)
    raise RuntimeError(f"Range server on {host}:{port} did not become ready") from last_error


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    if not args.plan.exists():
        raise FileNotFoundError(f"Missing plan JSON: {args.plan}")
    if not args.viewer_html.exists():
        raise FileNotFoundError(f"Missing Potree viewer: {args.viewer_html}")

    server = subprocess.Popen(
        ["python3", str(args.server_script), "--host", args.host, "--port", str(args.port), "--root", str(args.workspace_root)],
        cwd=str(args.workspace_root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wait_for_server_ready(host=args.host, port=int(args.port), timeout_s=10.0)

    summary = {
        "role": "birmingham_land_tiles_1024_fourview_render_develop_only",
        "develop_only": True,
        "do_not_use_as_default": True,
        "deprecation_note": (
            "Temporary develop branch for tile visual review. "
            "After review, this 1024x1024 setting must not be treated as a default pipeline rule."
        ),
        "inputs": {
            "plan": str(args.plan),
            "viewer_html": str(args.viewer_html),
            "node_script": str(args.node_script),
            "server_script": str(args.server_script),
            "chrome_path": str(args.chrome_path),
        },
        "settings": {
            "width": args.width,
            "height": args.height,
            "settle_ms": args.settle_ms,
            "timeout_ms": args.timeout_ms,
            "budget": args.budget,
            "display": args.display,
            "xauthority": str(args.xauthority),
            "headless": args.headless,
            "chrome_args": args.chrome_arg,
            "full_workers": args.full_workers,
            "concurrency_workers": args.concurrency_workers,
            "concurrency_task_limit": args.concurrency_task_limit,
        },
        "outputs": {},
    }

    try:
        if not args.skip_full_render:
            full_dir = args.outdir / f"renders_full_workers{int(args.full_workers)}"
            full_summary = run_batch(
                args=args,
                output_dir=full_dir,
                workers=int(args.full_workers),
                task_limit=None,
                no_resume=False,
            )
            summary["outputs"]["full_render"] = {
                "dir": str(full_dir),
                "summary_json": str(full_dir / "summary.json"),
                "counts": full_summary["counts"],
                "timings": full_summary["timings"],
            }

        if not args.skip_concurrency_probe:
            probe_root = args.outdir / "concurrency_probe"
            probe_root.mkdir(parents=True, exist_ok=True)
            probe_runs = []
            for workers in args.concurrency_workers:
                probe_dir = probe_root / f"workers_{workers}"
                probe_summary = run_batch(
                    args=args,
                    output_dir=probe_dir,
                    workers=int(workers),
                    task_limit=int(args.concurrency_task_limit),
                    no_resume=True,
                )
                probe_runs.append(
                    {
                        "workers": int(workers),
                        "dir": str(probe_dir),
                        "summary_json": str(probe_dir / "summary.json"),
                        "counts": probe_summary["counts"],
                        "timings": probe_summary["timings"],
                    }
                )
            summary["outputs"]["concurrency_probe"] = probe_runs
    finally:
        server.terminate()
        server.wait(timeout=10)

    summary_path = args.outdir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
