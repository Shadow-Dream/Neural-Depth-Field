#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/data/data_jyz/uav/generation_workspace")
DEFAULT_VIEWER_HTML = ROOT / "outputs/birmingham/stage3/12_birmingham_full_scene_potree_v1/viewer/index.html"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/13_birmingham_potree_benchmark_v1"
DEFAULT_NODE_BENCH = ROOT / "tools/potree_bench/run_potree_benchmark.js"
DEFAULT_CHROME = Path("/usr/bin/google-chrome")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a headless Chrome benchmark against the local Birmingham Potree viewer."
    )
    parser.add_argument("--viewer-html", type=Path, default=DEFAULT_VIEWER_HTML)
    parser.add_argument("--workspace-root", type=Path, default=ROOT)
    parser.add_argument("--node-bench", type=Path, default=DEFAULT_NODE_BENCH)
    parser.add_argument("--chrome-path", type=Path, default=DEFAULT_CHROME)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--budgets", default="1000000,3000000,5000000")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--warmup-ms", type=int, default=4000)
    parser.add_argument("--measure-ms", type=int, default=5000)
    parser.add_argument("--timeout-ms", type=int, default=180000)
    parser.add_argument("--display")
    parser.add_argument("--xauthority", type=Path)
    parser.add_argument("--headless", choices=["true", "false"], default="true")
    parser.add_argument(
        "--chrome-arg",
        action="append",
        default=[],
        help="Repeatable extra Chrome launch arg, e.g. --chrome-arg=--use-angle=vulkan",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    rel_viewer = args.viewer_html.resolve().relative_to(args.workspace_root.resolve()).as_posix()
    budgets = [int(item.strip()) for item in args.budgets.split(",") if item.strip()]

    server = subprocess.Popen(
        ["python3", "-m", "http.server", str(args.port), "--bind", args.host],
        cwd=str(args.workspace_root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(2.0)

    started = time.perf_counter()
    runs = []
    bench_env = os.environ.copy()
    if args.display:
        bench_env["DISPLAY"] = args.display
    if args.xauthority:
        bench_env["XAUTHORITY"] = str(args.xauthority)
    try:
        for budget in budgets:
            output_json = args.outdir / f"budget_{budget}.json"
            url = f"http://{args.host}:{args.port}/{rel_viewer}?budget={budget}"
            command = [
                "node",
                str(args.node_bench),
                "--url",
                url,
                "--chrome-path",
                str(args.chrome_path),
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--warmup-ms",
                str(args.warmup_ms),
                "--measure-ms",
                str(args.measure_ms),
                "--timeout-ms",
                str(args.timeout_ms),
                "--headless",
                args.headless,
                "--output",
                str(output_json),
                "--screenshot",
                str(args.outdir / f"budget_{budget}.png"),
            ]
            for chrome_arg in args.chrome_arg:
                command.extend(["--chrome-arg", chrome_arg])
            subprocess.run(command, check=True, env=bench_env)
            runs.append(json.loads(output_json.read_text(encoding="utf-8")))
    finally:
        server.terminate()
        server.wait(timeout=10)

    elapsed_s = time.perf_counter() - started
    summary = {
        "role": "birmingham_potree_benchmark",
        "inputs": {
            "viewer_html": str(args.viewer_html),
            "node_bench": str(args.node_bench),
            "chrome_path": str(args.chrome_path),
        },
        "settings": {
            "host": args.host,
            "port": args.port,
            "budgets": budgets,
            "width": args.width,
            "height": args.height,
            "warmup_ms": args.warmup_ms,
            "measure_ms": args.measure_ms,
            "timeout_ms": args.timeout_ms,
            "display": args.display,
            "xauthority": str(args.xauthority) if args.xauthority else None,
            "headless": args.headless,
            "chrome_args": args.chrome_arg,
        },
        "runs": runs,
        "elapsed_s": elapsed_s,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
