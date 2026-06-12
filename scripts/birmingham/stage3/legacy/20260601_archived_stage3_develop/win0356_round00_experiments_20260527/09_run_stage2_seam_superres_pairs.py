#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
ROOT = Path("/file/share/data_jyz/uav")
NB2_SCRIPT = ROOT / "scripts/nano_banana_2_backend_pool.py"
DEFAULT_MANIFEST = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/08_stage2_seam_superres_pairs_v1/manifest.json"
DEFAULT_ENV_FILE = WORKSPACE / "run_configs/image_backend.env"
DEFAULT_BACKEND_POOL = WORKSPACE / "run_configs/image_backend_pool_wuyinkeji_only_concurrency8.json"

PROMPT = """Use case: precise-object-edit
Asset type: top-down orthophoto super-resolution seam test.

Primary request:
Use the provided upsampled supervision image as the exact spatial reference. Create a higher-quality super-resolved version of the same image at the requested API resolution.

Hard constraints:
- Keep the same top-down orthographic view, square canvas, crop, rotation, alignment, and object layout.
- Do not add, remove, move, resize, or redesign any buildings, roads, cars, trees, shadows, lanes, walls, roofs, or ground markings.
- Do not hallucinate new semantic details. This is restoration and texture refinement, not scene generation.
- Preserve colors and material identity from the input image.
- Preserve the spatial continuation up to every image boundary so adjacent windows can be stitched after super-resolution.
- No border, no frame, no labels, no text, no watermark.

Refinement target:
- Reduce interpolation blur and mild compression softness.
- Add plausible fine texture only where the input already implies that material.
- Make roof, asphalt, vegetation, water, and pavement textures cleaner and more internally consistent while staying faithful to the source.
"""


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def find_first_image(paths: list[str]) -> str | None:
    for raw in paths:
        path = Path(raw)
        if path.exists() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            return str(path)
    return None


def run_one(task: dict[str, Any], args: argparse.Namespace, prompt_path: Path, env: dict[str, str]) -> dict[str, Any]:
    crop_id = task["crop_id"]
    out_dir = Path(task["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = Path(task["stdout_json"])
    stderr_path = Path(task["stderr_txt"])
    existing = Path(task["nb2_rgb_4096"])
    if existing.exists() and not args.force:
        return {**task, "status": "skipped_existing", "returncode": 0, "nb2_rgb_4096": str(existing)}

    cmd = [
        sys.executable,
        str(NB2_SCRIPT),
        "--prompt-file",
        str(prompt_path),
        "--image",
        task["reference_image"],
        "--aspect-ratio",
        "1:1",
        "--image-size",
        args.image_size,
        "--temperature",
        str(args.temperature),
        "--backend-pool-file",
        str(args.backend_pool_file.resolve()),
        "--provider",
        "wuyinkeji",
        "--timeout",
        str(args.timeout),
        "--max-retries",
        str(args.max_retries),
        "--max-concurrency",
        str(args.backend_max_concurrency),
        "--pool-acquire-timeout-sec",
        str(args.pool_acquire_timeout_sec),
        "--output-dir",
        str(out_dir),
        "--output-prefix",
        crop_id,
        "--raw-response",
    ]
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        proc = subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, text=True, check=False)
    raw_stdout = stdout_path.read_text(encoding="utf-8").strip()
    try:
        result = json.loads(raw_stdout)
    except json.JSONDecodeError:
        result = {"status": "failed", "raw_stdout": raw_stdout}
    image_path = find_first_image(result.get("images", []))
    status = "completed" if proc.returncode == 0 and image_path else "failed"
    if image_path and Path(image_path) != existing:
        Path(image_path).replace(existing)
        image_path = str(existing)
    return {
        **task,
        "status": status,
        "returncode": proc.returncode,
        "command": cmd,
        "stdout_json": str(stdout_path),
        "stderr_txt": str(stderr_path),
        "nb2_result": result,
        "nb2_rgb_4096": image_path,
    }


def load_rgb(path: str) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if im.size != (4096, 4096):
        raise RuntimeError(f"expected 4096x4096 NB2 output, got {im.size}: {path}")
    return im


def label_thumb(im: Image.Image, label: str) -> Image.Image:
    thumb = im.copy()
    thumb.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (thumb.width, thumb.height + 36), "white")
    out.paste(thumb, (0, 36))
    ImageDraw.Draw(out).text((8, 10), label, fill=(0, 0, 0))
    return out


def stitch_pairs(manifest: dict[str, Any], results_by_crop: dict[str, dict[str, Any]], out_dir: Path) -> list[dict[str, Any]]:
    stitched_dir = out_dir / "stitched_superres"
    stitched_dir.mkdir(parents=True, exist_ok=True)
    stitched: list[dict[str, Any]] = []
    for pair in manifest["pairs"]:
        pair_id = pair["pair_id"]
        orientation = pair["orientation"]
        a_id = pair["windows"][0]["crop_id"]
        b_id = pair["windows"][1]["crop_id"]
        a_res = results_by_crop[a_id]
        b_res = results_by_crop[b_id]
        if a_res["status"] not in {"completed", "skipped_existing"} or b_res["status"] not in {"completed", "skipped_existing"}:
            stitched.append({"pair_id": pair_id, "status": "blocked_by_failed_window", "windows": [a_res, b_res]})
            continue
        full_path = stitched_dir / f"{pair_id}_nb2_4k_stitched.png"
        thumb_path = stitched_dir / f"{pair_id}_nb2_4k_stitched_thumb.png"
        if full_path.exists() and thumb_path.exists():
            stitched.append(
                {
                    "pair_id": pair_id,
                    "status": "completed",
                    "orientation": orientation,
                    "nb2_4k_stitched": str(full_path),
                    "thumb": str(thumb_path),
                    "windows": [a_res, b_res],
                    "reused_existing_stitch": True,
                }
            )
            continue
        a = load_rgb(a_res["nb2_rgb_4096"])
        b = load_rgb(b_res["nb2_rgb_4096"])
        if orientation == "horizontal":
            combo = Image.new("RGB", (8192, 4096))
            combo.paste(a, (0, 0))
            combo.paste(b, (4096, 0))
            seam = (4096, 0, 4096, 4096)
        else:
            combo = Image.new("RGB", (4096, 8192))
            combo.paste(a, (0, 0))
            combo.paste(b, (0, 4096))
        combo.save(full_path)
        label_thumb(combo, f"{pair_id} NB2 4K stitched").save(thumb_path)
        stitched.append(
            {
                "pair_id": pair_id,
                "status": "completed",
                "orientation": orientation,
                "nb2_4k_stitched": str(full_path),
                "thumb": str(thumb_path),
                "windows": [a_res, b_res],
            }
        )
    return stitched


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run wuyinkeji NB2 4K super-resolution for stage2 seam-test pairs.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--backend-pool-file", type=Path, default=DEFAULT_BACKEND_POOL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--backend-max-concurrency", type=int, default=8)
    parser.add_argument("--pool-acquire-timeout-sec", type=float, default=900.0)
    parser.add_argument("--image-size", default="4K")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out_dir = Path(manifest["out_dir"])
    run_dir = out_dir / "nb2_superres"
    prompts_dir = out_dir / "prompts"
    logs_dir = out_dir / "logs"
    outputs_dir = out_dir / "nb2_outputs"
    for path in (run_dir, prompts_dir, logs_dir, outputs_dir):
        path.mkdir(parents=True, exist_ok=True)
    prompt_path = prompts_dir / "stage2_seam_superres_reference_locked.txt"
    prompt_path.write_text(PROMPT.strip() + "\n", encoding="utf-8")

    tasks: list[dict[str, Any]] = []
    for pair in manifest["pairs"]:
        for window in pair["windows"]:
            crop_id = window["crop_id"]
            tasks.append(
                {
                    "pair_id": pair["pair_id"],
                    "orientation": pair["orientation"],
                    "side": window["side"],
                    "crop_id": crop_id,
                    "rect": window["rect"],
                    "reference_image": window["lanczos_4096_q94_jpg"],
                    "output_dir": str(outputs_dir / crop_id),
                    "nb2_rgb_4096": str(outputs_dir / f"{crop_id}_nb2_4k.png"),
                    "stdout_json": str(logs_dir / f"{crop_id}.stdout.json"),
                    "stderr_txt": str(logs_dir / f"{crop_id}.stderr.txt"),
                }
            )

    env = os.environ.copy()
    env.update(parse_env_file(args.env_file))
    env["IMAGE_BACKEND_POOL_FILE"] = str(args.backend_pool_file.resolve())
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(run_one, task, args, prompt_path, env) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps({"crop_id": result["crop_id"], "status": result["status"], "nb2_rgb_4096": result.get("nb2_rgb_4096")}, ensure_ascii=False), flush=True)

    results_by_crop = {result["crop_id"]: result for result in results}
    stitched = stitch_pairs(manifest, results_by_crop, out_dir)
    summary = {
        "status": "completed" if all(item["status"] == "completed" for item in stitched) else "failed",
        "manifest": str(args.manifest.resolve()),
        "prompt": str(prompt_path),
        "settings": {
            "provider": "wuyinkeji",
            "backend_pool_file": str(args.backend_pool_file.resolve()),
            "workers": args.workers,
            "backend_max_concurrency": args.backend_max_concurrency,
            "image_size": args.image_size,
            "temperature": args.temperature,
            "timeout": args.timeout,
            "max_retries": args.max_retries,
        },
        "window_results": sorted(results, key=lambda x: x["crop_id"]),
        "stitched_pairs": stitched,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "summary": str(summary_path), "stitched_pairs": stitched}, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
