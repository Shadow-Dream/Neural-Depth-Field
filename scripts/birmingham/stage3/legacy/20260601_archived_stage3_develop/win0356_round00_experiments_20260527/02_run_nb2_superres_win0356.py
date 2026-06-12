#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
ROOT = Path("/file/share/data_jyz/uav")
NB2_SCRIPT = ROOT / "scripts/nano_banana_2_backend_pool.py"
ENV_FILE = WORKSPACE / "run_configs/image_backend.env"
DEFAULT_MANIFEST = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/manifests/initial_input_current.json"
DEFAULT_OUT_DIR = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/02_nb2_superres_win0356_v1"

PROMPT = """Use case: precise-object-edit
Asset type: top-down orthophoto super-resolution test.

Primary request:
Use the provided upsampled supervision image as the exact spatial reference. Create a higher-quality super-resolved version of the same image at the requested API resolution.

Hard constraints:
- Keep the same top-down orthographic view, square canvas, crop, rotation, alignment, and object layout.
- Do not add, remove, move, resize, or redesign any buildings, roads, cars, trees, shadows, lanes, walls, roofs, or ground markings.
- Do not hallucinate new semantic details. This is restoration and texture refinement, not scene generation.
- Preserve colors and material identity from the input image.
- No border, no frame, no labels, no text, no watermark.

Refinement target:
- Reduce interpolation blur and mild compression softness.
- Add plausible fine texture only where the input already implies that material.
- Make roof, asphalt, vegetation, and pavement textures cleaner and more internally consistent while staying faithful to the source.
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


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def colorize_height(height: np.ndarray, valid: np.ndarray) -> np.ndarray:
    vals = height[valid]
    lo = float(np.percentile(vals, 1)) if vals.size else 0.0
    hi = float(np.percentile(vals, 99)) if vals.size else 1.0
    norm = np.zeros(height.shape, dtype=np.float32)
    if vals.size:
        norm[valid] = np.clip((height[valid] - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0)
    r = np.clip(1.5 * norm - 0.25, 0, 1)
    g = np.clip(1.5 - np.abs(2.0 * norm - 1.0), 0, 1)
    b = np.clip(1.25 - 1.5 * norm, 0, 1)
    out = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    out[~valid] = np.array([255, 0, 255], dtype=np.uint8)
    return out


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def add_label(im: Image.Image, label: str) -> Image.Image:
    im = im.convert("RGB")
    out = Image.new("RGB", (im.width, im.height + 32), "white")
    out.paste(im, (0, 32))
    ImageDraw.Draw(out).text((8, 8), label, fill=(0, 0, 0))
    return out


def thumb(path: Path, label: str, width: int = 384) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)
    return add_label(im, label)


def make_review(out_dir: Path, nb2_rgb: Path | None) -> Path:
    inputs = out_dir / "inputs"
    review_dir = out_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    panels = [
        thumb(inputs / "win0356_rgb_1024.png", "RGB 1024 input"),
        thumb(inputs / "win0356_rgb_lanczos_4096_q94.jpg", "Lanczos 4K reference JPG"),
        thumb(inputs / "win0356_height_initial_input_4096_vis.png", "height 4K NN"),
        thumb(inputs / "win0356_invalid_mask_4096_overlay.png", "invalid 4K overlay"),
        thumb(inputs / "win0356_water_mask_4096_overlay.png", "water 4K overlay"),
    ]
    if nb2_rgb is not None and nb2_rgb.exists():
        panels.append(thumb(nb2_rgb, "NB2 wuyinkeji 4K output"))
    width = max(p.width for p in panels)
    sheet = Image.new("RGB", (width, sum(p.height for p in panels) + 8 * (len(panels) - 1)), "white")
    y = 0
    for panel in panels:
        sheet.paste(panel, (0, y))
        y += panel.height + 8
    path = review_dir / "win0356_nb2_superres_review_sheet.png"
    sheet.save(path)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run wuyinkeji NB2 4K super-resolution for Stage3 win0356.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--image-size", default="4K")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and args.force:
        shutil.rmtree(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.prepare_only:
        summary_path = out_dir / "summary.json"
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if summary.get("status") == "completed":
                    print(json.dumps(summary, ensure_ascii=False, indent=2))
                    return 0
            except Exception:
                pass
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = out_dir / "inputs"
    outputs = out_dir / "outputs" / "4k_jpg_p01_reference_locked"
    prompts = out_dir / "prompts"
    logs = out_dir / "logs"
    for path in (inputs, outputs, prompts, logs):
        path.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rgb_path = Path(manifest["rgb"])
    height_path = Path(manifest["height_npy"])
    invalid_path = Path(manifest["height_invalid_mask"])
    valid_path = Path(manifest["height_valid_mask"])
    water_path = Path(manifest["water_mask"])

    prompt_path = prompts / "p01_reference_locked_sr.txt"
    prompt_path.write_text(PROMPT.strip() + "\n", encoding="utf-8")

    rgb = Image.open(rgb_path).convert("RGB")
    if rgb.size != (1024, 1024):
        raise ValueError(f"expected 1024x1024 RGB input, got {rgb.size}")
    rgb_1024 = inputs / "win0356_rgb_1024.png"
    rgb_lanczos_png = inputs / "win0356_rgb_lanczos_4096.png"
    rgb_lanczos_jpg = inputs / "win0356_rgb_lanczos_4096_q94.jpg"
    rgb.save(rgb_1024)
    rgb_4k = rgb.resize((4096, 4096), Image.Resampling.LANCZOS)
    rgb_4k.save(rgb_lanczos_png)
    rgb_4k.save(rgb_lanczos_jpg, quality=94)

    height = np.load(height_path).astype(np.float32)
    invalid = np.asarray(Image.open(invalid_path).convert("L")) > 127
    valid = np.asarray(Image.open(valid_path).convert("L")) > 127
    water = np.asarray(Image.open(water_path).convert("L")) > 127
    height_4k = np.repeat(np.repeat(height, 4, axis=0), 4, axis=1).astype(np.float32)
    invalid_4k = np.repeat(np.repeat(invalid, 4, axis=0), 4, axis=1)
    valid_4k = np.repeat(np.repeat(valid, 4, axis=0), 4, axis=1)
    water_4k = np.repeat(np.repeat(water, 4, axis=0), 4, axis=1)
    np.save(inputs / "win0356_height_initial_input_4096.npy", height_4k)
    save_mask(inputs / "win0356_height_invalid_mask_4096.png", invalid_4k)
    save_mask(inputs / "win0356_height_valid_mask_4096.png", valid_4k)
    save_mask(inputs / "win0356_water_mask_4096.png", water_4k)
    Image.fromarray(colorize_height(height_4k, valid_4k), mode="RGB").save(inputs / "win0356_height_initial_input_4096_vis.png")
    rgb_4k_arr = np.asarray(rgb_4k)
    Image.fromarray(overlay_mask(rgb_4k_arr, invalid_4k, (255, 0, 255), 0.5), mode="RGB").save(
        inputs / "win0356_invalid_mask_4096_overlay.png"
    )
    Image.fromarray(overlay_mask(rgb_4k_arr, water_4k, (0, 180, 255), 0.55), mode="RGB").save(
        inputs / "win0356_water_mask_4096_overlay.png"
    )

    prepared = {
        "status": "prepared" if args.prepare_only else "running",
        "method": "wuyinkeji Nano Banana 2 4K super-resolution with hosted public URL reference image.",
        "initial_input_manifest": str(args.manifest.resolve()),
        "prompt": str(prompt_path),
        "reference_image": str(rgb_lanczos_jpg),
        "reference_image_policy": (
            "The wuyinkeji branch in nano_banana_2_backend_pool.py copies this local image into "
            "/file/share/data_jyz/uav/image_host/images and submits its https://image.zjcode.xyz URL upstream."
        ),
        "settings": {
            "provider": "wuyinkeji",
            "model_id": "nano-banana-2",
            "image_size": args.image_size,
            "aspect_ratio": "1:1",
            "temperature": args.temperature,
            "timeout": args.timeout,
            "max_retries": args.max_retries,
        },
        "inputs": {
            "rgb_1024": str(rgb_1024),
            "rgb_lanczos_4096_png": str(rgb_lanczos_png),
            "rgb_lanczos_4096_q94_jpg": str(rgb_lanczos_jpg),
            "height_4096_npy": str(inputs / "win0356_height_initial_input_4096.npy"),
            "height_invalid_mask_4096": str(inputs / "win0356_height_invalid_mask_4096.png"),
            "height_valid_mask_4096": str(inputs / "win0356_height_valid_mask_4096.png"),
            "water_mask_4096": str(inputs / "win0356_water_mask_4096.png"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(prepared, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.prepare_only:
        review = make_review(out_dir, None)
        prepared["review_sheet"] = str(review)
        (out_dir / "summary.json").write_text(json.dumps(prepared, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(prepared, ensure_ascii=False, indent=2))
        return 0

    env = os.environ.copy()
    env.update(parse_env_file(ENV_FILE))
    cmd = [
        sys.executable,
        str(NB2_SCRIPT),
        "--prompt-file",
        str(prompt_path),
        "--image",
        str(rgb_lanczos_jpg),
        "--aspect-ratio",
        "1:1",
        "--image-size",
        str(args.image_size),
        "--temperature",
        str(args.temperature),
        "--provider",
        "wuyinkeji",
        "--timeout",
        str(args.timeout),
        "--max-retries",
        str(args.max_retries),
        "--output-dir",
        str(outputs),
        "--output-prefix",
        "win0356_nb2_4k_jpg_p01_reference_locked",
        "--raw-response",
    ]
    stdout_path = logs / "win0356_nb2_4k_jpg_p01_reference_locked.stdout.json"
    stderr_path = logs / "win0356_nb2_4k_jpg_p01_reference_locked.stderr.txt"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        proc = subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, text=True, check=False)
    raw_stdout = stdout_path.read_text(encoding="utf-8").strip()
    try:
        nb2_result = json.loads(raw_stdout)
    except json.JSONDecodeError:
        nb2_result = {"status": "failed", "raw_stdout": raw_stdout}
    nb2_images = [Path(p) for p in nb2_result.get("images", [])]
    nb2_rgb = nb2_images[0] if nb2_images else None
    review = make_review(out_dir, nb2_rgb)

    summary = dict(prepared)
    summary.update(
        {
            "status": "completed" if proc.returncode == 0 and nb2_rgb is not None and nb2_rgb.exists() else "failed",
            "command": cmd,
            "returncode": proc.returncode,
            "stdout_json": str(stdout_path),
            "stderr": str(stderr_path),
            "nb2_result": nb2_result,
            "outputs": {
                "nb2_rgb_4096": str(nb2_rgb) if nb2_rgb else None,
                "review_sheet": str(review),
                "output_dir": str(outputs),
            },
        }
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "nb2_rgb_4096": summary["outputs"]["nb2_rgb_4096"], "review": str(review)}, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
