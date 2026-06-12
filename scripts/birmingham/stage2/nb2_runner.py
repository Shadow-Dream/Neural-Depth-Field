#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
STAGE2 = ROOT / "generation_workspace/outputs/birmingham/stage2"
SOURCE_DIR = STAGE2 / "03_nb2_default_coastline_inputs_v1"
SOURCE_MANIFEST = SOURCE_DIR / "manifest.json"
DEFAULT_OUTDIR = STAGE2 / "04_nb2_default_runner_debug_v1"
NB2_SCRIPT = ROOT / "scripts/nano_banana_2_backend_pool.py"
ENV_FILE = ROOT / "generation_workspace/run_configs/image_backend.env"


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


DEFAULT_PROXY = parse_env_file(ENV_FILE).get("IMAGE_PROXY")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NB2 default coastline repeat/debug generation.")
    parser.add_argument("--manifest", type=Path, default=SOURCE_MANIFEST)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--proxy", default=DEFAULT_PROXY)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--sleep-between-tasks-sec", type=float, default=10.0)
    parser.add_argument("--sleep-between-attempts-sec", type=float, default=20.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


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


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_label(im: Image.Image, text: str, size: int = 15) -> Image.Image:
    f = font(size)
    im = im.convert("RGB")
    out = Image.new("RGB", (im.width, im.height + 32), "white")
    out.paste(im, (0, 32))
    ImageDraw.Draw(out).text((8, 8), text, fill=(0, 0, 0), font=f)
    return out


def thumb(im: Image.Image, width: int = 250) -> Image.Image:
    return im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)


def residual_stats(output_arr: np.ndarray, mask: np.ndarray) -> dict[str, dict[str, int]]:
    magenta_exact = (output_arr[:, :, 0] == 255) & (output_arr[:, :, 1] == 0) & (output_arr[:, :, 2] == 255)
    magenta_near = (
        (np.abs(output_arr[:, :, 0].astype(np.int16) - 255) <= 18)
        & (output_arr[:, :, 1] <= 70)
        & (np.abs(output_arr[:, :, 2].astype(np.int16) - 255) <= 18)
    )
    magenta_like = (output_arr[:, :, 0] >= 220) & (output_arr[:, :, 1] <= 70) & (output_arr[:, :, 2] >= 220)
    outside = ~mask
    return {
        "full_image": {
            "pixels": int(mask.size),
            "exact": int(magenta_exact.sum()),
            "near_linf18": int(magenta_near.sum()),
            "magenta_like_r220_b220_g70": int(magenta_like.sum()),
        },
        "inside_visual_mask": {
            "pixels": int(mask.sum()),
            "exact": int((magenta_exact & mask).sum()),
            "near_linf18": int((magenta_near & mask).sum()),
            "magenta_like_r220_b220_g70": int((magenta_like & mask).sum()),
        },
        "outside_visual_mask": {
            "pixels": int(outside.sum()),
            "exact": int((magenta_exact & outside).sum()),
            "near_linf18": int((magenta_near & outside).sum()),
            "magenta_like_r220_b220_g70": int((magenta_like & outside).sum()),
        },
    }


def make_review(row: dict, result: dict) -> dict:
    original = Image.open(row["outputs"]["rgb"]).convert("RGB")
    input_img = Image.open(row["outputs"]["input"]).convert("RGB")
    overlay = Image.open(row["outputs"]["overlay"]).convert("RGB")
    writeback_mask_path = row["outputs"].get("writeback_mask") or row["outputs"]["visual_mask"]
    writeback_mask = np.asarray(Image.open(writeback_mask_path).convert("L")) > 127
    raw = Image.open(result["output_image"]).convert("RGB")
    if raw.size != original.size:
        raw = raw.resize(original.size, Image.Resampling.LANCZOS)

    raw_arr = np.asarray(raw)

    outdir = Path(result["outdir"])
    prefix = result["prefix"]
    review_path = outdir / f"{prefix}_review.png"

    panels = [
        add_label(thumb(original), f"{row['index']} RGB win{row['window_index']}"),
        add_label(thumb(input_img), "input: magenta visual mask"),
        add_label(thumb(overlay), "overlay"),
        add_label(thumb(raw), "NB2 raw output"),
    ]
    sheet = Image.new("RGB", (sum(p.width for p in panels) + 8 * (len(panels) - 1), max(p.height for p in panels)), "white")
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 0))
        x += panel.width + 8
    sheet.save(review_path)

    return {
        "review": str(review_path.resolve()),
        "residual": residual_stats(raw_arr, writeback_mask),
    }


def make_contact_sheet(results: list[dict], outdir: Path) -> dict[str, str]:
    review_dir = outdir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for key, rows in {
        "all_repeats": results,
        **{
            f"rep{rep:02d}": [r for r in results if r.get("repeat") == rep]
            for rep in sorted({int(r["repeat"]) for r in results if r.get("status") == "completed"})
        },
    }.items():
        images = [Image.open(r["review"]).convert("RGB") for r in rows if r.get("status") == "completed" and r.get("review")]
        if not images:
            continue
        sheet = Image.new(
            "RGB",
            (max(im.width for im in images), sum(im.height for im in images) + 8 * (len(images) - 1)),
            "white",
        )
        y = 0
        for im in images:
            sheet.paste(im, (0, y))
            y += im.height + 8
        path = review_dir / f"contact_default_magenta_dilate3_seapad32_{key}.png"
        sheet.save(path)
        paths[key] = str(path.resolve())
    return paths


def write_partial(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.clean and args.outdir.exists():
        shutil.rmtree(args.outdir)
    args.outdir.mkdir(parents=True, exist_ok=True)

    source = json.loads(args.manifest.read_text(encoding="utf-8"))
    prompt = Path(source["prompt"]).resolve()
    selected = list(source["selected"])
    env = os.environ.copy()
    env.update(parse_env_file(args.env_file))

    run_manifest = {
        "method": "NB2 default coastline experiment: eight 1K tiles, 3 repeats each.",
        "source_manifest": str(args.manifest.resolve()),
        "env_file_used": str(args.env_file.resolve()),
        "proxy": args.proxy,
        "repeats": int(args.repeats),
        "sleep_between_tasks_sec": float(args.sleep_between_tasks_sec),
        "max_attempts_per_task": int(args.max_attempts),
        "prompt": str(prompt),
        "default_strategy": source.get("default_strategy"),
        "composite_policy": "Use writeback_mask for final composite/writeback when present; fallback to visual_mask.",
        "tasks": [],
        "results": [],
    }

    for rep in range(args.repeats):
        for row in selected:
            name = f"coastline_extra_{int(row['index']):02d}"
            sample_dir = args.outdir / name / f"rep{rep:02d}"
            sample_dir.mkdir(parents=True, exist_ok=True)
            prefix = f"{name}_magenta_dilate3_seapad32_rep{rep:02d}_nb2"
            output_image = sample_dir / f"{prefix}_00.png"
            stdout_path = sample_dir / f"{prefix}.stdout.json"
            stderr_path = sample_dir / f"{prefix}.stderr.txt"

            task = {
                "name": name,
                "index": int(row["index"]),
                "stem": row["stem"],
                "window_index": int(row["window_index"]),
                "xyxy": [int(row["x0"]), int(row["y0"]), int(row["x1"]), int(row["y1"])],
                "repeat": rep,
                "input": row["outputs"]["input"],
                "rgb": row["outputs"]["rgb"],
                "visual_mask": row["outputs"]["visual_mask"],
                "writeback_mask": row["outputs"].get("writeback_mask"),
                "overlay": row["outputs"]["overlay"],
                "visual_mask_pixels": int(row["visual_mask_pixels"]),
                "extra_visual_mask_pixels": int(row["extra_visual_mask_pixels"]),
                "writeback_mask_pixels": int(row.get("writeback_mask_pixels", row["visual_mask_pixels"])),
                "extra_writeback_mask_pixels": int(row.get("extra_writeback_mask_pixels", 0)),
                "outdir": str(sample_dir.resolve()),
                "prefix": prefix,
            }
            run_manifest["tasks"].append(task)

            status = "skipped"
            attempts: list[dict] = []
            if args.force or not output_image.exists():
                status = "failed"
                for attempt in range(1, args.max_attempts + 1):
                    start = time.time()
                    cmd = [
                        sys.executable,
                        str(NB2_SCRIPT),
                        "--prompt-file",
                        str(prompt),
                        "--image",
                        str(row["outputs"]["input"]),
                        "--output-dir",
                        str(sample_dir),
                        "--output-prefix",
                        prefix,
                        "--aspect-ratio",
                        "1:1",
                        "--image-size",
                        "1K",
                        "--timeout",
                        str(args.timeout),
                        "--raw-response",
                    ]
                    if args.proxy:
                        cmd.extend(["--proxy", args.proxy])
                    proc = subprocess.run(
                        cmd,
                        cwd=str(ROOT),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        check=False,
                    )
                    stdout_path.write_text(proc.stdout, encoding="utf-8")
                    stderr_path.write_text(proc.stderr, encoding="utf-8")
                    attempt_record = {
                        "attempt": attempt,
                        "elapsed_sec": round(time.time() - start, 2),
                        "returncode": proc.returncode,
                        "status": "completed" if proc.returncode == 0 and output_image.exists() else "failed",
                    }
                    attempts.append(attempt_record)
                    if attempt_record["status"] == "completed":
                        status = "completed"
                        break
                    if attempt < args.max_attempts:
                        time.sleep(args.sleep_between_attempts_sec)
            elif output_image.exists():
                status = "completed"

            result = {
                **task,
                "status": status,
                "returncode": 0 if status == "completed" else 1,
                "attempts": attempts,
                "output_image": str(output_image.resolve()),
                "stdout": str(stdout_path.resolve()),
                "stderr": str(stderr_path.resolve()),
                "raw_response": str((sample_dir / f"{prefix}_response.json").resolve()),
            }

            if status == "completed":
                result.update(make_review(row, result))
            run_manifest["results"].append(result)
            write_partial(args.outdir / "run_results_partial.json", run_manifest)
            print(f"{status}: rep{rep:02d} {name}")
            if args.sleep_between_tasks_sec > 0 and not (rep == args.repeats - 1 and row is selected[-1]):
                time.sleep(args.sleep_between_tasks_sec)

    run_manifest["review"] = make_contact_sheet(run_manifest["results"], args.outdir)
    run_manifest["completed_count"] = sum(1 for r in run_manifest["results"] if r["status"] == "completed")
    run_manifest["failed_count"] = sum(1 for r in run_manifest["results"] if r["status"] != "completed")
    write_partial(args.outdir / "run_results.json", run_manifest)
    print(
        json.dumps(
            {
                "outdir": str(args.outdir.resolve()),
                "completed_count": run_manifest["completed_count"],
                "failed_count": run_manifest["failed_count"],
                "review": run_manifest["review"],
                "run_results": str((args.outdir / "run_results.json").resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if run_manifest["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
