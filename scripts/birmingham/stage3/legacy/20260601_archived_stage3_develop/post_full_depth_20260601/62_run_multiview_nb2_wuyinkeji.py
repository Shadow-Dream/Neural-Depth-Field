#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("/file/share/data_jyz/uav/generation_workspace")
NB2 = Path("/file/share/data_jyz/uav/scripts/nano_banana_2_backend_pool.py")
PROMPT_SRC = Path("/file/share/data_jyz/uav/pipeline_workspace/stage11_nano_banana2_inpaint/outputs/view_az000_e45_prompt_v2_artifact_repair/prompt.txt")
SRC_ROOT = ROOT / "outputs/birmingham/stage3/138_overlay_v3_clean_columnfloor_v3"
OUT = ROOT / "outputs/birmingham/stage3/139_multiview_nb2_wuyinkeji_v1"

VIEWS = [
    {"name": "view_az000_e60", "src": SRC_ROOT / "view_az000_e60"},
    {"name": "view_az090_e60", "src": SRC_ROOT / "view_az090_e60"},
]


def colorize_depth(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros(depth.shape, dtype=np.uint8)
    vals = depth[valid & np.isfinite(depth)]
    if vals.size == 0:
        return out
    lo = float(np.percentile(vals, 1))
    hi = float(np.percentile(vals, 99))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(vals.min())
        hi = float(vals.max()) if float(vals.max()) > lo else lo + 1.0
    norm = np.zeros_like(depth, dtype=np.float32)
    ok = valid & np.isfinite(depth)
    norm[ok] = np.clip((hi - depth[ok]) / (hi - lo + 1e-6), 0.0, 1.0)
    out[ok] = np.clip(norm[ok] * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def prepare_view(view: dict) -> dict:
    src = view["src"]
    outdir = OUT / view["name"]
    inputs = outdir / "inputs"
    logs = outdir / "logs"
    outputs = outdir / "outputs"
    aligned = outdir / "aligned"
    for p in (inputs, logs, outputs, aligned):
        p.mkdir(parents=True, exist_ok=True)

    rgb = np.asarray(Image.open(src / f"{view['name']}_01_rgb_knn5.png").convert("RGB"), dtype=np.uint8)
    depth = np.load(src / f"{view['name']}_02_depth_knn5.npy").astype(np.float32)
    invalid = np.asarray(Image.open(src / f"{view['name']}_05_final_magenta_mask.png").convert("L")) > 127
    valid = ~invalid

    rgb_path = inputs / "01_pointcloud_rgb.png"
    Image.fromarray(rgb).save(rgb_path)

    depth_npy = inputs / "02_pointcloud_depth.npy"
    np.save(depth_npy, depth)
    depth_vis = inputs / "02_pointcloud_depth.png"
    Image.fromarray(colorize_depth(depth, valid)).save(depth_vis)

    mask_bin = inputs / "03_invalid_mask_inside_region.png"
    Image.fromarray((invalid.astype(np.uint8) * 255)).save(mask_bin)

    green = np.zeros_like(rgb)
    green[..., 1] = (invalid.astype(np.uint8) * 255)
    mask_green = inputs / "03_invalid_mask_inside_region_green.png"
    Image.fromarray(green).save(mask_green)

    mesh_depth_npy = inputs / "05_mesh_depth.npy"
    np.save(mesh_depth_npy, depth)
    mesh_depth_png = inputs / "05_mesh_depth.png"
    Image.fromarray(colorize_depth(depth, valid)).save(mesh_depth_png)

    overlay = rgb.copy()
    overlay[invalid] = np.array([0, 255, 0], dtype=np.uint8)
    overlay_path = inputs / "06_pointcloud_rgb_with_invalid_mask_overlay.png"
    Image.fromarray(overlay).save(overlay_path)

    prompt_dst = outdir / "prompt.txt"
    prompt_dst.write_text(PROMPT_SRC.read_text(encoding="utf-8"), encoding="utf-8")

    manifest = {
        "prompt": str(prompt_dst),
        "input_dir": str(inputs),
        "image_order": [
            {"index": 1, "role": "green_overlay_rgb", "path": str(overlay_path)},
            {"index": 2, "role": "mesh_depth", "path": str(mesh_depth_png)},
            {"index": 3, "role": "green_invalid_mask", "path": str(mask_green)},
        ],
        "comparison_original_rgb": str(rgb_path),
        "comparison_binary_invalid_mask": str(mask_bin),
        "backend_script": str(NB2),
        "provider": "wuyinkeji",
        "aspect_ratio": "4:3",
        "image_size": "2K",
        "timeout": 900,
        "output_prefix": f"nano_banana2_{view['name']}_wuyinkeji_v1",
    }
    manifest_path = outdir / "input_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    review = Image.new("RGB", (rgb.shape[1] * 2, rgb.shape[0] * 2), "white")
    review.paste(Image.fromarray(rgb), (0, 0))
    review.paste(Image.fromarray(overlay), (rgb.shape[1], 0))
    review.paste(Image.fromarray(np.stack([colorize_depth(depth, valid)] * 3, axis=-1)), (0, rgb.shape[0]))
    review.paste(Image.fromarray(np.stack([(invalid.astype(np.uint8) * 255)] * 3, axis=-1)), (rgb.shape[1], rgb.shape[0]))
    review_path = outdir / "review_sheet.png"
    review.save(review_path)

    return {
        "name": view["name"],
        "outdir": outdir,
        "manifest": manifest_path,
        "prompt": prompt_dst,
        "images": [overlay_path, mesh_depth_png, mask_green],
        "rgb_original": rgb_path,
        "mask_bin": mask_bin,
        "review": review_path,
        "size_wh": [rgb.shape[1], rgb.shape[0]],
    }


def run_view(prepped: dict) -> dict:
    outdir: Path = prepped["outdir"]
    logs = outdir / "logs"
    outputs = outdir / "outputs"
    cmd = [
        "python3",
        str(NB2),
        "--prompt-file",
        str(prepped["prompt"]),
        "--image",
        str(prepped["images"][0]),
        "--image",
        str(prepped["images"][1]),
        "--image",
        str(prepped["images"][2]),
        "--provider",
        "wuyinkeji",
        "--aspect-ratio",
        "4:3",
        "--image-size",
        "2K",
        "--timeout",
        "900",
        "--max-retries",
        "3",
        "--output-dir",
        str(outputs),
        "--output-prefix",
        f"nano_banana2_{prepped['name']}_wuyinkeji_v1",
        "--raw-response",
    ]
    stdout_path = logs / "stdout.json"
    stderr_path = logs / "stderr.txt"
    with stdout_path.open("w", encoding="utf-8") as so, stderr_path.open("w", encoding="utf-8") as se:
        proc = subprocess.run(cmd, stdout=so, stderr=se, text=True, check=False)
    raw = stdout_path.read_text(encoding="utf-8").strip()
    result = json.loads(raw)
    gen_path = Path(result["images"][0])
    w, h = prepped["size_wh"]
    aligned_path = outdir / "aligned" / f"{gen_path.stem}_aligned.png"
    Image.open(gen_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS).save(aligned_path)
    summary = {
        "manifest": str(prepped["manifest"]),
        "command": cmd,
        "returncode": proc.returncode,
        "outputs_raw": result,
        "generated_raw": str(gen_path),
        "generated_aligned": str(aligned_path),
        "review_sheet": str(prepped["review"]),
        "comparison_original_rgb": str(prepped["rgb_original"]),
        "comparison_binary_invalid_mask": str(prepped["mask_bin"]),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"name": prepped["name"], "summary": summary}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prepared = [prepare_view(view) for view in VIEWS]
    results = [run_view(item) for item in prepared]
    top = {
        "role": "multiview_nb2_wuyinkeji",
        "source_root": str(SRC_ROOT),
        "views": [{k: v for k, v in item["summary"].items() if k in {"generated_raw", "generated_aligned", "review_sheet"}} | {"name": item["name"]} for item in results],
    }
    (OUT / "summary.json").write_text(json.dumps(top, indent=2), encoding="utf-8")
    print(json.dumps(top, indent=2))


if __name__ == "__main__":
    main()
