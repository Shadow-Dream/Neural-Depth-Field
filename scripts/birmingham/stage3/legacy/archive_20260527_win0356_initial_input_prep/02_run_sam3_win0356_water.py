#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageDraw


WORKSPACE = Path(__file__).resolve().parents[3]
DEFAULT_SERVICE_URL = "http://127.0.0.1:8765/infer"
DEFAULT_INPUT_RGB = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_manual_rgb_completion_v1/"
    "win0356_manual_completed_rgb_raw_on_final_writeback_mask.png"
)
DEFAULT_REFERENCE_MASK = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_inputs_v1/"
    "win0356_river_mask_hole_filled.png"
)
DEFAULT_HEIGHT_INVALID = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_inputs_v1/"
    "win0356_height_invalid_mask.png"
)
DEFAULT_OUT_DIR = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_sam3_water_v1"
)


PROMPTS = (
    "river",
    "water",
    "waterway",
    "canal",
    "river water",
    "water channel",
    "narrow river",
    "water surface",
)


def image_to_base64_jpeg(image: np.ndarray, *, quality: int = 95) -> str:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def decode_packed_masks_little(packed_b64: str, *, count: int, height: int, width: int) -> np.ndarray:
    packed = np.frombuffer(base64.b64decode(packed_b64), dtype=np.uint8)
    bits = np.unpackbits(packed, bitorder="little")[: count * height * width]
    if bits.size < count * height * width:
        raise ValueError(f"packed SAM3 mask too short: got {bits.size}, need {count * height * width}")
    return bits.reshape(count, height, width).astype(bool)


def decode_response_mask(raw: dict[str, Any], *, image_shape: tuple[int, int, int]) -> np.ndarray | None:
    height, width = image_shape[:2]
    combined: np.ndarray | None = None
    for prompt_result in raw.get("results") or []:
        masks = prompt_result.get("masks")
        if isinstance(masks, dict):
            count = int(masks.get("count") or 0)
            packed = masks.get("packed")
            if count <= 0 or not packed:
                continue
            decoded = decode_packed_masks_little(packed, count=count, height=height, width=width)
            prompt_mask = decoded.any(axis=0)
            combined = prompt_mask if combined is None else (combined | prompt_mask)
            continue

        legacy_mask = prompt_result.get("mask") or raw.get("mask")
        if legacy_mask:
            mask_bytes = base64.b64decode(legacy_mask)
            prompt_mask = np.array(Image.open(io.BytesIO(mask_bytes)).convert("L")) > 0
            combined = prompt_mask if combined is None else (combined | prompt_mask)
    return combined


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * 0.35 + np.array(color, dtype=np.float32) * 0.65
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    if union == 0:
        return 0.0
    return float((a & b).sum() / union)


def save_review_sheet(
    *,
    rgb: np.ndarray,
    reference_mask: np.ndarray,
    best_mask: np.ndarray,
    height_invalid: np.ndarray | None,
    out_path: Path,
) -> None:
    h, w = reference_mask.shape
    diff = np.zeros((h, w, 3), dtype=np.uint8)
    diff[reference_mask] = [0, 160, 255]
    diff[best_mask] = [255, 220, 0]
    diff[reference_mask & best_mask] = [0, 255, 150]
    if height_invalid is not None:
        diff[best_mask & height_invalid] = [255, 80, 255]

    panels = [
        (rgb, "manual RGB input"),
        (overlay_mask(rgb, reference_mask, (0, 160, 255)), "Stage1 water mask overlay"),
        (overlay_mask(rgb, best_mask, (255, 220, 0)), "SAM3 best water mask overlay"),
        (diff, "compare: Stage1 blue, SAM3 yellow, overlap green"),
    ]

    def make_panel(arr: np.ndarray, label: str) -> Image.Image:
        im = Image.fromarray(arr).resize((512, 512), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im)
        draw.rectangle((0, 0, 511, 30), fill=(0, 0, 0))
        draw.text((10, 8), label, fill=(255, 255, 255))
        return im

    sheet = Image.new("RGB", (1024, 1024), (0, 0, 0))
    for idx, (arr, label) in enumerate(panels):
        sheet.paste(make_panel(arr, label), ((idx % 2) * 512, (idx // 2) * 512))
    sheet.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SAM3 text-prompt water segmentation for Stage3 win0356.")
    parser.add_argument("--input-rgb", type=Path, default=DEFAULT_INPUT_RGB)
    parser.add_argument("--reference-mask", type=Path, default=DEFAULT_REFERENCE_MASK)
    parser.add_argument("--height-invalid-mask", type=Path, default=DEFAULT_HEIGHT_INVALID)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--service-url", default=DEFAULT_SERVICE_URL)
    parser.add_argument("--prompt", action="append", default=None)
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()

    rgb = np.array(Image.open(args.input_rgb).convert("RGB"))
    reference_mask = np.array(Image.open(args.reference_mask).convert("L")) > 0
    height_invalid = None
    if args.height_invalid_mask.exists():
        height_invalid = np.array(Image.open(args.height_invalid_mask).convert("L")) > 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts = tuple(args.prompt) if args.prompt else PROMPTS

    records: list[dict[str, Any]] = []
    best_mask: np.ndarray | None = None
    best_record: dict[str, Any] | None = None
    payload_image = image_to_base64_jpeg(rgb)
    with httpx.Client(timeout=args.timeout, trust_env=False) as client:
        for prompt in prompts:
            response = client.post(args.service_url, json={"image_jpeg_b64": payload_image, "prompts": [prompt]})
            response.raise_for_status()
            raw = response.json()
            mask = decode_response_mask(raw, image_shape=rgb.shape)
            if mask is None:
                mask = np.zeros(reference_mask.shape, dtype=bool)
            safe_prompt = "".join(ch if ch.isalnum() else "_" for ch in prompt).strip("_")
            mask_path = args.out_dir / f"sam3_mask_prompt_{safe_prompt}.png"
            overlay_path = args.out_dir / f"sam3_overlay_prompt_{safe_prompt}.png"
            Image.fromarray((mask.astype(np.uint8) * 255)).save(mask_path)
            Image.fromarray(overlay_mask(rgb, mask, (255, 220, 0))).save(overlay_path)

            record = {
                "prompt": prompt,
                "pixels": int(mask.sum()),
                "ratio": float(mask.mean()),
                "iou_with_stage1_water": mask_iou(mask, reference_mask),
                "overlap_with_stage1_water_pixels": int((mask & reference_mask).sum()),
                "extra_vs_stage1_water_pixels": int((mask & ~reference_mask).sum()),
                "missed_stage1_water_pixels": int((reference_mask & ~mask).sum()),
                "mask": str(mask_path),
                "overlay": str(overlay_path),
                "raw": raw,
            }
            if height_invalid is not None:
                record["overlap_with_height_invalid_pixels"] = int((mask & height_invalid).sum())
            records.append(record)

            if best_mask is None or record["iou_with_stage1_water"] > (best_record or {}).get("iou_with_stage1_water", -1):
                best_mask = mask
                best_record = record

    if best_mask is None or best_record is None:
        print("SAM3 returned no masks", file=sys.stderr)
        return 1

    best_mask_path = args.out_dir / "win0356_sam3_best_water_mask.png"
    best_overlay_path = args.out_dir / "win0356_sam3_best_water_overlay.png"
    review_sheet_path = args.out_dir / "win0356_sam3_water_review_sheet.png"
    Image.fromarray((best_mask.astype(np.uint8) * 255)).save(best_mask_path)
    Image.fromarray(overlay_mask(rgb, best_mask, (255, 220, 0))).save(best_overlay_path)
    save_review_sheet(
        rgb=rgb,
        reference_mask=reference_mask,
        best_mask=best_mask,
        height_invalid=height_invalid,
        out_path=review_sheet_path,
    )

    summary = {
        "input_rgb": str(args.input_rgb),
        "reference_mask": str(args.reference_mask),
        "height_invalid_mask": str(args.height_invalid_mask) if args.height_invalid_mask.exists() else None,
        "service_url": args.service_url,
        "prompts": list(prompts),
        "best_prompt": best_record["prompt"],
        "best_mask": str(best_mask_path),
        "best_overlay": str(best_overlay_path),
        "review_sheet": str(review_sheet_path),
        "reference_water_pixels": int(reference_mask.sum()),
        "height_invalid_pixels": int(height_invalid.sum()) if height_invalid is not None else None,
        "records": records,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("best_prompt", "best_mask", "best_overlay", "review_sheet")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
