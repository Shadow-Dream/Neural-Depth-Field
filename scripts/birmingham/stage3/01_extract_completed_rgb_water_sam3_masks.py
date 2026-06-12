#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import io
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
DEFAULT_LABELS = WORKSPACE / "outputs/birmingham/stage2/develop/batch9_all_closed_loop_input_v1/tables/window_tile_type_labels.json"
DEFAULT_SEA_STATE = WORKSPACE / "outputs/birmingham/stage2/develop/sea_outer_bfs_loop_mainline_v1/state.json"
DEFAULT_RGB = WORKSPACE / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
DEFAULT_OUT_DIR = WORKSPACE / "outputs/birmingham/stage3/11_water_sam3_masks_stage2_completed_v1"

SEA_PROMPTS = ("sea", "sea water", "ocean water", "open water", "water surface")
RIVER_PROMPTS = ("river", "river water", "waterway", "canal", "water channel", "water surface")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def decode_response_by_prompt(raw: dict[str, Any], *, image_shape: tuple[int, int, int]) -> list[dict[str, Any]]:
    height, width = image_shape[:2]
    records: list[dict[str, Any]] = []
    for prompt_result in raw.get("results") or []:
        prompt = str(prompt_result.get("prompt", ""))
        masks = prompt_result.get("masks")
        if not isinstance(masks, dict):
            records.append({"prompt": prompt, "count": 0, "mask": np.zeros((height, width), dtype=bool)})
            continue
        count = int(masks.get("count") or 0)
        packed = masks.get("packed")
        if count <= 0 or not packed:
            records.append({"prompt": prompt, "count": count, "mask": np.zeros((height, width), dtype=bool)})
            continue
        decoded = decode_packed_masks_little(packed, count=count, height=height, width=width)
        mask = decoded.any(axis=0)
        records.append(
            {
                "prompt": prompt,
                "count": count,
                "pixels": int(mask.sum()),
                "ratio": float(mask.mean()),
                "mask": mask,
                "boxes": prompt_result.get("boxes", []),
                "scores": prompt_result.get("scores", []),
            }
        )
    return records


def compact_raw(raw: dict[str, Any]) -> dict[str, Any]:
    compact_results = []
    for item in raw.get("results") or []:
        masks = item.get("masks") if isinstance(item, dict) else None
        compact_results.append(
            {
                "prompt": item.get("prompt") if isinstance(item, dict) else None,
                "boxes": item.get("boxes", []) if isinstance(item, dict) else [],
                "scores": item.get("scores", []) if isinstance(item, dict) else [],
                "mask_count": int(masks.get("count") or 0) if isinstance(masks, dict) else 0,
            }
        )
    return {"results": compact_results}


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * 0.35 + np.array(color, dtype=np.float32) * 0.65
    return np.clip(out, 0, 255).astype(np.uint8)


def add_label(im: Image.Image, label: str) -> Image.Image:
    out = im.convert("RGB")
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, out.width, 34), fill=(0, 0, 0))
    draw.text((10, 10), label, fill=(255, 255, 255))
    return out


def save_two_panel(rgb: np.ndarray, overlay: np.ndarray, label: str, path: Path) -> None:
    del label
    left = Image.fromarray(rgb).convert("RGB")
    right = Image.fromarray(overlay).convert("RGB")
    sheet = Image.new("RGB", (left.width + right.width, left.height), "white")
    sheet.paste(left, (0, 0))
    sheet.paste(right, (left.width, 0))
    sheet.save(path)


def load_labels(path: Path) -> list[dict[str, Any]]:
    data = load_json(path)
    rows = data["labels"] if isinstance(data, dict) and "labels" in data else data
    return [dict(row) for row in rows]


def collect_tasks(labels: list[dict[str, Any]], sea_state_path: Path) -> list[dict[str, Any]]:
    sea_state = load_json(sea_state_path)
    sea_outer = {int(x) for x in sea_state["active_layer_indices"]}
    tasks: list[dict[str, Any]] = []
    for row in labels:
        tile_type = str(row.get("tile_type", "")).lower()
        idx = int(row["window_index"])
        if tile_type == "sea" and idx in sea_outer:
            target_type = "sea"
        elif tile_type in {"river", "estuary"}:
            target_type = "river"
        else:
            continue
        tasks.append(
            {
                "window_index": idx,
                "source_tile_type": tile_type,
                "target_type": target_type,
                "x0": int(row["x0"]),
                "y0": int(row["y0"]),
                "x1": int(row["x1"]),
                "y1": int(row["y1"]),
                "prompts": list(SEA_PROMPTS if target_type == "sea" else RIVER_PROMPTS),
            }
        )
    return sorted(tasks, key=lambda item: (item["target_type"], int(item["window_index"])))


def prepare_crops(rgb_path: Path, tasks: list[dict[str, Any]], out_dir: Path, *, force: bool) -> None:
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(rgb_path) as canvas:
        for task in tasks:
            crop_path = crops_dir / f"{task['target_type']}_win{task['window_index']:04d}_r{task['y0']:05d}_{task['y1']:05d}_c{task['x0']:05d}_{task['x1']:05d}_rgb.png"
            task["rgb_crop"] = str(crop_path)
            if crop_path.exists() and not force:
                continue
            canvas.crop((task["x0"], task["y0"], task["x1"], task["y1"])).convert("RGB").save(crop_path)


def infer_one(task: dict[str, Any], *, urls: list[str], task_order: int, out_dir: Path, timeout: float, retries: int, force: bool) -> dict[str, Any]:
    target_type = task["target_type"]
    idx = int(task["window_index"])
    stem = f"{target_type}_win{idx:04d}_r{task['y0']:05d}_{task['y1']:05d}_c{task['x0']:05d}_{task['x1']:05d}"
    mask_dir = out_dir / "masks"
    overlay_dir = out_dir / "overlays"
    panel_dir = out_dir / "two_panel"
    meta_dir = out_dir / "metadata"
    for path in (mask_dir, overlay_dir, panel_dir, meta_dir):
        path.mkdir(parents=True, exist_ok=True)
    mask_path = mask_dir / f"{stem}_sam3_{target_type}_mask.png"
    overlay_path = overlay_dir / f"{stem}_sam3_{target_type}_overlay.png"
    panel_path = panel_dir / f"{stem}_rgb_sam3_{target_type}_overlay_two_panel.png"
    meta_path = meta_dir / f"{stem}_summary.json"
    if mask_path.exists() and overlay_path.exists() and panel_path.exists() and meta_path.exists() and not force:
        meta = load_json(meta_path)
        return {**task, **meta, "status": "skipped_existing"}

    rgb = np.asarray(Image.open(task["rgb_crop"]).convert("RGB"))
    payload_image = image_to_base64_jpeg(rgb)
    last_error = None
    raw: dict[str, Any] | None = None
    service_url = urls[task_order % len(urls)]
    started = time.time()
    for attempt in range(max(1, retries + 1)):
        service_url = urls[(task_order + attempt) % len(urls)]
        try:
            with httpx.Client(timeout=timeout, trust_env=False) as client:
                response = client.post(service_url, json={"image_jpeg_b64": payload_image, "prompts": task["prompts"]})
                response.raise_for_status()
                raw = response.json()
            break
        except Exception as exc:  # noqa: BLE001
            last_error = repr(exc)
            raw = None
    if raw is None:
        meta = {
            "status": "failed",
            "service_url": service_url,
            "error": last_error,
            "elapsed_sec": round(time.time() - started, 3),
            "mask_pixels": 0,
            "mask_ratio": 0.0,
        }
        meta_path.write_text(json.dumps({**task, **meta}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {**task, **meta}

    prompt_records = decode_response_by_prompt(raw, image_shape=rgb.shape)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    prompt_summary = []
    for record in prompt_records:
        prompt_mask = record["mask"]
        mask |= prompt_mask
        prompt_summary.append(
            {
                "prompt": record["prompt"],
                "mask_count": int(record.get("count", 0)),
                "pixels": int(prompt_mask.sum()),
                "ratio": float(prompt_mask.mean()),
            }
        )
    color = (0, 185, 255) if target_type == "sea" else (255, 220, 0)
    overlay = overlay_mask(rgb, mask, color)
    Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
    Image.fromarray(overlay).save(overlay_path)
    save_two_panel(rgb, overlay, f"SAM3 {target_type} mask overlay", panel_path)
    meta = {
        "status": "completed",
        "service_url": service_url,
        "elapsed_sec": round(time.time() - started, 3),
        "mask_pixels": int(mask.sum()),
        "mask_ratio": float(mask.mean()),
        "prompts": task["prompts"],
        "prompt_summary": prompt_summary,
        "rgb_crop": task["rgb_crop"],
        "mask": str(mask_path),
        "overlay": str(overlay_path),
        "two_panel": str(panel_path),
        "raw_compact": compact_raw(raw),
    }
    meta_path.write_text(json.dumps({**task, **meta}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {**task, **meta}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "window_index",
        "source_tile_type",
        "target_type",
        "x0",
        "y0",
        "x1",
        "y1",
        "status",
        "mask_pixels",
        "mask_ratio",
        "elapsed_sec",
        "service_url",
        "rgb_crop",
        "mask",
        "overlay",
        "two_panel",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract SAM3 sea/river masks from completed Stage2 RGB windows.")
    parser.add_argument("--rgb-canvas", type=Path, default=DEFAULT_RGB)
    parser.add_argument("--labels-json", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--sea-state", type=Path, default=DEFAULT_SEA_STATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--service-url", action="append", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    urls = args.service_url or [f"http://127.0.0.1:{port}/infer" for port in range(8765, 8773)]
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = load_labels(args.labels_json)
    tasks = collect_tasks(labels, args.sea_state)
    prepare_crops(args.rgb_canvas, tasks, out_dir, force=args.force)
    manifest = {
        "status": "prepared" if args.prepare_only else "running",
        "rgb_canvas": str(args.rgb_canvas.resolve()),
        "labels_json": str(args.labels_json.resolve()),
        "sea_state": str(args.sea_state.resolve()),
        "out_dir": str(out_dir),
        "service_urls": urls,
        "task_count": len(tasks),
        "counts": {
            "sea_outer": sum(1 for task in tasks if task["target_type"] == "sea"),
            "river_including_estuary": sum(1 for task in tasks if task["target_type"] == "river"),
            "estuary_included": sum(1 for task in tasks if task["source_tile_type"] == "estuary"),
        },
        "tasks": tasks,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.prepare_only:
        print(json.dumps({"status": "prepared", "manifest": str(out_dir / "manifest.json"), "task_count": len(tasks)}, ensure_ascii=False, indent=2))
        return 0

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        future_map = {
            pool.submit(
                infer_one,
                task,
                urls=urls,
                task_order=order,
                out_dir=out_dir,
                timeout=float(args.timeout),
                retries=int(args.retries),
                force=bool(args.force),
            ): task
            for order, task in enumerate(tasks)
        }
        for future in concurrent.futures.as_completed(future_map):
            result = future.result()
            results.append(result)
            print(
                json.dumps(
                    {
                        "window_index": result["window_index"],
                        "target_type": result["target_type"],
                        "status": result["status"],
                        "mask_pixels": result.get("mask_pixels"),
                        "two_panel": result.get("two_panel"),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    results = sorted(results, key=lambda row: (row["target_type"], int(row["window_index"])))
    write_csv(out_dir / "tables/window_sam3_mask_summary.csv", results)
    summary = {
        **{k: v for k, v in manifest.items() if k != "tasks"},
        "status": "completed" if all(row.get("status") in {"completed", "skipped_existing"} for row in results) else "failed",
        "completed_count": sum(1 for row in results if row.get("status") in {"completed", "skipped_existing"}),
        "failed_count": sum(1 for row in results if row.get("status") == "failed"),
        "result_csv": str((out_dir / "tables/window_sam3_mask_summary.csv").resolve()),
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "summary": str(out_dir / "summary.json"), "completed_count": summary["completed_count"], "failed_count": summary["failed_count"]}, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
