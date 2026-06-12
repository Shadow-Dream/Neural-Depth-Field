#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/birmingham/report_figures/stage2_wuyinkeji_model_comparison_v1"
LABELS_JSON = ROOT / "outputs/birmingham/stage2/develop/batch9_all_closed_loop_input_v1/tables/window_tile_type_labels.json"
EXPORT_SCRIPT = ROOT / "scripts/stage2/03_export_nb2_default_coastline_inputs.py"
PUBLIC_IMAGE_HOST_DIR = Path("/file/share/data_jyz/uav/image_host/images")
PUBLIC_IMAGE_HOST_BASE_URL = "https://image.zjcode.xyz"
BASE_URL = "https://api.wuyinkeji.com"
RESULT_PATH = "/api/async/detail"
API_KEY = "b8GVvKfhJBqX8JpBq1yLOIxsMN"
RNG_SEED = 20260530
TYPE_COUNTS = {"land": 5, "sea": 4, "river": 4, "estuary": 3}

MODELS = [
    {
        "name": "nano_banana",
        "label": "Nano Banana",
        "endpoint": "/api/async/image_nanoBanana",
        "payload_kind": "nano_banana",
    },
    {
        "name": "gpt_image_2",
        "label": "GPT Image 2",
        "endpoint": "/api/async/image_gpt",
        "payload_kind": "gpt_image_2",
    },
    {
        "name": "grok_image",
        "label": "Grok Image",
        "endpoint": "/api/async/image_grok_imagine",
        "payload_kind": "grok_image",
    },
    {
        "name": "nano_banana_pro",
        "label": "Nano Banana Pro",
        "endpoint": "/api/async/image_nanoBanana_pro",
        "payload_kind": "nano_banana_pro",
    },
    {
        "name": "nano_banana_2",
        "label": "Nano Banana 2",
        "endpoint": "/api/async/image_nanoBanana2",
        "payload_kind": "nano_banana_2",
    },
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2 window comparisons on Wuyinkeji image models.")
    parser.add_argument("--limit-windows", type=int, default=0, help="Optional limit after deterministic selection; 0 keeps all 16.")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--models",
        default="all",
        help="Comma-separated model names to run. Default: all",
    )
    parser.add_argument(
        "--rerun-failed",
        action="store_true",
        help="Rerun entries whose existing summary is marked as failed.",
    )
    return parser.parse_args()


def headers() -> dict[str, str]:
    return {
        "Authorization": API_KEY,
        "Content-Type": "application/json",
    }


def choose_windows() -> list[int]:
    labels_data = load_json(LABELS_JSON)
    labels = labels_data["labels"] if isinstance(labels_data, dict) and "labels" in labels_data else labels_data
    by_type: dict[str, list[dict[str, Any]]] = {key: [] for key in TYPE_COUNTS}
    for row in labels:
        tile_type = str(row.get("tile_type", "")).lower()
        if tile_type in by_type:
            by_type[tile_type].append(row)
    rng = random.Random(RNG_SEED)
    selected: list[int] = []
    for tile_type, count in TYPE_COUNTS.items():
        rows = list(by_type[tile_type])
        rows.sort(key=lambda item: int(item["window_index"]))
        picked = rng.sample(rows, count)
        picked.sort(key=lambda item: int(item["window_index"]))
        selected.extend(int(row["window_index"]) for row in picked)
    return selected


def export_inputs(selected_indices: list[int], *, force: bool) -> Path:
    export_dir = OUT / "inputs_export"
    manifest_path = export_dir / "manifest.json"
    if manifest_path.exists():
        if not force:
            try:
                existing = load_json(manifest_path)
                existing_indices = [int(row["window_index"]) for row in existing.get("selected") or []]
                if existing_indices == selected_indices:
                    return manifest_path
            except Exception:
                pass
    cmd = ["python3", str(EXPORT_SCRIPT), "--outdir", str(export_dir), "--clean"]
    for index in selected_indices:
        cmd.extend(["--window-index", str(index)])
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    return manifest_path


def host_public_image(path: Path) -> str:
    suffix = path.suffix.lower() or ".png"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    public_name = f"{path.stem}_{digest}{suffix}"
    PUBLIC_IMAGE_HOST_DIR.mkdir(parents=True, exist_ok=True)
    public_path = PUBLIC_IMAGE_HOST_DIR / public_name
    if not public_path.exists():
        shutil.copy2(path, public_path)
    return f"{PUBLIC_IMAGE_HOST_BASE_URL}/{public_name}"


def submit_payload(kind: str, prompt: str, image_url: str) -> dict[str, Any]:
    if kind == "gpt_image_2":
        return {"prompt": prompt, "size": "1:1", "urls": [image_url]}
    if kind == "grok_image":
        return {"prompt": prompt, "aspect_ratio": "1:1", "image_urls": [image_url]}
    if kind == "nano_banana":
        return {"prompt": prompt, "imageSize": "1K", "aspectRatio": "1:1", "urls": [image_url]}
    if kind in {"nano_banana_pro", "nano_banana_2"}:
        return {"prompt": prompt, "size": "1K", "aspectRatio": "1:1", "urls": [image_url]}
    raise ValueError(kind)


def poll_result(task_id: str, *, timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_payload: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        response = requests.get(
            f"{BASE_URL}{RESULT_PATH}",
            headers=headers(),
            params={"id": task_id},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        last_payload = payload
        if int(payload.get("code", -1)) != 200:
            raise RuntimeError(f"poll failed for {task_id}: {json.dumps(payload, ensure_ascii=False)}")
        data = payload.get("data") or {}
        status = int(data.get("status", -1))
        if status == 2:
            return payload
        if status == 3:
            return payload
        time.sleep(3)
    raise TimeoutError(f"timeout waiting for {task_id}: {json.dumps(last_payload, ensure_ascii=False) if last_payload else 'null'}")


def download_image(url: str, out_path: Path) -> None:
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(response.content)


def failure_placeholder(out_path: Path, title: str, detail: str) -> None:
    image = Image.new("RGB", (1024, 1024), (245, 245, 245))
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 984, 984), outline="black", width=3)
    draw.text((70, 90), title, fill="black", font=font(36))
    y = 180
    for line in detail.splitlines()[:18]:
        draw.text((70, y), line[:80], fill="black", font=font(22))
        y += 40
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


def run_one(row: dict[str, Any], model: dict[str, str], *, force: bool, rerun_failed: bool) -> dict[str, Any]:
    prompt = Path(row["prompt_path"]).read_text(encoding="utf-8").strip()
    input_path = Path(row["outputs"]["input"])
    image_url = host_public_image(input_path)
    payload = submit_payload(model["payload_kind"], prompt, image_url)

    run_root = OUT / "runs" / model["name"] / row["stem"]
    raw_path = run_root / "response_submit.json"
    poll_path = run_root / "response_poll.json"
    image_path = run_root / "output.png"
    summary_path = run_root / "summary.json"
    if summary_path.exists() and image_path.exists() and not force:
        existing = load_json(summary_path)
        if existing.get("status") == "completed":
            return existing
        if not rerun_failed:
            return existing

    run_root.mkdir(parents=True, exist_ok=True)
    max_attempts = 3 if model["name"] in {"nano_banana_2", "nano_banana_pro"} else 1
    last_submit: dict[str, Any] | None = None
    last_poll: dict[str, Any] | None = None
    failure_message = ""
    task_id = ""
    for attempt_index in range(max_attempts):
        submit_response = requests.post(
            f"{BASE_URL}{model['endpoint']}",
            headers=headers(),
            json=payload,
            timeout=60,
        )
        submit_response.raise_for_status()
        submit_payload_json = submit_response.json()
        last_submit = submit_payload_json
        raw_path.write_text(json.dumps(submit_payload_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if int(submit_payload_json.get("code", -1)) != 200:
            failure_message = json.dumps(submit_payload_json, ensure_ascii=False)
            break

        task_id = str((submit_payload_json.get("data") or {}).get("id") or "").strip()
        if not task_id:
            failure_message = "missing task id"
            break

        poll_payload = poll_result(task_id, timeout=900.0)
        last_poll = poll_payload
        poll_path.write_text(json.dumps(poll_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        data = poll_payload.get("data") or {}
        status = int(data.get("status", -1))
        if status == 2:
            result_urls = list(data.get("result") or [])
            if result_urls:
                download_image(result_urls[0], image_path)
                summary = {
                    "status": "completed",
                    "model": model["name"],
                    "model_label": model["label"],
                    "endpoint": model["endpoint"],
                    "stem": row["stem"],
                    "window_index": int(row["window_index"]),
                    "tile_type": row["tile_type"],
                    "prompt_path": row["prompt_path"],
                    "input_path": str(input_path),
                    "hosted_input_url": image_url,
                    "task_id": task_id,
                    "result_url": result_urls[0],
                    "output_path": str(image_path),
                    "submit_response": str(raw_path),
                    "poll_response": str(poll_path),
                    "attempt_count": attempt_index + 1,
                }
                summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return summary
            failure_message = "missing result image"
            break

        failure_message = str(data.get("message") or "task failed")
        if "timeout" in failure_message.lower() and attempt_index + 1 < max_attempts:
            time.sleep(3)
            continue
        break

    detail = failure_message or "unknown failure"
    failure_placeholder(image_path, f"{model['label']} failed", detail)
    summary = {
        "status": "failed",
        "model": model["name"],
        "model_label": model["label"],
        "endpoint": model["endpoint"],
        "stem": row["stem"],
        "window_index": int(row["window_index"]),
        "tile_type": row["tile_type"],
        "prompt_path": row["prompt_path"],
        "input_path": str(input_path),
        "hosted_input_url": image_url,
        "task_id": task_id or None,
        "result_url": None,
        "output_path": str(image_path),
        "submit_response": str(raw_path) if last_submit is not None else None,
        "poll_response": str(poll_path) if last_poll is not None else None,
        "failure_message": detail,
        "attempt_count": max_attempts,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def save_manifest(manifest_rows: list[dict[str, Any]], selected_indices: list[int]) -> None:
    payload = {
        "seed": RNG_SEED,
        "type_counts": TYPE_COUNTS,
        "selected_window_indices": selected_indices,
        "selected_rows": manifest_rows,
    }
    path = OUT / "selected_windows.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_model_names(models_arg: str) -> set[str]:
    if not models_arg or models_arg.strip().lower() == "all":
        return {model["name"] for model in MODELS}
    names = {name.strip() for name in models_arg.split(",") if name.strip()}
    known = {model["name"] for model in MODELS}
    unknown = sorted(names - known)
    if unknown:
        raise ValueError(f"unknown models: {', '.join(unknown)}")
    return names


def load_existing_results() -> dict[tuple[str, str], dict[str, Any]]:
    summary_path = OUT / "comparison_summary.json"
    if not summary_path.exists():
        return {}
    payload = load_json(summary_path)
    results = payload.get("results") or []
    return {
        (str(item["stem"]), str(item["model"])): item
        for item in results
    }


def font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def labeled_panel(path: Path, text: str, *, width: int = 240) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if image.width != width:
        height = max(1, round(image.height * width / image.width))
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    header = 34
    canvas = Image.new("RGB", (image.width, image.height + header), "white")
    canvas.paste(image, (0, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), text[:64], fill="black", font=font(16))
    return canvas


def build_contact_sheet(rows: list[dict[str, Any]], results: list[dict[str, Any]]) -> None:
    result_by_key = {(item["stem"], item["model"]): item for item in results}
    images: list[Image.Image] = []
    columns = ["Input"] + [model["label"] for model in MODELS]
    header_panels = []
    for label in columns:
        header = Image.new("RGB", (240, 40), "white")
        ImageDraw.Draw(header).text((8, 10), label, fill="black", font=font(18))
        header_panels.append(header)
    images.extend(header_panels)
    for row in rows:
        row_label = f"{row['tile_type']} win{int(row['window_index']):04d}"
        images.append(labeled_panel(Path(row["outputs"]["input"]), row_label))
        for model in MODELS:
            item = result_by_key[(row["stem"], model["name"])]
            images.append(labeled_panel(Path(item["output_path"]), model["label"]))
    cols = len(columns)
    cell_w = max(image.width for image in images)
    cell_h = max(image.height for image in images)
    sheet = Image.new("RGB", (cols * cell_w, math.ceil(len(images) / cols) * cell_h), "white")
    for index, image in enumerate(images):
        x = (index % cols) * cell_w
        y = (index // cols) * cell_h
        sheet.paste(image, (x, y))
    out_path = OUT / "comparison_contact_sheet.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    args = parse_args()
    selected_model_names = parse_model_names(args.models)
    selected_indices = choose_windows()
    if args.limit_windows > 0:
        selected_indices = selected_indices[: args.limit_windows]
    manifest_path = export_inputs(selected_indices, force=args.force)
    manifest = load_json(manifest_path)
    rows = list(manifest.get("selected") or [])
    if args.limit_windows > 0:
        rows = rows[: args.limit_windows]
    save_manifest(rows, selected_indices)

    tasks = [
        (row, model)
        for row in rows
        for model in MODELS
        if model["name"] in selected_model_names
    ]
    existing_results = load_existing_results()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        future_map = {
            executor.submit(
                run_one,
                row,
                model,
                force=args.force,
                rerun_failed=args.rerun_failed,
            ): (row, model)
            for row, model in tasks
        }
        for future in concurrent.futures.as_completed(future_map):
            row, model = future_map[future]
            result = future.result()
            print(f"completed {model['name']} {row['stem']}", flush=True)
            results.append(result)

    merged_results = dict(existing_results)
    for item in results:
        merged_results[(str(item["stem"]), str(item["model"]))] = item

    final_results = list(merged_results.values())
    final_results.sort(key=lambda item: (item["tile_type"], item["window_index"], item["model"]))
    summary_path = OUT / "comparison_summary.json"
    summary_path.write_text(json.dumps({"results": final_results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    build_contact_sheet(rows, final_results)
    print(json.dumps({"outdir": str(OUT), "window_count": len(rows), "result_count": len(final_results)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
