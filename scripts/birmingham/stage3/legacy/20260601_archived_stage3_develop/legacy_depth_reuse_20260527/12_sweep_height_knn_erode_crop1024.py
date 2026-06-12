#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"


def default_stage05_dir(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage2" / "05_height_map_and_invalid_v1"


def default_output_dir(city: str, stem: str) -> Path:
    return (
        WORKSPACE
        / "outputs"
        / city
        / "stage2"
        / "12_height_knn_erode_param_sweep_crop1024_v1"
        / stem
        / "grid_corrected_knn3_5_7_erode5_9_13_17"
    )


def parse_int_list(text: str) -> list[int]:
    vals = [int(v.strip()) for v in str(text).split(",") if v.strip()]
    if not vals:
        raise ValueError("empty integer list")
    for val in vals:
        if val < 1 or val % 2 == 0:
            raise ValueError(f"kernel diameters must be positive odd integers: {val}")
    return vals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop-only corrected height KNN + remaining-invalid dilation sweep. No InfiniDepth run."
    )
    parser.add_argument("--city", default="birmingham")
    parser.add_argument("--stem", default="triptych_b00_j000_win0003_r00660_01988_c06636_07964")
    parser.add_argument("--stage05-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--knn-diameters", default="3,5,7")
    parser.add_argument("--erode-diameters", default="5,9,13,17")
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--thumb-width", type=int, default=350)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ensure_clean_subdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.is_file():
            child.unlink()
    return path


def load_mask(path: Path, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.asarray(Image.open(path).convert("L"))[y0:y1, x0:x1] > 127


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def height_to_vis(height: np.ndarray, valid: np.ndarray, lo: float, hi: float) -> np.ndarray:
    vis = np.zeros(height.shape, dtype=np.uint8)
    scaled = np.clip((height - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255)
    vis[valid] = scaled[valid].astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(vis, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)


def overlay(base: np.ndarray, layers: list[tuple[np.ndarray, tuple[int, int, int], float]]) -> np.ndarray:
    out = base.astype(np.float32).copy()
    for mask, color, alpha in layers:
        out[mask] = out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def label_cell(image: np.ndarray, title: str, subtitle: str) -> Image.Image:
    im = Image.fromarray(image.astype(np.uint8), mode="RGB")
    canvas = Image.new("RGB", (im.width, im.height + 72), "white")
    canvas.paste(im, (0, 72))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="black")
    draw.text((8, 32), subtitle[:140], fill="black")
    return canvas


def make_knn_fill_mask(valid: np.ndarray, invalid: np.ndarray, diameter: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (diameter, diameter))
    support = cv2.dilate(
        valid.astype(np.uint8),
        kernel,
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    return support & invalid


def dilate_mask(mask: np.ndarray, diameter: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (diameter, diameter))
    return cv2.dilate(
        mask.astype(np.uint8),
        kernel,
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def fill_height_from_local_knn(
    height: np.ndarray,
    valid: np.ndarray,
    fill_mask: np.ndarray,
    diameter: int,
    knn_k: int,
) -> np.ndarray:
    filled = height.copy()
    ys, xs = np.nonzero(fill_mask)
    if len(ys) == 0:
        return filled

    radius = int(diameter) // 2
    h, w = valid.shape
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            offsets.append((dy * dy + dx * dx, dy, dx))
    offsets.sort()

    count = np.zeros(len(ys), dtype=np.int16)
    weight_sum = np.zeros(len(ys), dtype=np.float32)
    value_sum = np.zeros(len(ys), dtype=np.float32)
    for dist2, dy, dx in offsets:
        if not np.any(count < knn_k):
            break
        sy = ys + dy
        sx = xs + dx
        inside = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w) & (count < knn_k)
        if not np.any(inside):
            continue
        supported = inside.copy()
        supported[inside] = valid[sy[inside], sx[inside]]
        if not np.any(supported):
            continue
        weight = 1.0 / max(float(dist2), 1.0)
        value_sum[supported] += height[sy[supported], sx[supported]].astype(np.float32) * weight
        weight_sum[supported] += weight
        count[supported] += 1

    ok = count > 0
    filled[ys[ok], xs[ok]] = value_sum[ok] / weight_sum[ok]
    return filled


def main() -> int:
    args = parse_args()
    city = str(args.city)
    stem = str(args.stem)
    knn_diameters = parse_int_list(args.knn_diameters)
    erode_diameters = parse_int_list(args.erode_diameters)
    knn_k = max(1, int(args.knn_k))

    stage05_dir = Path(args.stage05_dir).resolve() if args.stage05_dir else default_stage05_dir(city).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else default_output_dir(city, stem).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for child in out_dir.iterdir():
        if child.is_file():
            child.unlink()
    mask_dir = ensure_clean_subdir(out_dir / "masks")
    height_dir = ensure_clean_subdir(out_dir / "height_npy")
    review_dir = ensure_clean_subdir(out_dir / "review")

    stage05 = load_json(stage05_dir / "summary.json")
    record = next(item for item in stage05["selected_crop1024"] if item["stem"] == stem)
    x0, y0, x1, y1 = [int(v) for v in record["height_global_crop_xyxy"]]
    box = (x0, y0, x1, y1)
    height = np.load(stage05["outputs"]["height_padded_npy"]).astype(np.float32, copy=False)[y0:y1, x0:x1]
    invalid = load_mask(Path(stage05["outputs"]["height_invalid_pre_river"]), box)
    river = load_mask(Path(stage05["outputs"]["river_mask_used_for_height_invalid"]), box)
    valid = (~invalid) & np.isfinite(height)

    values = height[valid]
    lo, hi = np.percentile(values.astype(np.float32), [1.0, 99.0])
    cells: dict[tuple[int, int], Image.Image] = {}
    records = []

    for knn_diameter in knn_diameters:
        knn_fill = make_knn_fill_mask(valid, invalid, knn_diameter)
        knn_height = fill_height_from_local_knn(height, valid, knn_fill, knn_diameter, knn_k)
        remaining_after_knn = invalid & (~knn_fill)
        for erode_diameter in erode_diameters:
            dilated_remaining = dilate_mask(remaining_after_knn, erode_diameter)
            final_pre_river = dilated_remaining
            final_invalid = final_pre_river | river
            effective_knn_fill = knn_fill & (~final_pre_river)
            original_valid_eroded = valid & final_pre_river

            tag = f"knn{knn_diameter:02d}_erode{erode_diameter:02d}"
            height_for_inpaint = knn_height.copy()
            height_for_inpaint[final_invalid] = np.nan

            save_mask(knn_fill, mask_dir / f"{stem}_{tag}_knn_filled_before_erode.png")
            save_mask(remaining_after_knn, mask_dir / f"{stem}_{tag}_remaining_invalid_after_knn.png")
            save_mask(dilated_remaining, mask_dir / f"{stem}_{tag}_dilated_remaining_invalid_pre_river.png")
            save_mask(final_invalid, mask_dir / f"{stem}_{tag}_final_invalid_with_river.png")
            save_mask(original_valid_eroded, mask_dir / f"{stem}_{tag}_original_valid_eroded.png")
            height_path = height_dir / f"{stem}_{tag}_height_remaining_invalid_nan.npy"
            np.save(height_path, height_for_inpaint.astype(np.float32))

            review = overlay(
                height_to_vis(knn_height, (~final_invalid) & np.isfinite(knn_height), float(lo), float(hi)),
                [
                    (effective_knn_fill, (0, 255, 0), 0.75),
                    (original_valid_eroded, (255, 150, 0), 0.75),
                    (river, (0, 255, 255), 0.65),
                    (final_invalid, (255, 0, 0), 1.0),
                ],
            )
            review_path = review_dir / f"{stem}_{tag}_review.png"
            Image.fromarray(review, mode="RGB").save(review_path)

            records.append(
                {
                    "tag": tag,
                    "knn_kernel_diameter": int(knn_diameter),
                    "erode_diameter": int(erode_diameter),
                    "remaining_invalid_dilate_diameter": int(erode_diameter),
                    "knn_k_neighbors": int(knn_k),
                    "knn_filled_before_erode_pixels": int(knn_fill.sum()),
                    "remaining_invalid_after_knn_pixels": int(remaining_after_knn.sum()),
                    "dilated_remaining_invalid_pre_river_pixels": int(dilated_remaining.sum()),
                    "original_valid_pixels_eroded": int(original_valid_eroded.sum()),
                    "effective_knn_filled_pixels_after_erode": int(effective_knn_fill.sum()),
                    "final_invalid_with_river_pixels": int(final_invalid.sum()),
                    "review": str(review_path),
                    "final_invalid_mask": str(mask_dir / f"{stem}_{tag}_final_invalid_with_river.png"),
                    "height_for_infinidepth": str(height_path),
                }
            )
            cells[(erode_diameter, knn_diameter)] = label_cell(
                review,
                f"knn={knn_diameter}, erode={erode_diameter}",
                (
                    f"green={int(effective_knn_fill.sum())}, "
                    f"orange={int(original_valid_eroded.sum())}, "
                    f"invalid={int(final_invalid.sum())}"
                ),
            )

    thumb_width = int(args.thumb_width)
    thumbs = {
        key: image.resize((thumb_width, round(image.height * thumb_width / image.width)), Image.Resampling.BILINEAR)
        for key, image in cells.items()
    }
    cell_w = max(image.width for image in thumbs.values())
    cell_h = max(image.height for image in thumbs.values())
    left_w = 190
    top_h = 64
    gap = 8
    canvas = Image.new(
        "RGB",
        (
            left_w + gap + len(knn_diameters) * (cell_w + gap),
            top_h + gap + len(erode_diameters) * (cell_h + gap),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "vertical: erode diameter", fill="black")
    draw.text((left_w + cell_w, 8), "horizontal: KNN kernel diameter", fill="black")
    for col, knn_diameter in enumerate(knn_diameters):
        draw.text((left_w + gap + col * (cell_w + gap) + 8, 38), f"knn={knn_diameter}", fill="black")
    for row, erode_diameter in enumerate(erode_diameters):
        y = top_h + gap + row * (cell_h + gap)
        draw.text((8, y + cell_h // 2 - 8), f"erode={erode_diameter}", fill="black")
        for col, knn_diameter in enumerate(knn_diameters):
            canvas.paste(thumbs[(erode_diameter, knn_diameter)], (left_w + gap + col * (cell_w + gap), y))

    contact_path = out_dir / f"{stem}_grid_corrected_knn3_5_7_erode5_9_13_17.png"
    canvas.save(contact_path)

    summary = {
        "script": str(Path(__file__).resolve()),
        "stem": stem,
        "method": (
            "Corrected semantics: first KNN-fill original invalid pixels that have valid support in the KNN kernel; "
            "then dilate the remaining invalid mask by erode_diameter. This is equivalent to eroding the valid height "
            "region around the remaining invalid area. River is ORed into final invalid. No InfiniDepth was run."
        ),
        "colors": "green=KNN fill that survives erode; orange=original valid re-invalidated by erode; pure red=final invalid mask; cyan=river",
        "source_height_global_crop_xyxy": [x0, y0, x1, y1],
        "knn_diameters_horizontal": knn_diameters,
        "erode_diameters_vertical": erode_diameters,
        "original_counts": {
            "invalid_pre_river_pixels": int(invalid.sum()),
            "valid_pre_river_pixels": int(valid.sum()),
            "river_pixels": int(river.sum()),
            "final_invalid_with_river_pixels_before_knn": int((invalid | river).sum()),
        },
        "contact_sheet": str(contact_path),
        "records": records,
    }
    write_json(out_dir / "summary.json", summary)
    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "contact_sheet": str(contact_path),
                "summary": str(out_dir / "summary.json"),
                "records": records,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
