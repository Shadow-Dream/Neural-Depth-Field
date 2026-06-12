from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None
SEA_CENTER_PAD_PX = 64

def load_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def resolve_source_invalid_local(row: dict) -> np.ndarray:
    outputs = row["outputs"]
    source_invalid = outputs.get("source_invalid_mask")
    if source_invalid:
        path = Path(source_invalid)
        if path.exists():
            return load_mask(path)

    # Backward-compatibility for old next-round manifests that still wrote
    # stored_invalid_mask plus river-context visibility masks instead of a
    # canonical source_invalid_mask.
    stored_invalid = load_mask(outputs["stored_invalid_mask"])
    river_context_visible = (
        load_mask(outputs["river_context_visible_mask"])
        if outputs.get("river_context_visible_mask")
        else np.zeros_like(stored_invalid)
    )
    river_context_only = (
        load_mask(outputs["river_context_only_mask"])
        if outputs.get("river_context_only_mask")
        else np.zeros_like(stored_invalid)
    )
    if bool(row.get("river_context_rgb_visible")):
        return stored_invalid & (~river_context_visible)
    return stored_invalid | river_context_only


def center_mask_from_row(row: dict, shape: tuple[int, int]) -> np.ndarray:
    center_mask = np.zeros(shape, dtype=bool)
    cx0, cy0, cx1, cy1 = map(int, row["center_xyxy_local"])
    center_mask[cy0:cy1, cx0:cx1] = True
    return center_mask


def center_mask_padded_from_row(row: dict, shape: tuple[int, int], pad: int = SEA_CENTER_PAD_PX) -> np.ndarray:
    center_mask = np.zeros(shape, dtype=bool)
    cx0, cy0, cx1, cy1 = map(int, row["center_xyxy_local"])
    h, w = shape
    center_mask[max(0, cy0 - pad) : min(h, cy1 + pad), max(0, cx0 - pad) : min(w, cx1 + pad)] = True
    return center_mask


def compute_center_branch_local(
    tile_type: str,
    center_mask: np.ndarray,
    source_invalid_local: np.ndarray,
    exported_writeback_local: np.ndarray,
    sam_local: np.ndarray,
) -> np.ndarray:
    if tile_type == "sea":
        return center_mask & (source_invalid_local | exported_writeback_local)
    if tile_type in {"river", "estuary"}:
        return center_mask & (source_invalid_local | exported_writeback_local | sam_local)
    return center_mask & (source_invalid_local | exported_writeback_local)
