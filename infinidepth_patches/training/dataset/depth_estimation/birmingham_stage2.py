from __future__ import annotations

import json
import os
from os.path import join

import cv2
import hydra
import numpy as np
from omegaconf import DictConfig
from torchvision.transforms import Compose

from training.utils.logger import Log


EPS = 1e-6


class Dataset:
    def __init__(self, **kwargs):
        super().__init__()
        self.cfg = DictConfig(kwargs)
        self.dataset_name = self.cfg.get("dataset_name", "birmingham_stage2_random")
        self.split = self.cfg.get("split", "train")
        self.num_files = int(self.cfg.get("num_files", 4096))
        self.crop_width = int(self.cfg.get("crop_width", 672))
        self.crop_height = int(self.cfg.get("crop_height", 512))
        self.upscale = int(self.cfg.get("upscale", 1))
        self.output_width = self.crop_width * self.upscale
        self.output_height = self.crop_height * self.upscale
        self.camera_margin_m = float(self.cfg.get("camera_margin_m", 5.0))
        self.camera_height_mode = self.cfg.get("camera_height_mode", "local_robust_range_margin")
        self.camera_margin_alpha = float(self.cfg.get("camera_margin_alpha", 0.25))
        self.camera_margin_min_m = float(self.cfg.get("camera_margin_min_m", 5.0))
        self.camera_margin_max_m = self.cfg.get("camera_margin_max_m", None)
        self.camera_margin_max_m = None if self.camera_margin_max_m is None else float(self.camera_margin_max_m)
        self.camera_range_quantiles = self.cfg.get("camera_range_quantiles", [0.01, 0.99])
        self.mask_swap_enabled = bool(self.cfg.get("mask_swap_enabled", True))
        self.mask_swap_prob = float(self.cfg.get("mask_swap_prob", 0.75))
        self.mask_swap_max_drop_ratio = float(self.cfg.get("mask_swap_max_drop_ratio", 0.60))
        self.depth_knn_diameter = int(self.cfg.get("depth_knn_diameter", 3))
        self.depth_erode_diameter = int(self.cfg.get("depth_erode_diameter", 9))
        self.depth_knn_k = int(self.cfg.get("depth_knn_k", 5))
        self.center_outside_pad_px = int(self.cfg.get("center_outside_pad_px", 0))
        self.center_require_land = bool(self.cfg.get("center_require_land", False))
        self.window_water_preferred_min_ratio = float(self.cfg.get("window_water_preferred_min_ratio", 0.0))
        self.window_water_max_ratio = float(self.cfg.get("window_water_max_ratio", 1.0))
        self.coastal_sample_prob = float(self.cfg.get("coastal_sample_prob", 0.0))
        self.min_land_ratio = float(self.cfg.get("min_land_ratio", 0.10))
        self.min_valid_ratio = float(self.cfg.get("min_valid_ratio", 0.10))
        self.max_tries = int(self.cfg.get("max_tries", 200))
        self.seed = int(self.cfg.get("seed", 20260528))
        self.fixed_window_manifest_path = self._path("fixed_window_manifest_path")
        self.deterministic_fixed_windows = bool(self.cfg.get("deterministic_fixed_windows", False))
        fixed_window_sample_prob = self.cfg.get("fixed_window_sample_prob", None)
        self.fixed_window_sample_prob = None if fixed_window_sample_prob is None else float(fixed_window_sample_prob)
        self.use_fixed_window_camera_height = bool(self.cfg.get("use_fixed_window_camera_height", True))
        self.heldout_mask_path = self._path("heldout_mask_path")
        self.heldout_exclude_from_target = bool(self.cfg.get("heldout_exclude_from_target", False))
        self.heldout_exclude_from_prompt = bool(self.cfg.get("heldout_exclude_from_prompt", False))
        self.heldout_as_hidden = bool(self.cfg.get("heldout_as_hidden", False))
        self.random_exclude_mask_path = self._path("random_exclude_mask_path")
        self.random_exclude_from_target = bool(self.cfg.get("random_exclude_from_target", False))
        self.random_exclude_from_prompt = bool(self.cfg.get("random_exclude_from_prompt", False))
        self.random_exclude_from_camera_height = bool(self.cfg.get("random_exclude_from_camera_height", False))
        self.random_max_exclude_ratio = float(self.cfg.get("random_max_exclude_ratio", 1.0))
        self.camera_height_map_path = self._path("camera_height_map_path")
        self.use_camera_height_map = bool(self.cfg.get("use_camera_height_map", False))
        self.dino_feature_cache_dir = self._path("dino_feature_cache_dir") or os.environ.get("DINO_FEATURE_CACHE_DIR", "")
        self.params = None
        self._validate_depth_preprocess_params()

        self.build_sources()
        self.build_transforms()
        Log.info(
            f"{self.split} split of {self.dataset_name}: dynamic random crops, "
            f"len={self.num_files}, crop={self.crop_width}x{self.crop_height}, "
            f"upscale={self.upscale}, output={self.output_width}x{self.output_height}, "
            f"depth_knn_diameter={self.depth_knn_diameter}, depth_erode_diameter={self.depth_erode_diameter}, "
            f"fixed_windows={len(self.fixed_windows)}, fixed_window_sample_prob={self.fixed_window_sample_prob}."
        )

    def update_params(self, params):
        self.params = params

    def _path(self, key: str) -> str:
        data_root = self.cfg.get("data_root", "")
        path = self.cfg.get(key)
        if path is None:
            return ""
        return path if os.path.isabs(path) else join(data_root, path)

    def _validate_depth_preprocess_params(self) -> None:
        for name, value in (
            ("depth_knn_diameter", self.depth_knn_diameter),
            ("depth_erode_diameter", self.depth_erode_diameter),
        ):
            if value < 1 or value % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer; got {value}")
        if self.depth_knn_k < 1:
            raise ValueError(f"depth_knn_k must be positive; got {self.depth_knn_k}")

    def _dilate_mask(self, mask: np.ndarray, diameter: int) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(diameter), int(diameter)))
        return cv2.dilate(
            mask.astype(np.uint8),
            kernel,
            iterations=1,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)

    def _make_depth_knn_fill_mask(self, valid: np.ndarray, invalid: np.ndarray) -> np.ndarray:
        support = self._dilate_mask(valid, self.depth_knn_diameter)
        return support & invalid

    def _final_depth_invalid_mask(self, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw_invalid = ~valid
        knn_fill = self._make_depth_knn_fill_mask(valid, raw_invalid)
        remaining_after_knn = raw_invalid & (~knn_fill)
        final_invalid = self._dilate_mask(remaining_after_knn, self.depth_erode_diameter)
        return final_invalid, knn_fill, remaining_after_knn

    def build_sources(self):
        rgb_path = self._path("rgb_path")
        height_path = self._path("height_path")
        inside_path = self._path("inside_mask_path")
        river_path = self._path("river_mask_path")
        outside_path = self._path("outside_mask_path")
        water_path = self._path("water_mask_path")
        raw_height_invalid_path = self._path("raw_height_invalid_mask_path") or self._path("height_invalid_mask_path")
        if not rgb_path or not os.path.exists(rgb_path):
            raise FileNotFoundError(f"RGB file does not exist: {rgb_path}")
        if not height_path or not os.path.exists(height_path):
            raise FileNotFoundError(f"Height file does not exist: {height_path}")
        if not inside_path or not os.path.exists(inside_path):
            raise FileNotFoundError(f"Inside/land mask file does not exist: {inside_path}")

        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        if rgb is None:
            raise ValueError(f"Could not read RGB file: {rgb_path}")
        self.rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        self.height = np.load(height_path).astype(np.float32)
        self.inside_mask = cv2.imread(inside_path, cv2.IMREAD_GRAYSCALE) > 0
        if river_path and os.path.exists(river_path):
            self.river_mask = cv2.imread(river_path, cv2.IMREAD_GRAYSCALE) > 0
        else:
            self.river_mask = np.zeros(self.inside_mask.shape, dtype=bool)
        if water_path and os.path.exists(water_path):
            self.water_mask = cv2.imread(water_path, cv2.IMREAD_GRAYSCALE) > 0
        else:
            self.water_mask = self.river_mask.copy()
        if outside_path and os.path.exists(outside_path):
            self.outside_mask = cv2.imread(outside_path, cv2.IMREAD_GRAYSCALE) > 0
        else:
            self.outside_mask = ~self.inside_mask
        if self.heldout_mask_path:
            if not os.path.exists(self.heldout_mask_path):
                raise FileNotFoundError(f"Held-out mask file does not exist: {self.heldout_mask_path}")
            heldout_mask = cv2.imread(self.heldout_mask_path, cv2.IMREAD_GRAYSCALE)
            if heldout_mask is None:
                raise ValueError(f"Could not read held-out mask file: {self.heldout_mask_path}")
            self.heldout_mask = heldout_mask > 0
        else:
            self.heldout_mask = np.zeros(self.inside_mask.shape, dtype=bool)
        if self.random_exclude_mask_path:
            if not os.path.exists(self.random_exclude_mask_path):
                raise FileNotFoundError(f"Random exclude mask file does not exist: {self.random_exclude_mask_path}")
            random_exclude_mask = cv2.imread(self.random_exclude_mask_path, cv2.IMREAD_GRAYSCALE)
            if random_exclude_mask is None:
                raise ValueError(f"Could not read random exclude mask file: {self.random_exclude_mask_path}")
            self.random_exclude_mask = random_exclude_mask > 0
        else:
            self.random_exclude_mask = np.zeros(self.inside_mask.shape, dtype=bool)
        if self.camera_height_map_path:
            if not os.path.exists(self.camera_height_map_path):
                raise FileNotFoundError(f"Camera height map file does not exist: {self.camera_height_map_path}")
            self.camera_height_map = np.load(self.camera_height_map_path, mmap_mode="r")
            if self.camera_height_map.dtype != np.float32:
                self.camera_height_map = np.asarray(self.camera_height_map, dtype=np.float32)
        else:
            self.camera_height_map = np.full(self.height.shape, np.nan, dtype=np.float32)
        self.raw_valid_height = np.isfinite(self.height) & (self.height > EPS)
        raw_height_invalid = ~self.raw_valid_height
        if raw_height_invalid_path:
            if not os.path.exists(raw_height_invalid_path):
                raise FileNotFoundError(f"Raw height invalid mask file does not exist: {raw_height_invalid_path}")
            raw_height_invalid_mask = cv2.imread(raw_height_invalid_path, cv2.IMREAD_GRAYSCALE)
            if raw_height_invalid_mask is None:
                raise ValueError(f"Could not read raw height invalid mask file: {raw_height_invalid_path}")
            raw_height_invalid_mask = raw_height_invalid_mask > 0
            if raw_height_invalid_mask.shape != self.height.shape:
                raise ValueError(
                    f"Raw height invalid mask shape mismatch: mask={raw_height_invalid_mask.shape}, height={self.height.shape}"
                )
            if not np.array_equal(raw_height_invalid_mask, raw_height_invalid):
                mismatch = int(np.count_nonzero(raw_height_invalid_mask != raw_height_invalid))
                raise ValueError(
                    "Raw height invalid mask does not match canonical invalid mask derived from height "
                    f"(~(isfinite(height) & height > {EPS})); mismatch_pixels={mismatch}, path={raw_height_invalid_path}"
                )
        self.source_depth_invalid_mask, _, _ = self._final_depth_invalid_mask(self.raw_valid_height)
        self.valid_height = self.raw_valid_height & (~self.source_depth_invalid_mask)

        if (
            self.rgb.shape[:2] != self.height.shape
            or self.height.shape != self.inside_mask.shape
            or self.height.shape != self.source_depth_invalid_mask.shape
            or self.height.shape != self.water_mask.shape
            or self.height.shape != self.outside_mask.shape
            or self.height.shape != self.heldout_mask.shape
            or self.height.shape != self.random_exclude_mask.shape
            or self.height.shape != self.camera_height_map.shape
        ):
            raise ValueError(
                f"Shape mismatch: rgb={self.rgb.shape[:2]}, height={self.height.shape}, "
                f"inside_mask={self.inside_mask.shape}, source_depth_invalid_mask={self.source_depth_invalid_mask.shape}, "
                f"water_mask={self.water_mask.shape}, outside_mask={self.outside_mask.shape}, "
                f"heldout_mask={self.heldout_mask.shape}, random_exclude_mask={self.random_exclude_mask.shape}, "
                f"camera_height_map={self.camera_height_map.shape}"
            )

        self.land_mask = self.inside_mask & (~self.water_mask)
        self.center_allowed_mask = self._build_center_allowed_mask()
        valid_vals = self.height[self.valid_height]
        if valid_vals.size == 0:
            raise ValueError("No finite height values in Stage2 height map.")
        self.global_camera_height_m = float(self.cfg.get("camera_height_m", float(valid_vals.max()) + self.camera_margin_m))
        if self.global_camera_height_m <= float(valid_vals.max()):
            raise ValueError(
                f"camera_height_m must be above max valid height; got {self.global_camera_height_m} <= {valid_vals.max()}"
            )
        if self.camera_height_mode not in ("local_max_plus_margin", "local_robust_range_margin", "global"):
            raise ValueError(f"Invalid camera_height_mode: {self.camera_height_mode}")
        self.height_hw = self.height.shape
        self.crop_area = self.crop_width * self.crop_height
        self._rng = np.random.default_rng(self.seed)
        self.fixed_windows = self._load_fixed_windows()
        if self.fixed_window_sample_prob is None:
            self.fixed_window_sample_prob = 1.0 if self.fixed_windows else 0.0
        if not 0.0 <= self.fixed_window_sample_prob <= 1.0:
            raise ValueError(f"fixed_window_sample_prob must be in [0, 1]; got {self.fixed_window_sample_prob}")

    def _load_fixed_windows(self) -> list[dict]:
        if not self.fixed_window_manifest_path:
            return []
        if not os.path.exists(self.fixed_window_manifest_path):
            raise FileNotFoundError(f"Fixed window manifest does not exist: {self.fixed_window_manifest_path}")
        with open(self.fixed_window_manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        windows = manifest if isinstance(manifest, list) else manifest.get("windows")
        if windows is None:
            raise ValueError(f"Fixed window manifest must be a list or contain a 'windows' list: {self.fixed_window_manifest_path}")
        out = []
        for i, item in enumerate(windows):
            xyxy = item.get("crop_xyxy") or item.get("crop_xyxy_stage2")
            if xyxy is None and all(k in item for k in ("x0", "y0", "x1", "y1")):
                xyxy = [item["x0"], item["y0"], item["x1"], item["y1"]]
            if xyxy is None and "center_xy" in item:
                cx, cy = [int(v) for v in item["center_xy"]]
                left = self.crop_width // 2
                top = self.crop_height // 2
                xyxy = [cx - left, cy - top, cx - left + self.crop_width, cy - top + self.crop_height]
            if xyxy is None:
                raise ValueError(f"Fixed window #{i} has no crop_xyxy or center_xy.")
            x0, y0, x1, y1 = [int(v) for v in xyxy]
            if x1 - x0 != self.crop_width or y1 - y0 != self.crop_height:
                raise ValueError(
                    f"Fixed window #{i} has wrong size: {[x0, y0, x1, y1]}, "
                    f"expected {self.crop_width}x{self.crop_height}"
                )
            if x0 < 0 or y0 < 0 or x1 > self.height.shape[1] or y1 > self.height.shape[0]:
                raise ValueError(f"Fixed window #{i} is out of bounds: {[x0, y0, x1, y1]}")
            out.append({"crop_xyxy": [x0, y0, x1, y1], **item})
        if len(out) == 0:
            raise ValueError(f"Fixed window manifest has no windows: {self.fixed_window_manifest_path}")
        self.num_files = int(self.cfg.get("num_files", len(out)))
        return out

    def _load_dino_feature_cache(self, sample: dict, x0: int, y0: int) -> None:
        if not self.dino_feature_cache_dir:
            return
        cache_path = join(self.dino_feature_cache_dir, f"x{x0:05d}_y{y0:05d}.npz")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"DINO feature cache missing for crop x{x0:05d}_y{y0:05d}: {cache_path}")
        with np.load(cache_path) as data:
            layer_count = int(data["layer_count"][0])
            for layer_idx in range(layer_count):
                sample[f"cached_dino_feature_{layer_idx}_tokens"] = np.ascontiguousarray(
                    data[f"feature_{layer_idx}_tokens"].astype(np.float32)
                )
                cls_key = f"feature_{layer_idx}_class"
                if cls_key in data:
                    sample[f"cached_dino_feature_{layer_idx}_class"] = np.ascontiguousarray(
                        data[cls_key].astype(np.float32)
                    )
            sample["cached_dino_patch_hw"] = np.asarray(data["patch_hw"], dtype=np.int32)

    def _build_center_allowed_mask(self) -> np.ndarray:
        h, w = self.height.shape
        left = self.crop_width // 2
        right = self.crop_width - left
        top = self.crop_height // 2
        bottom = self.crop_height - top

        allowed = np.zeros((h, w), dtype=bool)
        allowed[top : h - bottom + 1, left : w - right + 1] = True
        if self.center_require_land:
            allowed &= self.land_mask
        if self.center_outside_pad_px > 0:
            diameter = self.center_outside_pad_px * 2 + 1
            outside_pad = cv2.dilate(
                self.outside_mask.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_RECT, (diameter, diameter)),
                iterations=1,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=1,
            ).astype(bool)
        else:
            outside_pad = self.outside_mask
        allowed &= ~outside_pad
        if int(allowed.sum()) == 0:
            raise ValueError("No allowed crop centers after applying center land/outside constraints.")
        return allowed

    def build_transforms(self):
        transforms = self.cfg.get("transforms", [])
        if len(transforms) == 0:
            self.transform = lambda x: x
            return
        log_str = f"{self.dataset_name} transform layers: \n"
        compose_transforms = []
        for idx, transform in enumerate(transforms):
            log_str += (str(transform) + "\n") if idx != len(transforms) - 1 else str(transform)
            if isinstance(transform, dict) or isinstance(transform, DictConfig):
                transform = hydra.utils.instantiate(transform)
            compose_transforms.append(transform)
        Log.info(log_str)
        self.transform = Compose(compose_transforms)

    def _sample_box(self, prefer_coastal: bool | None = None) -> tuple[int, int, int, int]:
        h, w = self.height_hw
        left = self.crop_width // 2
        right = self.crop_width - left
        top = self.crop_height // 2
        bottom = self.crop_height - top
        if prefer_coastal is None:
            prefer_coastal = self._rng.random() < self.coastal_sample_prob

        phases = (True, False) if prefer_coastal and self.window_water_preferred_min_ratio > 0.0 else (False,)
        for phase_prefer_water in phases:
            for _ in range(self.max_tries):
                cx = int(self._rng.integers(left, w - right + 1))
                cy = int(self._rng.integers(top, h - bottom + 1))
                if not self.center_allowed_mask[cy, cx]:
                    continue
                x0 = cx - left
                y0 = cy - top
                x1 = x0 + self.crop_width
                y1 = y0 + self.crop_height
                land_ratio = float(self.land_mask[y0:y1, x0:x1].mean())
                if land_ratio < self.min_land_ratio:
                    continue
                water_ratio = float(self.water_mask[y0:y1, x0:x1].mean())
                if water_ratio > self.window_water_max_ratio:
                    continue
                if phase_prefer_water and water_ratio < self.window_water_preferred_min_ratio:
                    continue
                valid_ratio = float(self.valid_height[y0:y1, x0:x1].mean())
                if valid_ratio < self.min_valid_ratio:
                    continue
                if self.random_max_exclude_ratio < 1.0:
                    exclude_ratio = float(self.random_exclude_mask[y0:y1, x0:x1].mean())
                    if exclude_ratio > self.random_max_exclude_ratio:
                        continue
                return x0, y0, x1, y1
        raise RuntimeError(
            f"Failed to sample a crop after {self.max_tries} tries; "
            f"min_land_ratio={self.min_land_ratio}, min_valid_ratio={self.min_valid_ratio}, "
            f"window_water_preferred_min_ratio={self.window_water_preferred_min_ratio}, "
            f"window_water_max_ratio={self.window_water_max_ratio}"
        )

    def _resize(self, arr: np.ndarray, interpolation: int) -> np.ndarray:
        return cv2.resize(arr, (self.output_width, self.output_height), interpolation=interpolation)

    def _camera_height_for_crop(self, height: np.ndarray, valid: np.ndarray, fixed_window: dict | None = None) -> float:
        if self.use_fixed_window_camera_height and fixed_window is not None and "camera_height_m" in fixed_window:
            camera_height_m = float(fixed_window["camera_height_m"])
            vals = height[valid]
            if vals.size == 0:
                raise ValueError("Cannot use fixed window camera height with no valid pixels.")
            zmax = float(vals.max())
            if camera_height_m <= zmax:
                raise ValueError(
                    f"Fixed window camera_height_m must be above max valid height; "
                    f"got {camera_height_m} <= {zmax} for crop {fixed_window.get('crop_xyxy')}"
                )
            return camera_height_m
        vals = height[valid]
        zmax = float(vals.max())
        if self.camera_height_mode == "local_max_plus_margin":
            margin = self.camera_margin_m
        elif self.camera_height_mode == "local_robust_range_margin":
            q_lo, q_hi = self.camera_range_quantiles
            z_lo, z_hi = np.quantile(vals, [float(q_lo), float(q_hi)])
            robust_range = max(float(z_hi - z_lo), 0.0)
            margin = max(self.camera_margin_min_m, self.camera_margin_alpha * robust_range)
            if self.camera_margin_max_m is not None:
                margin = min(margin, self.camera_margin_max_m)
        else:
            return self.global_camera_height_m
        return zmax + float(margin)

    def _local_depth_knn_fill(self, height: np.ndarray, valid: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
        filled = height.copy()
        ys, xs = np.nonzero(fill_mask)
        if len(ys) == 0:
            return filled

        h, w = height.shape
        radius = self.depth_knn_diameter // 2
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
            if int((count < self.depth_knn_k).sum()) == 0:
                break
            sy = ys + dy
            sx = xs + dx
            inside = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w) & (count < self.depth_knn_k)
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

    def _preprocess_depth_height_crop(self, height: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
        raw_valid = np.isfinite(height) & (height > EPS)
        final_invalid, knn_fill, remaining_after_knn = self._final_depth_invalid_mask(raw_valid)
        height_filled = self._local_depth_knn_fill(height, raw_valid, knn_fill)
        valid = (np.isfinite(height_filled) & (height_filled > EPS)) & (~final_invalid)
        height_filled[~valid] = np.nan
        summary = {
            "raw_invalid_pixels": int((~raw_valid).sum()),
            "knn_fill_pixels": int(knn_fill.sum()),
            "remaining_after_knn_pixels": int(remaining_after_knn.sum()),
            "final_invalid_pixels": int(final_invalid.sum()),
        }
        return height_filled, valid, raw_valid, summary

    def _mask_swapped_prompt_visible_mask(self, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        prompt_visible = valid.copy()
        empty_hidden = np.zeros_like(valid, dtype=bool)
        if (not self.mask_swap_enabled) or self._rng.random() >= self.mask_swap_prob:
            return prompt_visible, empty_hidden

        valid_count = int(valid.sum())
        if valid_count <= 10:
            return prompt_visible, empty_hidden

        h, w = valid.shape
        donor_invalid = None
        for _ in range(self.max_tries):
            dx0, dy0, dx1, dy1 = self._sample_box(prefer_coastal=False)
            donor = self.source_depth_invalid_mask[dy0:dy1, dx0:dx1]
            if donor.shape != valid.shape:
                donor = cv2.resize(donor.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if (donor & valid).sum() > 10:
                donor_invalid = donor
                break
        if donor_invalid is None:
            return prompt_visible, empty_hidden

        drop_mask = donor_invalid & valid
        max_drop = int(valid_count * self.mask_swap_max_drop_ratio)
        drop_count = int(drop_mask.sum())
        if max_drop > 0 and drop_count > max_drop:
            y, x = np.nonzero(drop_mask)
            keep = self._rng.choice(y.size, size=max_drop, replace=False)
            limited = np.zeros_like(drop_mask)
            limited[y[keep], x[keep]] = True
            drop_mask = limited
        prompt_visible[drop_mask] = False
        if int(prompt_visible.sum()) <= 10:
            return valid.copy(), empty_hidden
        return prompt_visible, drop_mask

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index, params = index
        else:
            params = None

        old_rng = None
        if self.fixed_windows and self.deterministic_fixed_windows:
            old_rng = self._rng
            self._rng = np.random.default_rng(self.seed + int(index) * 1000003)

        try:
            fixed = None
            use_fixed = bool(self.fixed_windows) and (self._rng.random() < self.fixed_window_sample_prob)
            if use_fixed:
                fixed = self.fixed_windows[int(index) % len(self.fixed_windows)]
                x0, y0, x1, y1 = fixed["crop_xyxy"]
            else:
                x0, y0, x1, y1 = self._sample_box()
            rgb = self.rgb[y0:y1, x0:x1]
            height = self.height[y0:y1, x0:x1]
            height, valid, raw_valid, depth_preprocess_summary = self._preprocess_depth_height_crop(height)
            source_valid = np.isfinite(height) & (height > EPS)
            valid &= raw_valid
            heldout_mask = self.heldout_mask[y0:y1, x0:x1] & valid
            random_exclude_mask = np.zeros_like(valid, dtype=bool)
            if (
                self.random_exclude_from_target
                or self.random_exclude_from_prompt
                or self.random_exclude_from_camera_height
            ):
                random_exclude_mask = self.random_exclude_mask[y0:y1, x0:x1] & valid

            depth = np.zeros_like(height, dtype=np.float32)
            source_depth = np.zeros_like(height, dtype=np.float32)
            camera_height_crop = None
            if self.use_camera_height_map:
                camera_height_crop = self.camera_height_map[y0:y1, x0:x1]
                camera_map_valid = np.isfinite(camera_height_crop) & (camera_height_crop > height)
                if int((valid & camera_map_valid).sum()) > 10:
                    depth[valid & camera_map_valid] = camera_height_crop[valid & camera_map_valid] - height[valid & camera_map_valid]
                    if fixed is not None and "camera_height_m" in fixed:
                        camera_height_m = float(fixed["camera_height_m"])
                    else:
                        camera_height_m = float(np.median(camera_height_crop[valid & camera_map_valid]))
                    valid_without_map = valid & (~camera_map_valid)
                    if fixed is not None and "camera_height_m" in fixed and int(valid_without_map.sum()) > 0:
                        scalar_depth = camera_height_m - height[valid_without_map]
                        scalar_ok = np.isfinite(scalar_depth) & (scalar_depth > EPS)
                        ys, xs = np.nonzero(valid_without_map)
                        if int(scalar_ok.sum()) > 0:
                            depth[ys[scalar_ok], xs[scalar_ok]] = scalar_depth[scalar_ok]
                    valid = valid & (depth > EPS)
                    source_map_valid = source_valid & camera_map_valid
                    source_depth[source_map_valid] = camera_height_crop[source_map_valid] - height[source_map_valid]
                    source_needs_scalar = source_valid & (~source_map_valid)
                    if fixed is not None and "camera_height_m" in fixed:
                        source_depth[source_needs_scalar] = camera_height_m - height[source_needs_scalar]
                else:
                    camera_height_crop = None
            if camera_height_crop is None:
                camera_valid = valid
                if self.random_exclude_from_camera_height and int((valid & (~random_exclude_mask)).sum()) > 10:
                    camera_valid = valid & (~random_exclude_mask)
                camera_height_m = self._camera_height_for_crop(height, camera_valid, fixed_window=fixed)
                depth[valid] = camera_height_m - height[valid]
                source_depth[source_valid] = camera_height_m - height[source_valid]
            valid = valid & (depth > EPS)
            source_valid = source_valid & np.isfinite(source_depth) & (source_depth > EPS)
            if self.random_exclude_from_target or self.random_exclude_from_prompt:
                source_valid &= ~random_exclude_mask
            source_depth[~source_valid] = 0.0
            heldout_mask = heldout_mask & valid
            random_exclude_mask = random_exclude_mask & valid
            target_valid = valid.copy()
            if self.heldout_exclude_from_target:
                target_valid &= ~heldout_mask
            if self.random_exclude_from_target:
                target_valid &= ~random_exclude_mask
            prompt_valid = target_valid.copy()
            if self.heldout_exclude_from_prompt:
                prompt_valid &= ~heldout_mask
            if self.random_exclude_from_prompt:
                prompt_valid &= ~random_exclude_mask
            depth[~valid] = 0.0
            prompt_visible, prompt_hidden = self._mask_swapped_prompt_visible_mask(prompt_valid)
            if self.heldout_as_hidden:
                prompt_hidden |= heldout_mask
                prompt_visible &= ~heldout_mask

            rgb = self._resize(rgb, cv2.INTER_LINEAR).astype(np.float32) / 255.0
            depth = self._resize(depth, cv2.INTER_NEAREST).astype(np.float32)
            source_depth = self._resize(source_depth, cv2.INTER_NEAREST).astype(np.float32)
            source_mask = self._resize(source_valid.astype(np.uint8), cv2.INTER_NEAREST).astype(np.uint8)
            depth_mask = self._resize(target_valid.astype(np.uint8), cv2.INTER_NEAREST).astype(np.uint8)
            prompt_visible = self._resize(prompt_visible.astype(np.uint8), cv2.INTER_NEAREST).astype(np.uint8)
            prompt_hidden = self._resize(prompt_hidden.astype(np.uint8), cv2.INTER_NEAREST).astype(np.uint8)
            heldout_mask = self._resize(heldout_mask.astype(np.uint8), cv2.INTER_NEAREST).astype(np.uint8)

            disparity_mask = ((depth_mask > 0) & (depth > 0.01)).astype(np.uint8)
            disparity = np.zeros_like(depth, dtype=np.float32)
            disparity[disparity_mask > 0] = 1.0 / depth[disparity_mask > 0]
            prompt_mask = ((prompt_visible > 0) & (depth_mask > 0) & (disparity_mask > 0)).astype(np.uint8)
            prompt_depth = depth.copy()
            prompt_disparity = disparity.copy()
            prompt_depth[prompt_mask == 0] = 0.0
            prompt_disparity[prompt_mask == 0] = 0.0

            sample = {
                "image": rgb,
                "depth": depth,
                "source_depth": source_depth,
                "source_mask": source_mask,
                "mask": depth_mask,
                "prompt_visible_mask": prompt_visible,
                "prompt_hidden_mask": prompt_hidden,
                "heldout_mask": heldout_mask,
                "disparity": disparity,
                "disparity_mask": disparity_mask,
                "prompt_depth": prompt_depth,
                "prompt_disparity": prompt_disparity,
                "prompt_mask": prompt_mask,
                "dataset_name": self.dataset_name,
                "image_name": f"{self.dataset_name}_{self.split}_{int(index):06d}_x{x0:05d}_y{y0:05d}",
                "image_path": f"dynamic://{x0},{y0},{x1},{y1}",
                "crop_xyxy_stage2": np.asarray([x0, y0, x1, y1], dtype=np.int32),
                "camera_height_m": np.asarray([camera_height_m], dtype=np.float32),
                "depth_preprocess_raw_invalid_pixels": np.asarray(
                    [depth_preprocess_summary["raw_invalid_pixels"]], dtype=np.int32
                ),
                "depth_preprocess_knn_fill_pixels": np.asarray(
                    [depth_preprocess_summary["knn_fill_pixels"]], dtype=np.int32
                ),
                "depth_preprocess_remaining_after_knn_pixels": np.asarray(
                    [depth_preprocess_summary["remaining_after_knn_pixels"]], dtype=np.int32
                ),
                "depth_preprocess_final_invalid_pixels": np.asarray(
                    [depth_preprocess_summary["final_invalid_pixels"]], dtype=np.int32
                ),
                "mask_swap_prompt_hidden_ratio": np.asarray(
                    [1.0 - (float(prompt_mask.sum()) / max(float(depth_mask.sum()), 1.0))],
                    dtype=np.float32,
                ),
            }
            if params is not None:
                sample["height"] = params["height"]
                sample["width"] = params["width"]

            self._load_dino_feature_cache(sample, x0, y0)
            return self.transform(sample)
        finally:
            if old_rng is not None:
                self._rng = old_rng

    def __len__(self):
        return self.num_files
