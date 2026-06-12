from __future__ import annotations

import json
import os
from pathlib import Path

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
        self.dataset_name = self.cfg.get("dataset_name", "scannet_ndf")
        self.split = self.cfg.get("split", "train")
        self.num_files = int(self.cfg.get("num_files", 0))
        self.frames_jsonl = Path(self.cfg.get("frames_jsonl"))
        self.heldout_summary_path = self.cfg.get("heldout_summary_path", "")
        self.valid_floor = float(self.cfg.get("valid_floor", 0.0))
        self.scene_ids = set(self.cfg.get("scene_ids", []) or [])
        self.max_frames_per_scene = self.cfg.get("max_frames_per_scene", None)
        self.max_frames_per_scene = None if self.max_frames_per_scene is None else int(self.max_frames_per_scene)
        self.heldout_exclude_from_prompt = bool(self.cfg.get("heldout_exclude_from_prompt", True))
        self.heldout_exclude_from_target = bool(self.cfg.get("heldout_exclude_from_target", True))
        self.mask_transfer_enabled = bool(self.cfg.get("mask_transfer_enabled", False))
        self.mask_transfer_prob = float(self.cfg.get("mask_transfer_prob", 0.5))
        self.mask_transfer_max_drop_ratio = float(self.cfg.get("mask_transfer_max_drop_ratio", 0.60))
        self.mask_transfer_min_prompt_pixels = int(self.cfg.get("mask_transfer_min_prompt_pixels", 50))
        self.consistency_enabled = bool(self.cfg.get("consistency_enabled", False))
        self.consistency_source_offsets = list(self.cfg.get("consistency_source_offsets", [1, -1, 2, -2, 4, -4]))
        self.consistency_stride = int(self.cfg.get("consistency_stride", 4))
        self.consistency_min_pixels = int(self.cfg.get("consistency_min_pixels", 16))
        self.consistency_depth_abs_tol_m = float(self.cfg.get("consistency_depth_abs_tol_m", 0.03))
        self.consistency_depth_rel_tol = float(self.cfg.get("consistency_depth_rel_tol", 0.02))
        self.consistency_missing_target_only = bool(self.cfg.get("consistency_missing_target_only", True))
        self.seed = int(self.cfg.get("seed", 20260612))
        self.rgb_width = int(self.cfg.get("rgb_width", 640))
        self.rgb_height = int(self.cfg.get("rgb_height", 480))
        self.params = None

        self.records = self._load_records()
        self.scene_records = self._build_scene_records()
        self.record_positions = {
            (rec["scene_id"], int(rec["frame_id"])): pos
            for scene_recs in self.scene_records.values()
            for pos, rec in enumerate(scene_recs)
        }
        self.heldout_masks = self._load_heldout_masks()
        self._rng = np.random.default_rng(self.seed)
        self.build_transforms()
        Log.info(
            f"{self.split} split of {self.dataset_name}: records={len(self.records)}, "
            f"num_files={self.num_files}, heldout_frames={len(self.heldout_masks)}, "
            f"mask_transfer={self.mask_transfer_enabled}."
        )

    def update_params(self, params):
        self.params = params

    def build_transforms(self):
        transforms = self.cfg.get("transforms", [])
        if len(transforms) == 0:
            self.transform = lambda x: x
            return
        compose_transforms = []
        log_str = f"{self.dataset_name} transform layers:\n"
        for idx, transform in enumerate(transforms):
            log_str += str(transform) + ("\n" if idx != len(transforms) - 1 else "")
            if isinstance(transform, dict) or isinstance(transform, DictConfig):
                transform = hydra.utils.instantiate(transform)
            compose_transforms.append(transform)
        Log.info(log_str)
        self.transform = Compose(compose_transforms)

    def _load_records(self) -> list[dict]:
        if not self.frames_jsonl.exists():
            raise FileNotFoundError(self.frames_jsonl)
        scene_counts: dict[str, int] = {}
        records = []
        with self.frames_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if self.scene_ids and rec["scene_id"] not in self.scene_ids:
                    continue
                if not rec.get("pose_ok") or not rec.get("depth_ok"):
                    continue
                if float(rec.get("valid_ratio", 0.0)) < self.valid_floor:
                    continue
                count = scene_counts.get(rec["scene_id"], 0)
                if self.max_frames_per_scene is not None and count >= self.max_frames_per_scene:
                    continue
                scene_counts[rec["scene_id"]] = count + 1
                records.append(rec)
        if not records:
            raise ValueError(f"No ScanNet records loaded from {self.frames_jsonl}")
        return records

    def _build_scene_records(self) -> dict[str, list[dict]]:
        scene_records: dict[str, list[dict]] = {}
        for rec in self.records:
            scene_records.setdefault(rec["scene_id"], []).append(rec)
        for scene_id in scene_records:
            scene_records[scene_id].sort(key=lambda item: int(item["frame_id"]))
        return scene_records

    def _load_heldout_masks(self) -> dict[tuple[str, int], list[str]]:
        if not self.heldout_summary_path:
            return {}
        path = Path(self.heldout_summary_path)
        if not path.exists():
            raise FileNotFoundError(path)
        summary = json.loads(path.read_text(encoding="utf-8"))
        workspace_root = Path("/data/data_jyz/uav/generation_workspace")

        def resolve_mask_path(mask_path: str) -> str:
            p = Path(mask_path)
            if p.is_absolute():
                return str(p)
            candidates = [
                Path.cwd() / p,
                workspace_root / p,
                path.parent / p,
            ]
            for candidate in candidates:
                if candidate.exists():
                    return str(candidate)
            return str(workspace_root / p)

        masks: dict[tuple[str, int], list[str]] = {}
        for scene in summary.get("scenes", []):
            scene_id = scene["scene_id"]
            for box in scene.get("boxes", []):
                for frame in box.get("frames", []):
                    key = (scene_id, int(frame["frame_id"]))
                    masks.setdefault(key, []).append(resolve_mask_path(frame["mask_path"]))
        return masks

    def _read_rgb(self, path: str) -> np.ndarray:
        rgb = cv2.imread(path, cv2.IMREAD_COLOR)
        if rgb is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != self.rgb_width or rgb.shape[0] != self.rgb_height:
            rgb = cv2.resize(rgb, (self.rgb_width, self.rgb_height), interpolation=cv2.INTER_AREA)
        return (rgb.astype(np.float32) / 255.0).clip(0.0, 1.0)

    def _read_depth(self, path: str) -> np.ndarray:
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2:
            raise FileNotFoundError(path)
        depth = depth.astype(np.float32) / 1000.0
        if depth.shape != (self.rgb_height, self.rgb_width):
            depth = cv2.resize(depth, (self.rgb_width, self.rgb_height), interpolation=cv2.INTER_NEAREST)
        return depth

    def _read_heldout_mask(self, rec: dict, shape: tuple[int, int]) -> np.ndarray:
        paths = self.heldout_masks.get((rec["scene_id"], int(rec["frame_id"])), [])
        if not paths:
            return np.zeros(shape, dtype=bool)
        out = np.zeros(shape, dtype=bool)
        for path in paths:
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            if mask.shape != shape:
                mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            out |= mask > 0
        return out

    def _native_invalid_mask(self, rec: dict, shape: tuple[int, int]) -> np.ndarray:
        depth = cv2.imread(rec["depth_path"], cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2:
            return np.zeros(shape, dtype=bool)
        if depth.shape != shape:
            depth = cv2.resize(depth, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        return depth <= 0

    def _apply_mask_transfer(self, prompt_valid: np.ndarray, index: int) -> tuple[np.ndarray, np.ndarray]:
        empty = np.zeros_like(prompt_valid, dtype=bool)
        if not self.mask_transfer_enabled:
            return prompt_valid, empty
        rng = np.random.default_rng(self.seed + int(index) * 1000003)
        if rng.random() >= self.mask_transfer_prob:
            return prompt_valid, empty
        donor = self.records[int(rng.integers(0, len(self.records)))]
        donor_invalid = self._native_invalid_mask(donor, prompt_valid.shape)
        if not donor_invalid.any():
            return prompt_valid, empty
        shift_y = int(rng.integers(0, prompt_valid.shape[0]))
        shift_x = int(rng.integers(0, prompt_valid.shape[1]))
        donor_invalid = np.roll(donor_invalid, shift=(shift_y, shift_x), axis=(0, 1))
        drop = donor_invalid & prompt_valid
        max_drop = int(prompt_valid.sum() * self.mask_transfer_max_drop_ratio)
        if max_drop <= 0:
            return prompt_valid, empty
        ys, xs = np.nonzero(drop)
        if ys.size > max_drop:
            keep = rng.choice(ys.size, size=max_drop, replace=False)
            limited = np.zeros_like(drop)
            limited[ys[keep], xs[keep]] = True
            drop = limited
        updated = prompt_valid & (~drop)
        if int(updated.sum()) < self.mask_transfer_min_prompt_pixels:
            return prompt_valid, empty
        return updated, drop

    def _camera_to_world(self, rec: dict) -> np.ndarray:
        pose = np.loadtxt(rec["pose_path"], dtype=np.float32)
        axis_align = np.loadtxt(rec["axis_align_matrix_path"], dtype=np.float32)
        return (axis_align @ pose).astype(np.float32)

    def _project_source_to_target(
        self,
        source_rec: dict,
        target_rec: dict,
        target_depth: np.ndarray,
        target_valid: np.ndarray,
        target_heldout: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        source_depth = self._read_depth(source_rec["depth_path"])
        source_valid = np.isfinite(source_depth) & (source_depth > EPS)
        source_heldout = self._read_heldout_mask(source_rec, source_valid.shape)
        source_valid &= ~source_heldout
        if not source_valid.any():
            return (
                np.zeros_like(target_depth, dtype=np.float32),
                np.zeros_like(target_valid, dtype=np.uint8),
            )

        stride = max(1, self.consistency_stride)
        ys, xs = np.nonzero(source_valid[::stride, ::stride])
        if ys.size == 0:
            return (
                np.zeros_like(target_depth, dtype=np.float32),
                np.zeros_like(target_valid, dtype=np.uint8),
            )
        ys = ys.astype(np.int32) * stride
        xs = xs.astype(np.int32) * stride
        z = source_depth[ys, xs].astype(np.float32)

        source_k = np.loadtxt(source_rec["depth_intrinsic_path"], dtype=np.float32)
        target_k = np.loadtxt(target_rec["depth_intrinsic_path"], dtype=np.float32)
        source_pose = self._camera_to_world(source_rec)
        target_pose_inv = np.linalg.inv(self._camera_to_world(target_rec)).astype(np.float32)

        x_cam = (xs.astype(np.float32) - source_k[0, 2]) * z / source_k[0, 0]
        y_cam = (ys.astype(np.float32) - source_k[1, 2]) * z / source_k[1, 1]
        cam = np.stack([x_cam, y_cam, z, np.ones_like(z)], axis=0)
        world = source_pose @ cam
        target_cam = target_pose_inv @ world
        target_z = target_cam[2]
        in_front = np.isfinite(target_z) & (target_z > EPS)
        if not in_front.any():
            return (
                np.zeros_like(target_depth, dtype=np.float32),
                np.zeros_like(target_valid, dtype=np.uint8),
            )

        target_x = target_cam[0, in_front]
        target_y = target_cam[1, in_front]
        target_z = target_z[in_front]
        u = np.rint(target_k[0, 0] * target_x / target_z + target_k[0, 2]).astype(np.int32)
        v = np.rint(target_k[1, 1] * target_y / target_z + target_k[1, 2]).astype(np.int32)
        h, w = target_depth.shape
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not inside.any():
            return (
                np.zeros_like(target_depth, dtype=np.float32),
                np.zeros_like(target_valid, dtype=np.uint8),
            )

        u = u[inside]
        v = v[inside]
        target_z = target_z[inside]
        flat = (v * w + u).astype(np.int64)
        zbuf = np.full(h * w, np.inf, dtype=np.float32)
        np.minimum.at(zbuf, flat, target_z.astype(np.float32))
        nearest = np.abs(target_z - zbuf[flat]) <= 1e-4
        if not nearest.any():
            return (
                np.zeros_like(target_depth, dtype=np.float32),
                np.zeros_like(target_valid, dtype=np.uint8),
            )

        u = u[nearest]
        v = v[nearest]
        target_z = target_z[nearest]
        target_obs = target_depth[v, u]
        target_obs_valid = np.isfinite(target_obs) & (target_obs > EPS)
        visible = ~target_obs_valid
        tol = self.consistency_depth_abs_tol_m + self.consistency_depth_rel_tol * np.maximum(target_obs, EPS)
        visible |= target_obs_valid & (np.abs(target_z - target_obs) <= tol)
        visible &= ~target_heldout[v, u]
        if self.consistency_missing_target_only:
            visible &= ~target_valid[v, u]
        if not visible.any():
            return (
                np.zeros_like(target_depth, dtype=np.float32),
                np.zeros_like(target_valid, dtype=np.uint8),
            )

        out_depth = np.zeros_like(target_depth, dtype=np.float32)
        out_mask = np.zeros_like(target_valid, dtype=np.uint8)
        out_depth[v[visible], u[visible]] = target_z[visible].astype(np.float32)
        out_mask[v[visible], u[visible]] = 1
        return out_depth, out_mask

    def _make_consistency_target(
        self,
        rec: dict,
        depth: np.ndarray,
        target_valid: np.ndarray,
        heldout: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.consistency_enabled:
            return (
                np.zeros_like(depth, dtype=np.float32),
                np.zeros_like(target_valid, dtype=np.uint8),
            )
        scene_recs = self.scene_records.get(rec["scene_id"], [])
        pos = self.record_positions.get((rec["scene_id"], int(rec["frame_id"])), None)
        if pos is None or len(scene_recs) <= 1:
            return (
                np.zeros_like(depth, dtype=np.float32),
                np.zeros_like(target_valid, dtype=np.uint8),
            )
        for offset in self.consistency_source_offsets:
            source_pos = pos + int(offset)
            if source_pos < 0 or source_pos >= len(scene_recs):
                continue
            source_rec = scene_recs[source_pos]
            pseudo_depth, pseudo_mask = self._project_source_to_target(source_rec, rec, depth, target_valid, heldout)
            if int(pseudo_mask.sum()) >= self.consistency_min_pixels:
                pseudo_disparity = np.zeros_like(pseudo_depth, dtype=np.float32)
                pseudo_disparity[pseudo_mask > 0] = 1.0 / np.maximum(pseudo_depth[pseudo_mask > 0], EPS)
                return pseudo_disparity, pseudo_mask
        return (
            np.zeros_like(depth, dtype=np.float32),
            np.zeros_like(target_valid, dtype=np.uint8),
        )

    def __getitem__(self, index):
        rec = self.records[int(index) % len(self.records)]
        rgb = self._read_rgb(rec["color_path"])
        depth = self._read_depth(rec["depth_path"])
        valid = np.isfinite(depth) & (depth > EPS)
        heldout = self._read_heldout_mask(rec, valid.shape) & valid

        target_valid = valid.copy()
        if self.heldout_exclude_from_target:
            target_valid &= ~heldout
        prompt_valid = valid.copy()
        if self.heldout_exclude_from_prompt:
            prompt_valid &= ~heldout

        prompt_valid, transferred_hidden = self._apply_mask_transfer(prompt_valid, int(index))
        prompt_hidden = (valid & (~prompt_valid)).astype(np.uint8)

        clean_depth = depth.copy()
        clean_depth[~valid] = 0.0
        disparity = np.zeros_like(clean_depth, dtype=np.float32)
        disparity_mask = ((target_valid > 0) & (clean_depth > 0.01)).astype(np.uint8)
        disparity[disparity_mask > 0] = 1.0 / clean_depth[disparity_mask > 0]

        prompt_mask = ((prompt_valid > 0) & (clean_depth > 0.01)).astype(np.uint8)
        prompt_depth = clean_depth.copy()
        prompt_depth[prompt_mask == 0] = 0.0
        prompt_disparity = np.zeros_like(clean_depth, dtype=np.float32)
        prompt_disparity[prompt_mask > 0] = 1.0 / clean_depth[prompt_mask > 0]
        consistency_disparity, consistency_mask = self._make_consistency_target(
            rec,
            clean_depth,
            target_valid,
            heldout,
        )

        sample = {
            "image": rgb,
            "depth": clean_depth,
            "source_depth": clean_depth.copy(),
            "source_mask": valid.astype(np.uint8),
            "mask": target_valid.astype(np.uint8),
            "heldout_mask": heldout.astype(np.uint8),
            "mask_transfer_hidden_mask": transferred_hidden.astype(np.uint8),
            "disparity": disparity,
            "disparity_mask": disparity_mask,
            "prompt_depth": prompt_depth,
            "prompt_disparity": prompt_disparity,
            "prompt_mask": prompt_mask,
            "scannet_consistency_disparity": consistency_disparity,
            "scannet_consistency_mask": consistency_mask,
            "dataset_name": self.dataset_name,
            "scene_id": rec["scene_id"],
            "frame_id": np.asarray([int(rec["frame_id"])], dtype=np.int32),
            "image_name": f"{self.dataset_name}_{self.split}_{rec['scene_id']}_{int(rec['frame_id']):06d}",
            "image_path": rec["color_path"],
            "depth_path": rec["depth_path"],
            "pose_path": rec["pose_path"],
            "intrinsics": np.loadtxt(rec["depth_intrinsic_path"], dtype=np.float32),
            "axis_align_matrix": np.loadtxt(rec["axis_align_matrix_path"], dtype=np.float32),
            "heldout_pixel_count": np.asarray([int(heldout.sum())], dtype=np.int32),
            "mask_transfer_pixel_count": np.asarray([int(transferred_hidden.sum())], dtype=np.int32),
            "scannet_consistency_pixel_count": np.asarray([int(consistency_mask.sum())], dtype=np.int32),
        }
        if self.params is not None:
            sample["height"] = self.params["height"]
            sample["width"] = self.params["width"]
        return self.transform(sample)

    def __len__(self):
        return self.num_files if self.num_files > 0 else len(self.records)
