#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import laspy
import moderngl
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
PLAN_JSON = ROOT / "outputs/birmingham/stage3/develop/20260602_birmingham_land_tiles_1024_fourview_develop_only_v1/plan.json"
LAS_TILES_DIR = ROOT / "outputs/birmingham/stage3/11_birmingham_overlay_tiled_las_v1/benchmark_fullres/tiles"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_birmingham_opengl_render_service_develop_only_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Develop-only Birmingham point-cloud OpenGL render service. "
            "Preload the scene once, keep a persistent EGL context, and render by HTTP camera requests. "
            "This branch is temporary and must not become the default pipeline."
        )
    )
    parser.add_argument("--plan-json", type=Path, default=PLAN_JSON)
    parser.add_argument("--las-tiles-dir", type=Path, default=LAS_TILES_DIR)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18890)
    parser.add_argument("--backend", default="egl")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--preload-mode", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--default-image-width", type=int, default=2048)
    parser.add_argument("--default-image-height", type=int, default=1536)
    parser.add_argument("--default-fov-deg", type=float, default=60.0)
    parser.add_argument("--default-znear", type=float, default=1.0)
    parser.add_argument("--default-zfar", type=float, default=10000.0)
    parser.add_argument("--default-point-size-px", type=float, default=1.0)
    parser.add_argument("--default-background-rgb", type=int, nargs=3, default=[0, 0, 0])
    parser.add_argument("--expand-frustum-m", type=float, default=32.0)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_unit(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm <= 1.0e-8:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return (v / norm).astype(np.float32)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = safe_unit(target - eye)
    right = safe_unit(np.cross(forward, up))
    true_up = np.cross(right, forward).astype(np.float32)
    view = np.eye(4, dtype=np.float32)
    view[0, :3] = right
    view[1, :3] = true_up
    view[2, :3] = -forward
    view[0, 3] = -float(np.dot(right, eye))
    view[1, 3] = -float(np.dot(true_up, eye))
    view[2, 3] = float(np.dot(forward, eye))
    return view


def perspective(fov_deg: float, aspect: float, znear: float, zfar: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(float(fov_deg)) * 0.5)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = (zfar + znear) / (znear - zfar)
    proj[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
    proj[3, 2] = -1.0
    return proj


def extract_frustum_planes(matrix: np.ndarray) -> np.ndarray:
    planes = np.stack(
        [
            matrix[3] + matrix[0],
            matrix[3] - matrix[0],
            matrix[3] + matrix[1],
            matrix[3] - matrix[1],
            matrix[3] + matrix[2],
            matrix[3] - matrix[2],
        ],
        axis=0,
    ).astype(np.float32)
    norms = np.linalg.norm(planes[:, :3], axis=1, keepdims=True)
    planes /= np.clip(norms, 1.0e-8, None)
    return planes


def aabb_intersects_frustum(planes: np.ndarray, bbox_min: np.ndarray, bbox_max: np.ndarray) -> bool:
    for plane in planes:
        p = np.where(plane[:3] >= 0.0, bbox_max, bbox_min)
        if float(np.dot(plane[:3], p) + plane[3]) < 0.0:
            return False
    return True


def linearize_depth(depth_buffer: np.ndarray, znear: float, zfar: float) -> np.ndarray:
    z_ndc = depth_buffer * 2.0 - 1.0
    denom = zfar + znear - z_ndc * (zfar - znear)
    return (2.0 * znear * zfar / np.clip(denom, 1.0e-6, None)).astype(np.float32)


def encode_depth_u8(depth_m: np.ndarray, mask: np.ndarray, znear: float, zfar: float) -> np.ndarray:
    out = np.zeros(depth_m.shape, dtype=np.uint8)
    valid = mask > 0
    if not np.any(valid):
        return out
    clipped = np.clip(depth_m[valid], znear, zfar)
    norm = 1.0 - ((clipped - znear) / max(zfar - znear, 1.0e-6))
    out[valid] = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def to_array3(name: str, value: Any, default: list[float] | tuple[float, float, float] | None = None) -> np.ndarray:
    if value is None:
        if default is None:
            raise ValueError(f"Missing required field: {name}")
        value = default
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"Field {name} must be a length-3 array")
    return np.asarray([float(v) for v in value], dtype=np.float32)


def now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@dataclass(frozen=True)
class LasTileMeta:
    key: str
    row: int
    col: int
    path: Path
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    point_count: int


class GpuTile:
    def __init__(self, renderer: "PointRenderer", points_xyz: np.ndarray, colors_u8: np.ndarray) -> None:
        self.pos_vbo = renderer.ctx.buffer(np.asarray(points_xyz, dtype=np.float32).tobytes())
        self.color_vbo = renderer.ctx.buffer(np.asarray(colors_u8, dtype=np.uint8).tobytes())
        self.vao = renderer.ctx.vertex_array(
            renderer.prog,
            [
                (self.pos_vbo, "3f", "in_position"),
                (self.color_vbo, "3u1", "in_color_u8"),
            ],
        )
        self.point_count = int(points_xyz.shape[0])
        self.bytes_used = self.pos_vbo.size + self.color_vbo.size

    def release(self) -> None:
        self.vao.release()
        self.pos_vbo.release()
        self.color_vbo.release()


class PointRenderer:
    def __init__(self, *, width: int, height: int, backend: str, gpu: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.backend = backend
        self.gpu = int(gpu)
        self.ctx = moderngl.create_context(standalone=True, backend=backend, gpu=gpu)
        self.ctx.enable_only(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        self.prog = self.ctx.program(
            vertex_shader="""
                #version 330
                uniform mat4 u_mvp;
                uniform float u_point_size;
                in vec3 in_position;
                in uvec3 in_color_u8;
                out vec3 v_color;
                void main() {
                    gl_Position = u_mvp * vec4(in_position, 1.0);
                    gl_PointSize = u_point_size;
                    v_color = vec3(in_color_u8) / 255.0;
                }
            """,
            fragment_shader="""
                #version 330
                in vec3 v_color;
                out vec4 fragColor;
                void main() {
                    fragColor = vec4(v_color, 1.0);
                }
            """,
        )
        self.current_size: tuple[int, int] | None = None
        self.color_tex: moderngl.Texture | None = None
        self.depth_tex: moderngl.Texture | None = None
        self.fbo: moderngl.Framebuffer | None = None
        self.ensure_framebuffer(width, height)

    def ensure_framebuffer(self, width: int, height: int) -> None:
        width = int(width)
        height = int(height)
        if self.current_size == (width, height):
            return
        if self.fbo is not None:
            self.fbo.release()
        if self.color_tex is not None:
            self.color_tex.release()
        if self.depth_tex is not None:
            self.depth_tex.release()
        self.color_tex = self.ctx.texture((width, height), components=4, dtype="f1")
        self.depth_tex = self.ctx.depth_texture((width, height))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.color_tex], depth_attachment=self.depth_tex)
        self.fbo.use()
        self.width = width
        self.height = height
        self.current_size = (width, height)

    def info(self) -> dict:
        return {
            "gl_vendor": self.ctx.info.get("GL_VENDOR"),
            "gl_renderer": self.ctx.info.get("GL_RENDERER"),
            "gl_version": self.ctx.info.get("GL_VERSION"),
            "backend": self.backend,
            "gpu": self.gpu,
        }

    def render_gpu_tiles(
        self,
        *,
        tiles: list[GpuTile],
        mvp: np.ndarray,
        point_size_px: float,
        width: int,
        height: int,
        znear: float,
        zfar: float,
        background_rgb: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.ensure_framebuffer(width, height)
        assert self.fbo is not None
        assert self.depth_tex is not None
        bg = tuple(float(v) / 255.0 for v in background_rgb)
        self.fbo.clear(*bg, 1.0, depth=1.0)
        self.prog["u_mvp"].write(np.asarray(mvp.T, dtype=np.float32).tobytes())
        self.prog["u_point_size"].value = float(point_size_px)
        for tile in tiles:
            tile.vao.render(mode=moderngl.POINTS)
        color = np.frombuffer(self.fbo.read(components=3, alignment=1), dtype=np.uint8).reshape(height, width, 3)
        depth_raw = np.frombuffer(self.depth_tex.read(), dtype=np.float32).reshape(height, width)
        color = np.flipud(color)
        depth_raw = np.flipud(depth_raw)
        mask = (depth_raw < 0.999999).astype(np.uint8) * 255
        depth_m = np.zeros((height, width), dtype=np.float32)
        if np.any(mask):
            depth_m[mask > 0] = linearize_depth(depth_raw[mask > 0], znear, zfar)
        return color, depth_m, mask

    def render_cpu_union(
        self,
        *,
        points_xyz: np.ndarray,
        colors_u8: np.ndarray,
        mvp: np.ndarray,
        point_size_px: float,
        width: int,
        height: int,
        znear: float,
        zfar: float,
        background_rgb: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tile = GpuTile(self, points_xyz, colors_u8)
        try:
            return self.render_gpu_tiles(
                tiles=[tile],
                mvp=mvp,
                point_size_px=point_size_px,
                width=width,
                height=height,
                znear=znear,
                zfar=zfar,
                background_rgb=background_rgb,
            )
        finally:
            tile.release()

    def release(self) -> None:
        if self.fbo is not None:
            self.fbo.release()
        if self.color_tex is not None:
            self.color_tex.release()
        if self.depth_tex is not None:
            self.depth_tex.release()
        self.prog.release()
        self.ctx.release()


class SceneService:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.plan = load_json(args.plan_json)
        if not self.plan.get("develop_only", False):
            raise ValueError(f"Plan must be develop_only: {args.plan_json}")
        self.plan_by_tile = {tile["tile_tag"]: tile for tile in self.plan["tiles"]}
        self.renderer = PointRenderer(
            width=int(args.default_image_width),
            height=int(args.default_image_height),
            backend=args.backend,
            gpu=int(args.gpu),
        )
        self.tile_metas = self._parse_tile_metas(args.las_tiles_dir, float(args.expand_frustum_m))
        self.preload_summary = self._preload_tiles(args.preload_mode)

    def _parse_tile_metas(self, tiles_dir: Path, expand_frustum_m: float) -> dict[str, LasTileMeta]:
        metas: dict[str, LasTileMeta] = {}
        for path in sorted(tiles_dir.glob("tile_r*_c*.las")):
            parts = path.stem.split("_")
            row = int(parts[1][1:])
            col = int(parts[2][1:])
            with laspy.open(path) as src:
                header = src.header
                bbox_min = np.asarray(header.mins, dtype=np.float32) - float(expand_frustum_m)
                bbox_max = np.asarray(header.maxs, dtype=np.float32) + float(expand_frustum_m)
                metas[path.stem] = LasTileMeta(
                    key=path.stem,
                    row=row,
                    col=col,
                    path=path,
                    bbox_min=bbox_min,
                    bbox_max=bbox_max,
                    point_count=int(header.point_count),
                )
        if not metas:
            raise FileNotFoundError(f"No LAS tiles found in {tiles_dir}")
        return metas

    def _read_las_arrays(self, meta: LasTileMeta) -> tuple[np.ndarray, np.ndarray]:
        las = laspy.read(meta.path)
        points = np.stack(
            [
                np.asarray(las.x, dtype=np.float32),
                np.asarray(las.y, dtype=np.float32),
                np.asarray(las.z, dtype=np.float32),
            ],
            axis=1,
        )
        colors = np.stack(
            [
                np.asarray(las.red, dtype=np.uint16) // 257,
                np.asarray(las.green, dtype=np.uint16) // 257,
                np.asarray(las.blue, dtype=np.uint16) // 257,
            ],
            axis=1,
        ).astype(np.uint8, copy=False)
        return points, colors

    def _preload_tiles(self, preload_mode: str) -> dict:
        started = time.perf_counter()
        self.preload_mode = preload_mode
        self.cpu_tiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.gpu_tiles: dict[str, GpuTile] = {}
        total_points = 0
        gpu_bytes = 0
        for meta in sorted(self.tile_metas.values(), key=lambda item: (item.row, item.col)):
            points, colors = self._read_las_arrays(meta)
            total_points += int(points.shape[0])
            if preload_mode == "gpu":
                gpu_tile = GpuTile(self.renderer, points, colors)
                self.gpu_tiles[meta.key] = gpu_tile
                gpu_bytes += gpu_tile.bytes_used
            else:
                self.cpu_tiles[meta.key] = (points, colors)
        return {
            "preload_mode": preload_mode,
            "tile_count": len(self.tile_metas),
            "points_total": total_points,
            "gpu_bytes": gpu_bytes,
            "startup_ms": (time.perf_counter() - started) * 1000.0,
        }

    def renderer_info(self) -> dict:
        info = self.renderer.info()
        info.update(self.preload_summary)
        return info

    def _build_camera_from_payload(self, payload: dict[str, Any]) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
        preset = payload.get("preset")
        if preset is not None:
            if not isinstance(preset, dict):
                raise ValueError("preset must be an object")
            tile_tag = str(preset["tile_tag"])
            view_tag = str(preset["view_tag"])
            tile = self.plan_by_tile.get(tile_tag)
            if tile is None:
                raise ValueError(f"Unknown tile_tag: {tile_tag}")
            matches = [view for view in tile["views"] if view["tag"] == view_tag]
            if not matches:
                raise ValueError(f"Unknown view_tag {view_tag} for tile {tile_tag}")
            view = matches[0]
            eye = np.asarray(view["eye_xyz"], dtype=np.float32)
            target = np.asarray(view["target_xyz"], dtype=np.float32)
            up = np.asarray(view["up_xyz"], dtype=np.float32)
            return f"{tile_tag}_{view_tag}", eye, target, up

        tag = str(payload.get("tag", now_tag()))
        eye = to_array3("eye_xyz", payload.get("eye_xyz"))
        target = to_array3("target_xyz", payload.get("target_xyz"))
        up = to_array3("up_xyz", payload.get("up_xyz"), default=[0.0, 0.0, 1.0])
        return tag, eye, target, up

    def _select_keys(self, planes: np.ndarray) -> list[str]:
        picked = [meta.key for meta in self.tile_metas.values() if aabb_intersects_frustum(planes, meta.bbox_min, meta.bbox_max)]
        picked.sort()
        if not picked:
            raise RuntimeError("No LAS tiles intersect the requested camera frustum")
        return picked

    def _render_one(self, payload: dict[str, Any]) -> dict[str, Any]:
        tag, eye, target, up = self._build_camera_from_payload(payload)
        width = int(payload.get("image_width", self.args.default_image_width))
        height = int(payload.get("image_height", self.args.default_image_height))
        fov_deg = float(payload.get("fov_deg", self.args.default_fov_deg))
        znear = float(payload.get("znear", self.args.default_znear))
        zfar = float(payload.get("zfar", self.args.default_zfar))
        point_size_px = float(payload.get("point_size_px", self.args.default_point_size_px))
        background_rgb = tuple(int(v) for v in payload.get("background_rgb", self.args.default_background_rgb))

        view = look_at(eye, target, up)
        proj = perspective(fov_deg, width / float(height), znear, zfar)
        mvp = proj @ view
        planes = extract_frustum_planes(mvp)

        t_select0 = time.perf_counter()
        keys = self._select_keys(planes)
        t_select1 = time.perf_counter()

        t_render0 = time.perf_counter()
        if self.preload_mode == "gpu":
            tiles = [self.gpu_tiles[key] for key in keys]
            rgb, depth_m, mask = self.renderer.render_gpu_tiles(
                tiles=tiles,
                mvp=mvp,
                point_size_px=point_size_px,
                width=width,
                height=height,
                znear=znear,
                zfar=zfar,
                background_rgb=background_rgb,
            )
            candidate_points = int(sum(tile.point_count for tile in tiles))
        else:
            points = np.concatenate([self.cpu_tiles[key][0] for key in keys], axis=0)
            colors = np.concatenate([self.cpu_tiles[key][1] for key in keys], axis=0)
            candidate_points = int(points.shape[0])
            rgb, depth_m, mask = self.renderer.render_cpu_union(
                points_xyz=points,
                colors_u8=colors,
                mvp=mvp,
                point_size_px=point_size_px,
                width=width,
                height=height,
                znear=znear,
                zfar=zfar,
                background_rgb=background_rgb,
            )
        t_render1 = time.perf_counter()

        render_dir = self.args.outdir / "requests" / tag
        render_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = render_dir / "rgb.png"
        mask_path = render_dir / "mask.png"
        depth_png_path = render_dir / "depth.png"
        depth_npy_path = render_dir / "depth.npy"
        meta_path = render_dir / "meta.json"
        Image.fromarray(rgb).save(rgb_path)
        Image.fromarray(mask).save(mask_path)
        Image.fromarray(encode_depth_u8(depth_m, mask, znear, zfar)).save(depth_png_path)
        np.save(depth_npy_path, depth_m)

        summary = {
            "tag": tag,
            "camera": {
                "eye_xyz": eye.tolist(),
                "target_xyz": target.tolist(),
                "up_xyz": up.tolist(),
                "fov_deg": fov_deg,
                "znear": znear,
                "zfar": zfar,
                "pitch_semantics": "degrees_down_from_horizontal",
            },
            "image": {
                "width": width,
                "height": height,
                "point_size_px": point_size_px,
                "background_rgb": list(background_rgb),
            },
            "candidate_tile_count": len(keys),
            "candidate_tile_keys": keys,
            "candidate_points": candidate_points,
            "written_pixels": int((mask > 0).sum()),
            "timing_ms": {
                "select": (t_select1 - t_select0) * 1000.0,
                "render_total": (t_render1 - t_render0) * 1000.0,
            },
            "outputs": {
                "rgb_png": str(rgb_path),
                "mask_png": str(mask_path),
                "depth_png": str(depth_png_path),
                "depth_npy": str(depth_npy_path),
            },
            "renderer": self.renderer_info(),
        }
        meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["outputs"]["meta_json"] = str(meta_path)
        return summary

    def render(self, payload: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        summary = self._render_one(payload)
        summary["timing_ms"]["request_total"] = (time.perf_counter() - started) * 1000.0
        return summary


def create_app(service: SceneService) -> Flask:
    app = Flask(__name__)

    @app.get("/healthz")
    def healthz():
        return jsonify(
            {
                "ok": True,
                "role": "birmingham_opengl_render_service_develop_only",
                "develop_only": True,
                "do_not_use_as_default": True,
                "camera_semantics": {
                    "pitch_definition": "degrees_down_from_horizontal",
                    "preset_plan_value_deg": 60.0,
                },
                "renderer": service.renderer_info(),
                "plan_counts": self_counts(service.plan),
            }
        )

    @app.post("/render")
    def render_one():
        payload = request.get_json(force=True, silent=False)
        try:
            summary = service.render(payload or {})
            return jsonify({"ok": True, "result": summary})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.get("/plan/tile/<tile_tag>")
    def get_tile(tile_tag: str):
        tile = service.plan_by_tile.get(tile_tag)
        if tile is None:
            return jsonify({"ok": False, "error": f"Unknown tile_tag: {tile_tag}"}), 404
        return jsonify({"ok": True, "tile": tile})

    return app


def self_counts(plan: dict) -> dict:
    counts = dict(plan.get("counts", {}))
    counts["tile_plan_semantics"] = "60deg_down_from_horizontal"
    return counts


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    service = SceneService(args)
    app = create_app(service)
    startup = {
        "role": "birmingham_opengl_render_service_develop_only",
        "develop_only": True,
        "do_not_use_as_default": True,
        "startup_utc": now_tag(),
        "renderer": service.renderer_info(),
        "plan_counts": self_counts(service.plan),
        "service": {
            "host": args.host,
            "port": args.port,
            "preload_mode": args.preload_mode,
        },
    }
    (args.outdir / "startup.json").write_text(json.dumps(startup, indent=2), encoding="utf-8")
    print(json.dumps(startup, indent=2))
    app.run(host=args.host, port=args.port, threaded=False, debug=False)


if __name__ == "__main__":
    main()
