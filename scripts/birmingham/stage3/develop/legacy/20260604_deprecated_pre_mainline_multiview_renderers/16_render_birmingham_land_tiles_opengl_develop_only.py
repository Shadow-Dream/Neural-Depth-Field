#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import laspy
import moderngl
import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
PLAN_JSON = ROOT / "outputs/birmingham/stage3/develop/20260602_birmingham_land_tiles_1024_fourview_develop_only_v1/plan.json"
LAS_TILES_DIR = ROOT / "outputs/birmingham/stage3/11_birmingham_overlay_tiled_las_v1/benchmark_fullres/tiles"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_birmingham_land_tiles_1024_fourview_opengl_develop_only_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Develop-only OpenGL renderer for Birmingham 1024x1024 land tiles. "
            "This is a temporary branch experiment and must not become the default pipeline."
        )
    )
    parser.add_argument("--plan-json", type=Path, default=PLAN_JSON)
    parser.add_argument("--las-tiles-dir", type=Path, default=LAS_TILES_DIR)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--image-width", type=int, default=2048)
    parser.add_argument("--image-height", type=int, default=1536)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--znear", type=float, default=1.0)
    parser.add_argument("--zfar", type=float, default=10000.0)
    parser.add_argument("--point-size-px", type=float, default=1.0)
    parser.add_argument("--backend", default="egl")
    parser.add_argument("--background-rgb", type=int, nargs=3, default=[0, 0, 0])
    parser.add_argument("--tile-tags", nargs="+")
    parser.add_argument("--view-tags", nargs="+")
    parser.add_argument("--max-tiles", type=int)
    parser.add_argument("--tile-cache-gb", type=float, default=6.0)
    parser.add_argument("--expand-frustum-m", type=float, default=32.0)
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


@dataclass(frozen=True)
class LasTileMeta:
    key: str
    row: int
    col: int
    path: Path
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    point_count: int


class LasTileCache:
    def __init__(self, metas: dict[str, LasTileMeta], max_bytes: int) -> None:
        self._metas = metas
        self._max_bytes = max_bytes
        self._cache: OrderedDict[str, tuple[np.ndarray, np.ndarray, int]] = OrderedDict()
        self._bytes = 0

    def _load_one(self, key: str) -> tuple[np.ndarray, np.ndarray, int]:
        las = laspy.read(self._metas[key].path)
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
                np.asarray(las.red, dtype=np.uint16),
                np.asarray(las.green, dtype=np.uint16),
                np.asarray(las.blue, dtype=np.uint16),
            ],
            axis=1,
        )
        bytes_used = points.nbytes + colors.nbytes
        return points, colors, bytes_used

    def get(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached[0], cached[1]

        points, colors, bytes_used = self._load_one(key)
        while self._cache and self._bytes + bytes_used > self._max_bytes:
            _, (_, _, evict_bytes) = self._cache.popitem(last=False)
            self._bytes -= evict_bytes
        self._cache[key] = (points, colors, bytes_used)
        self._bytes += bytes_used
        return points, colors


class PointRenderer:
    def __init__(
        self,
        *,
        width: int,
        height: int,
        backend: str,
        point_size_px: float,
        background_rgb: tuple[int, int, int],
    ) -> None:
        self.width = width
        self.height = height
        self.point_size_px = float(point_size_px)
        self.background = tuple(float(v) / 255.0 for v in background_rgb)
        self.ctx = moderngl.create_context(standalone=True, backend=backend)
        self.ctx.enable_only(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        self.prog = self.ctx.program(
            vertex_shader="""
                #version 330
                uniform mat4 u_mvp;
                uniform float u_point_size;
                in vec3 in_position;
                in vec3 in_color;
                out vec3 v_color;
                void main() {
                    gl_Position = u_mvp * vec4(in_position, 1.0);
                    gl_PointSize = u_point_size;
                    v_color = in_color;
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
        self.color_tex = self.ctx.texture((width, height), components=4, dtype="f1")
        self.depth_tex = self.ctx.depth_texture((width, height))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.color_tex], depth_attachment=self.depth_tex)
        self.fbo.use()

    def upload(self, points_xyz: np.ndarray, colors_rgb01: np.ndarray) -> tuple[moderngl.Buffer, moderngl.Buffer, moderngl.VertexArray]:
        pos_vbo = self.ctx.buffer(np.asarray(points_xyz, dtype=np.float32).tobytes())
        color_vbo = self.ctx.buffer(np.asarray(colors_rgb01, dtype=np.float32).tobytes())
        vao = self.ctx.vertex_array(
            self.prog,
            [
                (pos_vbo, "3f", "in_position"),
                (color_vbo, "3f", "in_color"),
            ],
        )
        return pos_vbo, color_vbo, vao

    def info(self) -> dict:
        return {
            "gl_vendor": self.ctx.info.get("GL_VENDOR"),
            "gl_renderer": self.ctx.info.get("GL_RENDERER"),
            "gl_version": self.ctx.info.get("GL_VERSION"),
        }

    def render_uploaded(
        self,
        *,
        vao: moderngl.VertexArray,
        mvp: np.ndarray,
        znear: float,
        zfar: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.fbo.clear(*self.background, 1.0, depth=1.0)
        self.prog["u_mvp"].write(np.asarray(mvp.T, dtype=np.float32).tobytes())
        self.prog["u_point_size"].value = self.point_size_px
        vao.render(mode=moderngl.POINTS)

        color = np.frombuffer(self.fbo.read(components=3, alignment=1), dtype=np.uint8).reshape(self.height, self.width, 3)
        depth_raw = np.frombuffer(self.depth_tex.read(), dtype=np.float32).reshape(self.height, self.width)
        color = np.flipud(color)
        depth_raw = np.flipud(depth_raw)
        mask = (depth_raw < 0.999999).astype(np.uint8) * 255
        linear_depth = np.zeros((self.height, self.width), dtype=np.float32)
        if np.any(mask):
            linear_depth[mask > 0] = linearize_depth(depth_raw[mask > 0], znear, zfar)
        return color, linear_depth, mask

    def release(self) -> None:
        self.fbo.release()
        self.color_tex.release()
        self.depth_tex.release()
        self.prog.release()
        self.ctx.release()


def encode_depth_u8(depth_m: np.ndarray, mask: np.ndarray, znear: float, zfar: float) -> np.ndarray:
    out = np.zeros(depth_m.shape, dtype=np.uint8)
    valid = mask > 0
    if not np.any(valid):
        return out
    clipped = np.clip(depth_m[valid], znear, zfar)
    norm = 1.0 - ((clipped - znear) / max(zfar - znear, 1.0e-6))
    out[valid] = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def parse_las_metas(tiles_dir: Path, expand_frustum_m: float) -> dict[str, LasTileMeta]:
    metas: dict[str, LasTileMeta] = {}
    for path in sorted(tiles_dir.glob("tile_r*_c*.las")):
        stem = path.stem
        row_str = stem.split("_")[1][1:]
        col_str = stem.split("_")[2][1:]
        row = int(row_str)
        col = int(col_str)
        with laspy.open(path) as src:
            header = src.header
            bbox_min = np.asarray(header.mins, dtype=np.float32) - float(expand_frustum_m)
            bbox_max = np.asarray(header.maxs, dtype=np.float32) + float(expand_frustum_m)
            metas[stem] = LasTileMeta(
                key=stem,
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


def iter_selected_tiles(plan: dict, tile_tags: set[str] | None, view_tags: set[str] | None, max_tiles: int | None) -> Iterable[dict]:
    emitted = 0
    for tile in plan["tiles"]:
        if tile_tags is not None and tile["tile_tag"] not in tile_tags:
            continue
        views = tile["views"]
        if view_tags is not None:
            views = [view for view in views if view["tag"] in view_tags]
            if not views:
                continue
            tile = dict(tile)
            tile["views"] = views
        yield tile
        emitted += 1
        if max_tiles is not None and emitted >= max_tiles:
            break


def choose_candidate_tiles(planes: np.ndarray, metas: dict[str, LasTileMeta]) -> list[LasTileMeta]:
    picked = [meta for meta in metas.values() if aabb_intersects_frustum(planes, meta.bbox_min, meta.bbox_max)]
    picked.sort(key=lambda meta: (meta.row, meta.col))
    return picked


def build_view_matrices(view: dict, image_width: int, image_height: int, fov_deg: float, znear: float, zfar: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eye = np.asarray(view["eye_xyz"], dtype=np.float32)
    target = np.asarray(view["target_xyz"], dtype=np.float32)
    up = np.asarray(view["up_xyz"], dtype=np.float32)
    view_m = look_at(eye, target, up)
    proj_m = perspective(fov_deg, image_width / float(image_height), znear, zfar)
    mvp = proj_m @ view_m
    return eye, view_m, mvp


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    plan = load_json(args.plan_json)
    if not plan.get("develop_only", False):
        raise ValueError(f"Plan must be develop_only: {args.plan_json}")

    metas = parse_las_metas(args.las_tiles_dir, expand_frustum_m=float(args.expand_frustum_m))
    cache = LasTileCache(metas, max_bytes=int(args.tile_cache_gb * (1024**3)))
    renderer = PointRenderer(
        width=int(args.image_width),
        height=int(args.image_height),
        backend=args.backend,
        point_size_px=float(args.point_size_px),
        background_rgb=tuple(int(v) for v in args.background_rgb),
    )
    renderer_info = renderer.info()

    tile_tags = set(args.tile_tags) if args.tile_tags else None
    view_tags = set(args.view_tags) if args.view_tags else None
    selected_tiles = list(iter_selected_tiles(plan, tile_tags, view_tags, args.max_tiles))

    started = time.perf_counter()
    render_rows: list[dict] = []
    renders_out = args.outdir / "renders"
    renders_out.mkdir(parents=True, exist_ok=True)

    try:
        for tile in selected_tiles:
            tile_dir = renders_out / tile["tile_tag"]
            tile_dir.mkdir(parents=True, exist_ok=True)

            view_records: list[tuple[dict, np.ndarray, list[LasTileMeta], float]] = []
            union_keys: set[str] = set()
            for view in tile["views"]:
                _, _, mvp = build_view_matrices(
                    view,
                    int(args.image_width),
                    int(args.image_height),
                    float(args.fov_deg),
                    float(args.znear),
                    float(args.zfar),
                )
                planes = extract_frustum_planes(mvp)
                candidates = choose_candidate_tiles(planes, metas)
                view_records.append((view, mvp, candidates, 0.0))
                union_keys.update(meta.key for meta in candidates)

            if not union_keys:
                raise RuntimeError(f"No candidate tiles selected for tile {tile['tile_tag']}")

            union_metas = sorted((metas[key] for key in union_keys), key=lambda meta: (meta.row, meta.col))
            t_load0 = time.perf_counter()
            points_chunks: list[np.ndarray] = []
            color_chunks: list[np.ndarray] = []
            for meta in union_metas:
                points, colors16 = cache.get(meta.key)
                points_chunks.append(points)
                color_chunks.append(colors16.astype(np.float32) / 65535.0)
            points = np.concatenate(points_chunks, axis=0)
            colors = np.concatenate(color_chunks, axis=0)
            t_load1 = time.perf_counter()

            t_upload0 = time.perf_counter()
            pos_vbo, color_vbo, vao = renderer.upload(points, colors)
            t_upload1 = time.perf_counter()
            union_point_count = int(points.shape[0])
            union_tile_keys = [meta.key for meta in union_metas]

            try:
                for view, mvp, candidates, _ in view_records:
                    t_render0 = time.perf_counter()
                    rgb, depth_m, mask = renderer.render_uploaded(
                        vao=vao,
                        mvp=mvp,
                        znear=float(args.znear),
                        zfar=float(args.zfar),
                    )
                    t_render1 = time.perf_counter()

                    prefix = tile_dir / view["tag"]
                    Image.fromarray(rgb).save(prefix.with_suffix(".png"))
                    Image.fromarray(mask).save(prefix.with_name(f"{view['tag']}_mask.png"))
                    Image.fromarray(encode_depth_u8(depth_m, mask, float(args.znear), float(args.zfar))).save(
                        prefix.with_name(f"{view['tag']}_depth.png")
                    )
                    np.save(prefix.with_name(f"{view['tag']}_depth.npy"), depth_m)

                    render_rows.append(
                        {
                            "tile_tag": tile["tile_tag"],
                            "view_tag": view["tag"],
                            "candidate_tile_count": len(candidates),
                            "candidate_tile_keys": [meta.key for meta in candidates],
                            "union_tile_count_for_tile": len(union_metas),
                            "union_tile_keys_for_tile": union_tile_keys,
                            "union_points_for_tile": union_point_count,
                            "written_pixels": int((mask > 0).sum()),
                            "load_ms_for_tile": (t_load1 - t_load0) * 1000.0,
                            "upload_ms_for_tile": (t_upload1 - t_upload0) * 1000.0,
                            "render_ms": (t_render1 - t_render0) * 1000.0,
                            "rgb_png": str(prefix.with_suffix(".png")),
                            "mask_png": str(prefix.with_name(f"{view['tag']}_mask.png")),
                            "depth_png": str(prefix.with_name(f"{view['tag']}_depth.png")),
                            "depth_npy": str(prefix.with_name(f"{view['tag']}_depth.npy")),
                        }
                    )
            finally:
                vao.release()
                pos_vbo.release()
                color_vbo.release()
    finally:
        renderer.release()

    total_ms = (time.perf_counter() - started) * 1000.0
    summary = {
        "role": "birmingham_land_tiles_opengl_render_develop_only",
        "develop_only": True,
        "do_not_use_as_default": True,
        "deprecation_note": (
            "Temporary OpenGL branch for render validation. "
            "This 1024x1024 develop-only rule must not become the default pipeline."
        ),
        "inputs": {
            "plan_json": str(args.plan_json),
            "las_tiles_dir": str(args.las_tiles_dir),
        },
        "settings": {
            "image_width": int(args.image_width),
            "image_height": int(args.image_height),
            "fov_deg": float(args.fov_deg),
            "znear": float(args.znear),
            "zfar": float(args.zfar),
            "point_size_px": float(args.point_size_px),
            "backend": args.backend,
            "tile_cache_gb": float(args.tile_cache_gb),
            "expand_frustum_m": float(args.expand_frustum_m),
            "background_rgb": [int(v) for v in args.background_rgb],
        },
        "selected_tiles": [tile["tile_tag"] for tile in selected_tiles],
        "render_count": len(render_rows),
        "wall_time_ms": total_ms,
        "renderer": renderer_info,
        "renders": render_rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "renders"}, indent=2))


if __name__ == "__main__":
    main()
