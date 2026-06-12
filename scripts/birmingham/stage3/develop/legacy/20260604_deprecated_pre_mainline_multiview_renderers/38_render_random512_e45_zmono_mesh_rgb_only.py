#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("/data/data_jyz/uav/generation_workspace")
SOURCE_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260604_random512_e45_mesh_projection_visibility_compare_develop_only_v1/summary.json"
AUTHORITATIVE_POINTER = ROOT / "outputs/birmingham/stage3/develop/CURRENT_AUTHORITATIVE_FULL_GENERATED_RASTER.json"
STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
GLOBAL_RGB = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260604_random512_e45_zmono_mesh_rgb_only_v1"

Image.MAX_IMAGE_PIXELS = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render RGB z-monotonic solid mesh only for the random 512 e45 sample views. Develop-only.")
    parser.add_argument("--source-summary", type=Path, default=SOURCE_SUMMARY)
    parser.add_argument("--authoritative-pointer", type=Path, default=AUTHORITATIVE_POINTER)
    parser.add_argument("--stage1-summary", type=Path, default=STAGE1_SUMMARY)
    parser.add_argument("--global-rgb", type=Path, default=GLOBAL_RGB)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--backend", default="egl")
    parser.add_argument("--gpu", type=int, default=3)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def world_bounds_from_stage1(summary: dict) -> dict[str, float]:
    settings = summary["settings"]
    pixel_size = float(settings["pixel_size_m"])
    global_left, global_top = map(float, settings["global_top_left_xy"])
    padded_w, padded_h = map(int, settings["padded_size_wh"])
    off_x, off_y = map(float, settings["original_canvas_offset_xy"])
    world_left = global_left - off_x * pixel_size
    world_top = global_top + off_y * pixel_size
    return {
        "pixel_size_m": pixel_size,
        "world_left": world_left,
        "world_top": world_top,
        "world_right": world_left + padded_w * pixel_size,
        "world_bottom": world_top - padded_h * pixel_size,
    }


def safe_unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n <= 1.0e-8:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return (v / n).astype(np.float32)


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


class RasterContext:
    def __init__(self, height_path: Path, rgb_path: Path, stage1_summary: Path) -> None:
        stage1 = load_json(stage1_summary)
        bounds = world_bounds_from_stage1(stage1)
        self.pixel_size_m = float(bounds["pixel_size_m"])
        self.world_left = float(bounds["world_left"])
        self.world_top = float(bounds["world_top"])
        self.height = np.load(height_path).astype(np.float32)
        self.rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        if self.height.shape != self.rgb.shape[:2]:
            raise ValueError(f"Height/RGB shape mismatch: {self.height.shape} vs {self.rgb.shape[:2]}")

    def crop(self, col0: int, row0: int, col1: int, row1: int) -> tuple[np.ndarray, np.ndarray, float, float]:
        h = self.height[row0:row1, col0:col1].copy()
        rgb = self.rgb[row0:row1, col0:col1].copy()
        x_min = self.world_left + col0 * self.pixel_size_m
        y_max = self.world_top - row0 * self.pixel_size_m
        return h, rgb, x_min, y_max


def build_rgb_solid_mesh(height_m: np.ndarray, rgb: np.ndarray, x_min: float, y_max: float, px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = height_m.shape
    z_base = float(height_m.min() - 2.0 * px)
    x_edges = x_min + np.arange(w + 1, dtype=np.float32) * px
    y_edges_desc = y_max - np.arange(h + 1, dtype=np.float32) * px
    verts_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    face_parts: list[np.ndarray] = []
    vertex_offset = 0

    def append_quads(quad_vertices: np.ndarray, quad_colors: np.ndarray) -> None:
        nonlocal vertex_offset
        if quad_vertices.size == 0:
            return
        qn = quad_vertices.shape[0]
        verts = quad_vertices.reshape(-1, 3).astype(np.float32, copy=False)
        cols = quad_colors.reshape(-1, 3).astype(np.uint8, copy=False)
        base = np.arange(vertex_offset, vertex_offset + qn * 4, 4, dtype=np.uint32)
        faces = np.concatenate(
            [
                np.stack([base + 0, base + 1, base + 2], axis=1),
                np.stack([base + 2, base + 1, base + 3], axis=1),
            ],
            axis=0,
        ).astype(np.uint32, copy=False)
        verts_parts.append(verts)
        color_parts.append(cols)
        face_parts.append(faces)
        vertex_offset += qn * 4

    x0 = np.broadcast_to(x_edges[:-1][None, :], (h, w))
    x1 = np.broadcast_to(x_edges[1:][None, :], (h, w))
    y_top = np.broadcast_to(y_edges_desc[:-1][:, None], (h, w))
    y_bottom = np.broadcast_to(y_edges_desc[1:][:, None], (h, w))
    z_top = height_m
    cell_rgb = rgb.astype(np.uint8, copy=False)
    top_quads = np.stack(
        [
            np.stack([x0, y_top, z_top], axis=-1),
            np.stack([x0, y_bottom, z_top], axis=-1),
            np.stack([x1, y_top, z_top], axis=-1),
            np.stack([x1, y_bottom, z_top], axis=-1),
        ],
        axis=2,
    ).reshape(-1, 4, 3)
    top_cols = np.repeat(cell_rgb[:, :, None, :], 4, axis=2).reshape(-1, 4, 3)
    append_quads(top_quads, top_cols)

    if w > 1:
        zl = height_m[:, :-1]
        zr = height_m[:, 1:]
        wall_mask = np.abs(zl - zr) > 1.0e-4
        if np.any(wall_mask):
            rows, cols = np.nonzero(wall_mask)
            xw = x_min + (cols + 1).astype(np.float32) * px
            yt = y_max - rows.astype(np.float32) * px
            yb = yt - px
            z0 = np.minimum(zl[wall_mask], zr[wall_mask]).astype(np.float32, copy=False)
            z1 = np.maximum(zl[wall_mask], zr[wall_mask]).astype(np.float32, copy=False)
            choose_right = zr[wall_mask] >= zl[wall_mask]
            wall_rgb = rgb[rows, cols].copy()
            wall_rgb[choose_right] = rgb[rows, cols + 1][choose_right]
            wall_quads = np.stack(
                [
                    np.stack([xw, yt, z0], axis=-1),
                    np.stack([xw, yb, z0], axis=-1),
                    np.stack([xw, yt, z1], axis=-1),
                    np.stack([xw, yb, z1], axis=-1),
                ],
                axis=1,
            )
            wall_cols = np.repeat(wall_rgb[:, None, :], 4, axis=1)
            append_quads(wall_quads, wall_cols)

    if h > 1:
        zt = height_m[:-1, :]
        zb = height_m[1:, :]
        wall_mask = np.abs(zt - zb) > 1.0e-4
        if np.any(wall_mask):
            rows, cols = np.nonzero(wall_mask)
            yw = y_max - (rows + 1).astype(np.float32) * px
            xl = x_min + cols.astype(np.float32) * px
            xr = xl + px
            z0 = np.minimum(zt[wall_mask], zb[wall_mask]).astype(np.float32, copy=False)
            z1 = np.maximum(zt[wall_mask], zb[wall_mask]).astype(np.float32, copy=False)
            choose_bottom = zb[wall_mask] >= zt[wall_mask]
            wall_rgb = rgb[rows, cols].copy()
            wall_rgb[choose_bottom] = rgb[rows + 1, cols][choose_bottom]
            wall_quads = np.stack(
                [
                    np.stack([xl, yw, z0], axis=-1),
                    np.stack([xr, yw, z0], axis=-1),
                    np.stack([xl, yw, z1], axis=-1),
                    np.stack([xr, yw, z1], axis=-1),
                ],
                axis=1,
            )
            wall_cols = np.repeat(wall_rgb[:, None, :], 4, axis=1)
            append_quads(wall_quads, wall_cols)

    def append_skirt(quads: np.ndarray, colors: np.ndarray) -> None:
        append_quads(quads, np.repeat(colors[:, None, :], 4, axis=1))

    north = np.stack(
        [
            np.stack([x_edges[:-1], np.full(w, y_max, dtype=np.float32), np.full(w, z_base, dtype=np.float32)], axis=-1),
            np.stack([x_edges[1:], np.full(w, y_max, dtype=np.float32), np.full(w, z_base, dtype=np.float32)], axis=-1),
            np.stack([x_edges[:-1], np.full(w, y_max, dtype=np.float32), height_m[0, :]], axis=-1),
            np.stack([x_edges[1:], np.full(w, y_max, dtype=np.float32), height_m[0, :]], axis=-1),
        ],
        axis=1,
    )
    append_skirt(north, rgb[0, :])
    south_y = y_max - h * px
    south = np.stack(
        [
            np.stack([x_edges[:-1], np.full(w, south_y, dtype=np.float32), np.full(w, z_base, dtype=np.float32)], axis=-1),
            np.stack([x_edges[1:], np.full(w, south_y, dtype=np.float32), np.full(w, z_base, dtype=np.float32)], axis=-1),
            np.stack([x_edges[:-1], np.full(w, south_y, dtype=np.float32), height_m[-1, :]], axis=-1),
            np.stack([x_edges[1:], np.full(w, south_y, dtype=np.float32), height_m[-1, :]], axis=-1),
        ],
        axis=1,
    )
    append_skirt(south, rgb[-1, :])
    west_x = x_min
    west = np.stack(
        [
            np.stack([np.full(h, west_x, dtype=np.float32), y_edges_desc[:-1], np.full(h, z_base, dtype=np.float32)], axis=-1),
            np.stack([np.full(h, west_x, dtype=np.float32), y_edges_desc[1:], np.full(h, z_base, dtype=np.float32)], axis=-1),
            np.stack([np.full(h, west_x, dtype=np.float32), y_edges_desc[:-1], height_m[:, 0]], axis=-1),
            np.stack([np.full(h, west_x, dtype=np.float32), y_edges_desc[1:], height_m[:, 0]], axis=-1),
        ],
        axis=1,
    )
    append_skirt(west, rgb[:, 0])
    east_x = x_min + w * px
    east = np.stack(
        [
            np.stack([np.full(h, east_x, dtype=np.float32), y_edges_desc[:-1], np.full(h, z_base, dtype=np.float32)], axis=-1),
            np.stack([np.full(h, east_x, dtype=np.float32), y_edges_desc[1:], np.full(h, z_base, dtype=np.float32)], axis=-1),
            np.stack([np.full(h, east_x, dtype=np.float32), y_edges_desc[:-1], height_m[:, -1]], axis=-1),
            np.stack([np.full(h, east_x, dtype=np.float32), y_edges_desc[1:], height_m[:, -1]], axis=-1),
        ],
        axis=1,
    )
    append_skirt(east, rgb[:, -1])

    return (
        np.concatenate(verts_parts, axis=0).astype(np.float32, copy=False),
        np.concatenate(color_parts, axis=0).astype(np.uint8, copy=False),
        np.concatenate(face_parts, axis=0).astype(np.uint32, copy=False),
    )


class MeshRenderer:
    def __init__(self, backend: str, gpu: int) -> None:
        self.ctx = moderngl.create_context(standalone=True, backend=backend, gpu=gpu)
        self.ctx.enable_only(moderngl.DEPTH_TEST)
        self.prog = self.ctx.program(
            vertex_shader="""
                #version 330
                uniform mat4 u_mvp;
                in vec3 in_position;
                in uvec3 in_color_u8;
                out vec3 v_color;
                void main() {
                    gl_Position = u_mvp * vec4(in_position, 1.0);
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
        self.fbo = None
        self.color_rb = None
        self.depth_rb = None
        self.size = None

    def ensure(self, width: int, height: int) -> None:
        if self.size == (width, height):
            return
        if self.fbo is not None:
            self.fbo.release()
            self.color_rb.release()
            self.depth_rb.release()
        self.color_rb = self.ctx.renderbuffer((width, height), components=4)
        self.depth_rb = self.ctx.depth_renderbuffer((width, height))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.color_rb], depth_attachment=self.depth_rb)
        self.size = (width, height)

    def render(self, vertices: np.ndarray, colors: np.ndarray, faces: np.ndarray, mvp: np.ndarray, width: int, height: int, background=(0, 0, 0)) -> np.ndarray:
        self.ensure(width, height)
        assert self.fbo is not None
        self.fbo.use()
        self.fbo.clear(background[0] / 255.0, background[1] / 255.0, background[2] / 255.0, 1.0, depth=1.0)
        vbo = self.ctx.buffer(vertices.astype(np.float32, copy=False).tobytes())
        cbo = self.ctx.buffer(colors.astype(np.uint8, copy=False).tobytes())
        ibo = self.ctx.buffer(faces.astype(np.uint32, copy=False).reshape(-1).tobytes())
        vao = self.ctx.vertex_array(
            self.prog,
            [(vbo, "3f", "in_position"), (cbo, "3u1", "in_color_u8")],
            index_buffer=ibo,
            index_element_size=4,
        )
        self.prog["u_mvp"].write(mvp.astype(np.float32).T.tobytes())
        vao.render(mode=moderngl.TRIANGLES)
        color = np.frombuffer(self.fbo.read(components=3, alignment=1), dtype=np.uint8).reshape(height, width, 3)
        color = np.flipud(color)
        vao.release()
        vbo.release()
        cbo.release()
        ibo.release()
        return color


def tile_to_cell_image(images: list[Image.Image], labels: list[str], spacing: int = 12, label_h: int = 28) -> Image.Image:
    widths = [img.width for img in images]
    heights = [img.height for img in images]
    canvas = Image.new("RGB", (sum(widths) + spacing * (len(images) - 1), max(heights) + label_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for img, label in zip(images, labels):
        canvas.paste(img, (x, label_h))
        draw.text((x + 8, 6), label, fill=(235, 235, 235))
        x += img.width + spacing
    return canvas


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    review_dir = args.outdir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)

    pointer = load_json(args.authoritative_pointer)
    raster = RasterContext(Path(pointer["authoritative_height_npy"]), args.global_rgb, args.stage1_summary)
    source = load_json(args.source_summary)
    rows = source["rows"]
    renderer = MeshRenderer(args.backend, args.gpu)

    rendered_rows = []
    cells = []
    for row in rows:
        rr = row["render_result"]
        cam = rr["camera"]
        crop = rr["zmono_crop"]["pixel_xyxy"]
        col0, row0, col1, row1 = map(int, crop)
        height_m, rgb, x_min, y_max = raster.crop(col0, row0, col1, row1)
        vertices, colors, faces = build_rgb_solid_mesh(height_m, rgb, x_min, y_max, raster.pixel_size_m)
        eye = np.asarray(cam["eye_xyz"], dtype=np.float32)
        target = np.asarray(cam["target_xyz"], dtype=np.float32)
        up = np.asarray(cam["up_xyz"], dtype=np.float32)
        width = int(rr["image"]["width"])
        height = int(rr["image"]["height"])
        mvp = perspective(float(cam["fov_deg"]), width / float(height), float(cam["znear"]), float(cam["zfar"])) @ look_at(eye, target, up)
        mesh_rgb = renderer.render(vertices, colors, faces, mvp, width, height)

        tag = rr["tag"]
        mesh_path = args.outdir / f"{tag}_zmono_mesh_rgb_only.png"
        Image.fromarray(mesh_rgb).save(mesh_path)

        before = Image.open(ROOT / row["source_before_rgb"]).convert("RGB")
        final_rgb = Image.open(rr["outputs"]["final_rgb_png"]).convert("RGB")
        mesh_img = Image.open(mesh_path).convert("RGB")
        cell = tile_to_cell_image([before, mesh_img, final_rgb], [f"{row['tile_tag']} before", "zmono mesh rgb", "point final"])
        cell_path = review_dir / f"{row['tile_tag']}_mesh_rgb_compare.png"
        cell.save(cell_path)
        cells.append(cell)
        rendered_rows.append(
            {
                "tile_tag": row["tile_tag"],
                "azimuth_deg": float(row["azimuth_deg"]),
                "mesh_rgb_png": str(mesh_path),
                "review_compare_png": str(cell_path),
                "mesh_vertex_count": int(vertices.shape[0]),
                "mesh_face_count": int(faces.shape[0]),
            }
        )

    spacing = 20
    width = max(img.width for img in cells)
    height = sum(img.height for img in cells) + spacing * (len(cells) - 1)
    canvas = Image.new("RGB", (width, height), (8, 8, 8))
    y = 0
    for img in cells:
        canvas.paste(img, (0, y))
        y += img.height + spacing
    contact = review_dir / "zmono_mesh_rgb_contact_sheet.png"
    canvas.save(contact)

    summary = {
        "role": "random512_e45_zmono_mesh_rgb_only",
        "develop_only": True,
        "do_not_use_as_default": True,
        "source_summary": str(args.source_summary.resolve()),
        "global_rgb": str(args.global_rgb.resolve()),
        "outputs": {
            "contact_sheet_png": str(contact),
        },
        "rows": rendered_rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
