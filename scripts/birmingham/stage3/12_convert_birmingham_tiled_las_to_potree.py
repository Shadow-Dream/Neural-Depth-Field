#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import textwrap
import time
from pathlib import Path


ROOT = Path("/data/data_jyz/uav/generation_workspace")
DEFAULT_LAS_DIR = ROOT / "outputs/birmingham/stage3/11_birmingham_overlay_tiled_las_v1/tiles"
DEFAULT_CONVERTER = ROOT / "third_party/PotreeConverter/PotreeConverter-master/build/PotreeConverter"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/12_birmingham_full_scene_potree_v1"
DEFAULT_POTREE_ROOT = ROOT / "third_party/Potree"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert tiled Birmingham LAS into a Potree scene and generate a lightweight local viewer page."
    )
    parser.add_argument("--las-dir", type=Path, default=DEFAULT_LAS_DIR)
    parser.add_argument("--converter", type=Path, default=DEFAULT_CONVERTER)
    parser.add_argument("--potree-root", type=Path, default=DEFAULT_POTREE_ROOT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--method", choices=["poisson", "poisson_average", "random"], default="poisson")
    parser.add_argument("--encoding", choices=["UNCOMPRESSED", "BROTLI"], default="UNCOMPRESSED")
    parser.add_argument("--title", default="Birmingham Full-Scene Potree Viewer")
    parser.add_argument("--scene-name", default="birmingham_full_scene")
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--no-chunking", action="store_true")
    parser.add_argument("--no-indexing", action="store_true")
    parser.add_argument("--keep-chunks", action="store_true")
    return parser.parse_args()


def build_viewer_html(*, potree_root: Path, outdir: Path, scene_name: str, title: str) -> str:
    viewer_dir = outdir / "viewer"
    viewer_dir.mkdir(parents=True, exist_ok=True)

    potree_rel = Path(os.path.relpath(potree_root.resolve(), viewer_dir.resolve()))
    metadata_rel = Path(os.path.relpath((outdir / "metadata.json").resolve(), viewer_dir.resolve()))

    return textwrap.dedent(
        f"""\
        <!DOCTYPE html>
        <html lang="en">
        <head>
          <meta charset="utf-8">
          <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no">
          <title>{title}</title>
          <link rel="stylesheet" type="text/css" href="{potree_rel.as_posix()}/build/potree/potree.css">
          <style>
            html, body, #potree_render_area {{
              margin: 0;
              width: 100%;
              height: 100%;
              overflow: hidden;
              background: #0f1720;
            }}
          </style>
        </head>
        <body>
          <script src="{potree_rel.as_posix()}/libs/jquery/jquery-3.1.1.min.js"></script>
          <script src="{potree_rel.as_posix()}/libs/other/BinaryHeap.js"></script>
          <script src="{potree_rel.as_posix()}/libs/tween/tween.min.js"></script>
          <script src="{potree_rel.as_posix()}/libs/d3/d3.js"></script>
          <script src="{potree_rel.as_posix()}/libs/proj4/proj4.js"></script>
          <script src="{potree_rel.as_posix()}/libs/openlayers3/ol.js"></script>
          <script src="{potree_rel.as_posix()}/libs/i18next/i18next.js"></script>
          <script src="{potree_rel.as_posix()}/libs/jstree/jstree.js"></script>
          <script src="{potree_rel.as_posix()}/libs/copc/index.js"></script>
          <script src="{potree_rel.as_posix()}/build/potree/potree.js"></script>
          <script src="{potree_rel.as_posix()}/libs/plasio/js/laslaz.js"></script>

          <div id="potree_render_area"></div>

          <script type="module">
            import * as THREE from "{potree_rel.as_posix()}/libs/three.js/build/three.module.js";

            const params = new URLSearchParams(window.location.search);
            const getNum = (name, fallback) => {{
              const raw = params.get(name);
              if (raw === null) return fallback;
              const value = Number(raw);
              return Number.isFinite(value) ? value : fallback;
            }};
            const getVec = (prefix) => {{
              const x = params.get(prefix + "x");
              const y = params.get(prefix + "y");
              const z = params.get(prefix + "z");
              if (x === null || y === null || z === null) return null;
              const out = [Number(x), Number(y), Number(z)];
              return out.every(Number.isFinite) ? out : null;
            }};

            window.__potreeBench = {{
              status: "booting",
              pageLoadedMs: performance.now(),
              sceneLoadedMs: null,
              firstVisibleMs: null,
              latestStats: null,
              errors: []
            }};

            window.addEventListener("error", (event) => {{
              window.__potreeBench.errors.push(String(event.message || event.error || "unknown"));
            }});

            const viewer = window.viewer = new Potree.Viewer(document.getElementById("potree_render_area"));
            viewer.setEDLEnabled(params.get("edl") !== "0");
            viewer.setFOV(getNum("fov", 60));
            viewer.setPointBudget(getNum("budget", 5_000_000));
            viewer.setBackground(params.get("background") || "gradient");
            viewer.setDescription("Birmingham full-scene Potree viewer");
            viewer.loadSettingsFromURL();

            const updateStats = () => {{
              const pointcloud = viewer.scene.pointclouds[0];
              const now = performance.now();
              const stats = {{
                tsMs: now,
                ready: !!pointcloud,
                visiblePoints: pointcloud ? (pointcloud.numVisiblePoints || 0) : 0,
                visibleNodes: pointcloud ? pointcloud.visibleNodes.length : 0,
                progress: pointcloud ? pointcloud.progress : 0,
                pointBudget: viewer.getPointBudget ? viewer.getPointBudget() : viewer.pointBudget
              }};
              window.__potreeBench.latestStats = stats;
              if (pointcloud && window.__potreeBench.firstVisibleMs === null && stats.visiblePoints > 0) {{
                window.__potreeBench.firstVisibleMs = now;
              }}
              requestAnimationFrame(updateStats);
            }};
            requestAnimationFrame(updateStats);

            const applyView = (pointcloud) => {{
              const eye = getVec("eye_");
              const target = getVec("target_");
              if (eye && target) {{
                viewer.scene.view.position.set(...eye);
                viewer.scene.view.lookAt(new THREE.Vector3(...target));
                return;
              }}

              const box = pointcloud.boundingBox.clone();
              const center = box.getCenter(new THREE.Vector3());
              const size = box.getSize(new THREE.Vector3());
              const span = Math.max(size.x, size.y);
              const height = Math.max(getNum("topDownHeight", span * 1.2), size.z * 2, 50);
              viewer.scene.view.position.set(center.x, center.y, box.max.z + height);
              viewer.scene.view.lookAt(center);
            }};

            Potree.loadPointCloud("{metadata_rel.as_posix()}", "{scene_name}", (e) => {{
              viewer.scene.addPointCloud(e.pointcloud);

              window.__potreeBench.status = "scene_loaded";
              window.__potreeBench.sceneLoadedMs = performance.now();

              const material = e.pointcloud.material;
              material.size = getNum("pointSize", 1);
              material.pointSizeType = Potree.PointSizeType.ADAPTIVE;
              material.activeAttributeName = "rgba";
              if (Potree.PointShape && Potree.PointShape.CIRCLE !== undefined) {{
                material.shape = Potree.PointShape.CIRCLE;
              }}

              applyView(e.pointcloud);
            }});
          </script>
        </body>
        </html>
        """
    )


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    result_stdout_tail: list[str] = []
    result_stderr_tail: list[str] = []
    command: list[str] | None = None
    elapsed_s = 0.0
    if not args.skip_convert:
        started = time.perf_counter()
        command = [
            str(args.converter),
            str(args.las_dir),
            "-o",
            str(args.outdir),
            "--encoding",
            args.encoding,
            "-m",
            args.method,
        ]
        if args.no_chunking:
            command.append("--no-chunking")
        if args.no_indexing:
            command.append("--no-indexing")
        if args.keep_chunks:
            command.append("--keep-chunks")

        result = subprocess.run(command, capture_output=True, text=True, check=True)
        elapsed_s = time.perf_counter() - started
        result_stdout_tail = result.stdout.splitlines()[-80:]
        result_stderr_tail = result.stderr.splitlines()[-80:]

    metadata_path = args.outdir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Expected Potree metadata at {metadata_path}")

    viewer_dir = args.outdir / "viewer"
    viewer_dir.mkdir(parents=True, exist_ok=True)
    viewer_html = build_viewer_html(
        potree_root=args.potree_root,
        outdir=args.outdir,
        scene_name=args.scene_name,
        title=args.title,
    )
    viewer_index = viewer_dir / "index.html"
    viewer_index.write_text(viewer_html, encoding="utf-8")

    summary = {
        "role": "birmingham_tiled_las_to_potree",
        "inputs": {
            "las_dir": str(args.las_dir),
            "converter": str(args.converter),
            "potree_root": str(args.potree_root),
        },
        "settings": {
            "method": args.method,
            "encoding": args.encoding,
            "scene_name": args.scene_name,
            "title": args.title,
            "skip_convert": args.skip_convert,
            "no_chunking": args.no_chunking,
            "no_indexing": args.no_indexing,
            "keep_chunks": args.keep_chunks,
        },
        "outputs": {
            "outdir": str(args.outdir),
            "metadata_json": str(metadata_path),
            "viewer_index_html": str(viewer_index),
        },
        "elapsed_s": elapsed_s,
        "converter_command": command,
        "converter_stdout_tail": result_stdout_tail,
        "converter_stderr_tail": result_stderr_tail,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
