#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("outputs/scannet/ndf_generalization_v1")
OUT = ROOT / "artifact_manifest_20260612"


ARTIFACTS = [
    {
        "id": "frame_manifest_s100_step20_maxf100",
        "kind": "manifest",
        "status": "paper_candidate",
        "path": ROOT / "manifests/frames_s100_step20_maxf100.jsonl",
        "description": "Sampled 100-scene ScanNet frame manifest used by the 20-scene candidate protocols.",
    },
    {
        "id": "manifest_stats_s100_step20_maxf100",
        "kind": "statistics",
        "status": "paper_candidate",
        "path": ROOT / "cached_stats/summary_s100_step20_maxf100.json",
        "description": "Frame-validity and depth statistics for threshold audit.",
    },
    {
        "id": "all_view_3d_heldout_s20",
        "kind": "heldout_summary",
        "status": "paper_candidate",
        "path": ROOT / "masks_3d/heldout3d_s20_f50_candidate_v1/summary.json",
        "description": "20-scene all-view 3D box heldout benchmark.",
    },
    {
        "id": "partial_view_2d_heldout_s20",
        "kind": "heldout_summary",
        "status": "paper_candidate",
        "path": ROOT / "masks_partial2d/partial2d_s20_f50_candidate_v1/summary.json",
        "description": "20-scene partial-view fixed 2D heldout benchmark.",
    },
    {
        "id": "all_view_3d_main_table",
        "kind": "paper_table",
        "status": "paper_ready",
        "path": ROOT / "paper_tables_20260612/table1_all_view_3d_heldout_main.csv",
        "description": "Main all-view 3D heldout table.",
    },
    {
        "id": "partial_view_2d_table",
        "kind": "paper_table",
        "status": "paper_ready",
        "path": ROOT / "paper_tables_20260612/table2_partial_view_2d_heldout.csv",
        "description": "Partial-view fixed 2D heldout table.",
    },
    {
        "id": "observed_region_sanity_table",
        "kind": "paper_table",
        "status": "paper_ready",
        "path": ROOT / "paper_tables_20260612/table3_observed_region_sanity.csv",
        "description": "Observed-region sanity metric table.",
    },
    {
        "id": "consistency_ablation_table",
        "kind": "paper_table",
        "status": "paper_ready",
        "path": ROOT / "paper_tables_20260612/table4_consistency_ablation.csv",
        "description": "Consistency-loss ablation table.",
    },
    {
        "id": "paper_tables_index",
        "kind": "paper_table_index",
        "status": "paper_ready",
        "path": ROOT / "paper_tables_20260612/README.md",
        "description": "Index of generated CSV/Markdown/LaTeX paper tables.",
    },
    {
        "id": "paper_ready_summary",
        "kind": "documentation",
        "status": "paper_ready",
        "path": Path("docs/scannet_paper_ready_summary_20260612.md"),
        "description": "Paper-facing experiment summary and claim boundaries.",
    },
    {
        "id": "completion_audit",
        "kind": "documentation",
        "status": "paper_ready",
        "path": Path("docs/scannet_completion_audit_20260612.md"),
        "description": "Requirement-to-evidence audit for the ScanNet experiment plan.",
    },
    {
        "id": "experiment_progress_log",
        "kind": "documentation",
        "status": "paper_candidate",
        "path": Path("docs/scannet_experiment_progress_20260612.md"),
        "description": "Full execution progress log.",
    },
    {
        "id": "runtime_status",
        "kind": "documentation",
        "status": "paper_candidate",
        "path": Path("docs/scannet_experiment_runtime_status_20260612.md"),
        "description": "Local and Pro 6000 runtime environment record.",
    },
    {
        "id": "training_eval_scheme",
        "kind": "documentation",
        "status": "paper_candidate",
        "path": Path("docs/scannet_training_evaluation_scheme_20260612.md"),
        "description": "Training/evaluation scheme and data contract.",
    },
    {
        "id": "m2_maskedonly_s20_clean_run",
        "kind": "training_run",
        "status": "paper_ready",
        "path": ROOT / "pro6000_runs/m2_scannet_maskedonly_s20_e2_clean_v1/launch_manifest.jsonl",
        "description": "Clean 20-scene all-view masked-only ScanNet adaptation run.",
    },
    {
        "id": "m2_consistency_s20_w005_run",
        "kind": "training_run",
        "status": "paper_ready_ablation",
        "path": ROOT / "pro6000_runs/m2_scannet_consistency_s20_e2_w005_clean_v1/launch_manifest.jsonl",
        "description": "Clean 20-scene all-view consistency ablation run.",
    },
    {
        "id": "m2_partial2d_s20_run",
        "kind": "training_run",
        "status": "paper_ready",
        "path": ROOT / "pro6000_runs/m2_scannet_maskedonly_partial2d_s20_e2_v1/launch_manifest.jsonl",
        "description": "Clean 20-scene partial-view fixed 2D ScanNet adaptation run.",
    },
    {
        "id": "m2_maskedonly_s20_contaminated_run",
        "kind": "training_run",
        "status": "do_not_use_contaminated",
        "path": ROOT / "pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/launch_manifest.jsonl",
        "description": "Contaminated diagnostic run; used the wrong heldout summary for part of the 20-scene protocol.",
    },
    {
        "id": "m2_clean_all_view_eval_summary",
        "kind": "evaluation_summary",
        "status": "paper_ready",
        "path": ROOT / "eval_heldout_v1/scene_matched_s20_clean_m2frames_compare/summary.csv",
        "description": "Strict matched M0/M1/M2 all-view 3D heldout comparison.",
    },
    {
        "id": "m2_consistency_eval_summary",
        "kind": "evaluation_summary",
        "status": "paper_ready_ablation",
        "path": ROOT / "eval_heldout_v1/scene_matched_s20_consistency_w005_compare/summary.csv",
        "description": "Strict matched consistency ablation comparison.",
    },
    {
        "id": "m2_partial2d_eval_summary",
        "kind": "evaluation_summary",
        "status": "paper_ready",
        "path": ROOT / "eval_heldout_v1/scene_matched_partial2d_s20_m2frames_compare/summary.csv",
        "description": "Strict matched partial-view fixed 2D comparison.",
    },
    {
        "id": "m2_observed_eval_summary",
        "kind": "evaluation_summary",
        "status": "paper_ready",
        "path": ROOT / "eval_heldout_v1/scene_matched_observed_partial2d_s20_m2frames_compare/summary.csv",
        "description": "Strict matched observed-region sanity comparison.",
    },
]


SCRIPTS = [
    "scripts/scannet/01_build_scannet_frame_manifest.py",
    "scripts/scannet/02_generate_scannet_3d_heldout_masks.py",
    "scripts/scannet/03_eval_scannet_heldout_infinidepth.py",
    "scripts/scannet/04_launch_pro6000_m2_parallel.sh",
    "scripts/scannet/05_generate_scannet_partial_view_masks.py",
    "scripts/scannet/06_make_paper_tables.py",
    "scripts/scannet/07_make_artifact_manifest.py",
]


def path_entry(path: Path) -> dict:
    exists = path.exists()
    return {
        "path": str(path),
        "exists": exists,
        "size_bytes": int(path.stat().st_size) if exists and path.is_file() else None,
    }


def build_manifest() -> dict:
    artifacts = []
    missing = []
    for item in ARTIFACTS:
        entry = {k: v for k, v in item.items() if k != "path"}
        entry.update(path_entry(item["path"]))
        artifacts.append(entry)
        if not entry["exists"] and item["status"] != "do_not_use_contaminated":
            missing.append(entry["id"])

    script_entries = []
    for script in SCRIPTS:
        entry = path_entry(Path(script))
        entry["id"] = Path(script).name
        script_entries.append(entry)
        if not entry["exists"]:
            missing.append(entry["id"])

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "missing_required": missing,
        "artifacts": artifacts,
        "scripts": script_entries,
        "status_legend": {
            "paper_ready": "Primary paper-ready artifact.",
            "paper_ready_ablation": "Paper-ready ablation artifact.",
            "paper_candidate": "Useful supporting artifact for the current candidate protocol.",
            "do_not_use_contaminated": "Retained only for audit; do not cite as a result.",
        },
    }


def write_markdown(manifest: dict, path: Path) -> None:
    lines = [
        "# ScanNet Artifact Manifest",
        "",
        f"Created UTC: `{manifest['created_utc']}`",
        "",
        f"Root: `{manifest['root']}`",
        "",
        f"Missing required artifacts: `{len(manifest['missing_required'])}`",
        "",
        "## Artifacts",
        "",
        "| ID | Kind | Status | Exists | Path | Description |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]
    for item in manifest["artifacts"]:
        lines.append(
            f"| `{item['id']}` | {item['kind']} | `{item['status']}` | "
            f"{str(item['exists']).lower()} | `{item['path']}` | {item['description']} |"
        )
    lines.extend(["", "## Scripts", "", "| Script | Exists | Path |", "| --- | ---: | --- |"])
    for item in manifest["scripts"]:
        lines.append(f"| `{item['id']}` | {str(item['exists']).lower()} | `{item['path']}` |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    json_path = OUT / "manifest.json"
    md_path = OUT / "manifest.md"
    json_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(manifest, md_path)
    print(json_path)
    print(md_path)
    if manifest["missing_required"]:
        raise SystemExit(f"Missing required artifacts: {manifest['missing_required']}")


if __name__ == "__main__":
    main()
