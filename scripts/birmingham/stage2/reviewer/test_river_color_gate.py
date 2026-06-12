#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from river_color_gate import (
    DEFAULT_RIVER_COLOR_GATE_SUMMARY,
    evaluate_river_color_gate,
    load_river_color_gate_model,
)


ROOT = Path("/file/share/data_jyz/uav")
DEFAULT_DATASET = ROOT / "generation_workspace/outputs/birmingham/stage2/develop/river_color_review_dataset_20260514/labels.json"
DEFAULT_OUTDIR = ROOT / "generation_workspace/outputs/birmingham/stage2/develop/river_color_gate_test_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the deterministic river color ellipse gate on a labeled river review dataset."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--summary", type=Path, default=DEFAULT_RIVER_COLOR_GATE_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample-id", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = list(dataset["samples"])
    if args.sample_id:
        wanted = set(args.sample_id)
        samples = [s for s in samples if s["sample_id"] in wanted or s["window_name"] in wanted]
    if args.limit:
        samples = samples[: args.limit]

    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    model = load_river_color_gate_model(args.summary.resolve())

    results: list[dict[str, Any]] = []
    for sample in samples:
        gate = evaluate_river_color_gate(
            raw_output_path=sample["packaged_paths"]["nb2_raw_output"],
            visual_mask_path=sample["packaged_paths"]["visual_mask"],
            xyxy=sample["xyxy"],
            model=model,
            sample_id=sample["sample_id"],
            label=sample["label"],
        )
        expected_keep = sample["label"] == "success"
        predicted_keep = bool(gate.get("available")) and bool(gate.get("applicable")) and not bool(gate.get("flagged"))
        results.append(
            {
                "sample_id": sample["sample_id"],
                "label": sample["label"],
                "expected_keep": expected_keep,
                "predicted_keep": predicted_keep,
                "correct": predicted_keep == expected_keep,
                **gate,
            }
        )

    summary = {
        "dataset": str(args.dataset.resolve()),
        "river_color_gate_summary": str(args.summary.resolve()),
        "sample_count": len(results),
        "correct_count": sum(1 for r in results if r["correct"]),
        "incorrect_count": sum(1 for r in results if not r["correct"]),
        "success_predicted_keep": sum(1 for r in results if r["label"] == "success" and r["predicted_keep"]),
        "success_predicted_reject": sum(1 for r in results if r["label"] == "success" and not r["predicted_keep"]),
        "failure_predicted_keep": sum(1 for r in results if r["label"] == "failure" and r["predicted_keep"]),
        "failure_predicted_reject": sum(1 for r in results if r["label"] == "failure" and not r["predicted_keep"]),
    }
    payload = {"summary": summary, "results": results}
    (outdir / "river_color_gate_test_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
