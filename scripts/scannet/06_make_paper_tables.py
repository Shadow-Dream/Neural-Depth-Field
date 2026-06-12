#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path("outputs/scannet/ndf_generalization_v1")
EVAL = ROOT / "eval_heldout_v1"
OUT = ROOT / "paper_tables_20260612"


TABLES = [
    {
        "name": "table1_all_view_3d_heldout_main",
        "caption": "ScanNet all-view 3D heldout generalization.",
        "source": EVAL / "scene_matched_s20_clean_m2frames_compare" / "summary.csv",
        "methods": {
            "M0_pretrained_s20_matched_clean": "M0 pretrained",
            "M1_D2_s20_matched_clean": "M1 Birmingham D2",
            "M2_clean_masked_only_s20_e2": "M2 ScanNet adapt",
        },
        "note": "All methods are evaluated on the same 348 frames and 2,132,435 heldout pixels.",
    },
    {
        "name": "table2_partial_view_2d_heldout",
        "caption": "ScanNet partial-view fixed 2D heldout generalization.",
        "source": EVAL / "scene_matched_partial2d_s20_m2frames_compare" / "summary.csv",
        "methods": {
            "M0_pretrained_partial2d_s20_matched_m2": "M0 pretrained",
            "M1_D2_partial2d_s20_matched_m2": "M1 Birmingham D2",
            "M2_masked_only_partial2d_s20_e2": "M2 ScanNet adapt",
        },
        "note": "All methods are evaluated on the same 499 frames and 11,148,771 heldout pixels.",
    },
    {
        "name": "table3_observed_region_sanity",
        "caption": "Observed-region sanity metrics on ScanNet partial-view scenes.",
        "source": EVAL / "scene_matched_observed_partial2d_s20_m2frames_compare" / "summary.csv",
        "methods": {
            "M0_pretrained_observed_partial2d_s20": "M0 pretrained",
            "M1_D2_observed_partial2d_s20": "M1 Birmingham D2",
            "M2_observed_partial2d_s20_e2": "M2 ScanNet adapt",
        },
        "note": "All methods are evaluated on the same 979 frames and 298,282,115 observed valid pixels.",
    },
    {
        "name": "table4_consistency_ablation",
        "caption": "ScanNet all-view 3D heldout consistency ablation.",
        "source": EVAL / "scene_matched_s20_consistency_w005_compare" / "summary.csv",
        "methods": {
            "M2_masked_only_s20_e2_clean": "M2 masked-only",
            "M2_consistency_s20_e2_w005_clean": "M2 + consistency",
        },
        "note": "Both variants use the same 348 frames and 2,132,435 heldout pixels.",
    },
]


METRICS = [
    ("frames", "Frames", "{:d}"),
    ("pixels", "Pixels", "{:d}"),
    ("mae", "MAE ↓", "{:.5f}"),
    ("rmse", "RMSE ↓", "{:.5f}"),
    ("absrel", "AbsRel ↓", "{:.5f}"),
    ("delta_1p05", "δ<1.05 ↑", "{:.5f}"),
    ("delta_1p10", "δ<1.10 ↑", "{:.5f}"),
    ("delta_1p25", "δ<1.25 ↑", "{:.5f}"),
]


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {row["method"]: row for row in rows}


def format_value(row: dict[str, str], key: str, fmt: str) -> str:
    if key in ("frames", "pixels"):
        return fmt.format(int(float(row[key])))
    return fmt.format(float(row[key]))


def table_rows(spec: dict) -> list[dict[str, str]]:
    source_rows = read_rows(spec["source"])
    rows = []
    for method_id, display in spec["methods"].items():
        if method_id not in source_rows:
            raise KeyError(f"{method_id} not found in {spec['source']}")
        source = source_rows[method_id]
        out = {"method": display, "method_id": method_id}
        for key, _, fmt in METRICS:
            out[key] = format_value(source, key, fmt)
        rows.append(out)
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["method", *[key for key, _, _ in METRICS], "method_id"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, spec: dict, rows: list[dict[str, str]]) -> None:
    headers = ["Method", *[label for _, label, _ in METRICS]]
    aligns = ["---", *["---:" for _ in METRICS]]
    lines = [f"### {spec['caption']}", "", f"Source: `{spec['source']}`", "", f"Note: {spec['note']}", ""]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(aligns) + " |")
    for row in rows:
        values = [row["method"], *[row[key] for key, _, _ in METRICS]]
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def latex_escape(value: str) -> str:
    return value.replace("_", "\\_").replace("%", "\\%")


def write_latex(path: Path, spec: dict, rows: list[dict[str, str]]) -> None:
    headers = ["Method", "Frames", "Pixels", "MAE $\\downarrow$", "RMSE $\\downarrow$", "AbsRel $\\downarrow$", "$\\delta<1.05$ $\\uparrow$", "$\\delta<1.10$ $\\uparrow$", "$\\delta<1.25$ $\\uparrow$"]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        values = [latex_escape(row["method"]), *[row[key] for key, _, _ in METRICS]]
        lines.append(" & ".join(values) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"\\caption{{{latex_escape(spec['caption'])} {latex_escape(spec['note'])}}}",
            f"\\label{{tab:{spec['name'].replace('_', '-')}}}",
            "\\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    index_lines = ["# ScanNet Paper Tables", ""]
    for spec in TABLES:
        rows = table_rows(spec)
        csv_path = OUT / f"{spec['name']}.csv"
        md_path = OUT / f"{spec['name']}.md"
        tex_path = OUT / f"{spec['name']}.tex"
        write_csv(csv_path, rows)
        write_markdown(md_path, spec, rows)
        write_latex(tex_path, spec, rows)
        index_lines.extend(
            [
                f"## {spec['caption']}",
                "",
                f"- CSV: `{csv_path}`",
                f"- Markdown: `{md_path}`",
                f"- LaTeX: `{tex_path}`",
                f"- Source: `{spec['source']}`",
                f"- Note: {spec['note']}",
                "",
            ]
        )
    (OUT / "README.md").write_text("\n".join(index_lines), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
