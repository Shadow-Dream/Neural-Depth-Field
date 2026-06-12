#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path("/file/share/data_jyz/uav/generation_workspace")
OUT = ROOT / "report/figures/depth_ablation/depth_ablation_table.png"


HEADERS = [
    "Variant",
    "Random\nWindow",
    "Random\nMask",
    "Prompt\nDepth",
    "Depth\nPrior",
    "Mean Eval\nLoss",
    "Structured\nMask MAE",
    "Realistic Hole\nTransfer MAE",
    "Leaky Hole\nTransfer MAE",
    "Overlap\nConsistency MAE",
]


ROWS = [
    ["baseline", "-", "-", "-", "-", "-", "0.5842", "0.3347", "0.3863", "0.2398"],
    ["full model", "Y", "Y", "Y", "Y", "0.0077", "0.3208", "0.2249", "0.1642", "0.1085"],
    ["full + overlap consistency", "Y", "Y", "Y", "Y", "0.0097", "0.3111", "0.2226", "0.1644", "0.0880"],
    ["w/o random window", "N", "Y", "Y", "Y", "0.0073", "0.3273", "0.2393", "0.1683", "0.0958"],
    ["w/o random mask", "Y", "N", "Y", "Y", "0.0077", "0.3257", "0.2271", "0.1658", "0.1076"],
    ["w/o random window and mask", "N", "N", "Y", "Y", "0.0072", "0.3396", "0.2421", "0.1693", "0.0976"],
    ["w/o depth prior", "Y", "Y", "Y", "N", "0.0125", "0.4274", "0.3039", "0.2531", "0.1355"],
    ["RGB-only scratch", "Y", "Y", "N", "N", "0.0241", "0.4962", "0.5229", "0.3550", "23.7693"],
    ["RGB-pretrained prompt model", "Y", "Y", "Y", "N", "0.0115", "0.4321", "0.2863", "0.2322", "0.1442"],
]


BOLD_CELLS = {
    (2, 6),  # full + overlap consistency, structured
    (2, 7),  # full + overlap consistency, realistic
    (1, 8),  # full model, leaky
    (2, 9),  # full + overlap consistency, overlap
    (5, 5),  # w/o random window and mask, mean eval loss
}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
        }
    )

    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=220)
    ax.axis("off")

    col_widths = [0.22, 0.06, 0.06, 0.06, 0.06, 0.085, 0.095, 0.11, 0.10, 0.11]
    table = ax.table(
        cellText=ROWS,
        colLabels=HEADERS,
        loc="center",
        cellLoc="center",
        colLoc="center",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.2)
    table.scale(1.0, 1.62)

    header_bg = "#f3f0ea"
    stripe_bg = "#fbfaf7"
    edge = "#b8b1a5"
    text = "#1f1f1f"

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(edge)
        cell.set_linewidth(0.6)
        cell.get_text().set_color(text)
        if r == 0:
            cell.set_facecolor(header_bg)
            cell.get_text().set_fontweight("bold")
            cell.set_height(cell.get_height() * 1.18)
        else:
            if r % 2 == 0:
                cell.set_facecolor(stripe_bg)
            if c == 0:
                cell.get_text().set_ha("left")
                cell.PAD = 0.04

    for row_idx, col_idx in BOLD_CELLS:
        table[(row_idx + 1, col_idx)].get_text().set_fontweight("bold")

    fig.text(
        0.5,
        0.952,
        "Table 1. Depth completion ablations.",
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.035,
        "Lower is better for all reported losses and MAE metrics.",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#4c4c4c",
    )

    fig.tight_layout(rect=[0.01, 0.07, 0.99, 0.93])
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Final downscale keeps the layout unchanged while making the figure easier
    # to place in a two-column paper layout.
    with Image.open(OUT) as im:
        new_size = (int(im.width * 2 / 3), int(im.height * 2 / 3))
        im.resize(new_size, Image.Resampling.LANCZOS).save(OUT)

    print(OUT)


if __name__ == "__main__":
    main()
