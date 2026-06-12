from __future__ import annotations

from pathlib import Path
import textwrap
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/file/share/data_jyz/uav/generation_workspace")
OUT = ROOT / "outputs/birmingham/stage2/develop/reviewer_failure_success_figure_v1"
REPORT_FIG = ROOT / "report/figures/reviewer_effect"


CASES: Sequence[dict[str, str]] = [
    {
        "title": "Land Case 1",
        "reason": "Outside-mask changes + unfilled mask pixels",
        "input": "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round06_inputs/inputs/round_next_00_win0013_r01024_02048_c09984_11008_magenta_input.png",
        "fail": "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round06_run/win0013/coastline_extra_00/attempt/cand00/coastline_extra_00_attempt_cand00_magenta_dilate3_seapad32_nb2_00.png",
        "success": "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round06_run/win0013/coastline_extra_00/attempt/cand02/coastline_extra_00_attempt_cand02_magenta_dilate3_seapad32_nb2_00.png",
    },
    {
        "title": "Land Case 2",
        "reason": "Outside-mask changes",
        "input": "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round06_inputs/inputs/round_next_07_win0156_r05120_06144_c04864_05888_magenta_input.png",
        "fail": "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round06_run/win0156/coastline_extra_07/attempt/cand00/coastline_extra_07_attempt_cand00_magenta_dilate3_seapad32_nb2_00.png",
        "success": "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round06_run/win0156/coastline_extra_07/attempt/cand02/coastline_extra_07_attempt_cand02_magenta_dilate3_seapad32_nb2_00.png",
    },
    {
        "title": "River Case 1",
        "reason": "River tone drift",
        "input": "outputs/birmingham/stage2/develop/batch9_all_closed_loop_input_v1/inputs/coastline_extra_02_win0036_r02048_03072_c06400_07424_magenta_dilate3_seapad32_input.png",
        "fail": "outputs/birmingham/stage2/develop/batch9_all_closed_loop_run_v1_local_service/coastline_extra_02/attempt/cand00/coastline_extra_02_attempt_cand00_magenta_dilate3_seapad32_nb2_00.png",
        "success": "outputs/birmingham/stage2/develop/batch9_all_closed_loop_run_v1_local_service/coastline_extra_02/attempt/cand01/coastline_extra_02_attempt_cand01_magenta_dilate3_seapad32_nb2_00.png",
    },
    {
        "title": "River Case 2",
        "reason": "River tone drift",
        "input": "outputs/birmingham/stage2/develop/batch9_all_closed_loop_input_v1/inputs/coastline_extra_06_win0107_r04096_05120_c03328_04352_magenta_dilate3_seapad32_input.png",
        "fail": "outputs/birmingham/stage2/develop/batch9_all_closed_loop_run_v1_local_service/coastline_extra_06/attempt/cand00/coastline_extra_06_attempt_cand00_magenta_dilate3_seapad32_nb2_00.png",
        "success": "outputs/birmingham/stage2/develop/batch9_all_closed_loop_run_v1_local_service/coastline_extra_06/attempt/cand01/coastline_extra_06_attempt_cand01_magenta_dilate3_seapad32_nb2_00.png",
    },
    {
        "title": "Sea Case 1",
        "reason": "Shoreline discontinuity",
        "input": "outputs/birmingham/stage2/develop/sea_batch_inputs_mainline_v2/inputs/round_next_06_win0417_r03072_04096_c12544_13568_magenta_input.png",
        "fail": "outputs/birmingham/stage2/develop/sea_batch_run_mainline_v2/win0417/coastline_extra_06/attempt/cand00/coastline_extra_06_attempt_cand00_magenta_dilate3_seapad32_nb2_00.png",
        "success": "outputs/birmingham/stage2/develop/sea_batch_run_mainline_v2/win0417/coastline_extra_06/attempt/cand01/coastline_extra_06_attempt_cand01_magenta_dilate3_seapad32_nb2_00.png",
    },
    {
        "title": "Sea Case 2",
        "reason": "Outside-mask changes",
        "input": "outputs/birmingham/stage2/develop/sea_outer_bfs_loop_mainline_v1_round07_inputs/inputs/round_next_04_win0515_r11520_12544_c02560_03584_magenta_input.png",
        "fail": "outputs/birmingham/stage2/develop/sea_outer_bfs_loop_mainline_v1_round07_run/win0515/coastline_extra_04/attempt/cand00/coastline_extra_04_attempt_cand00_magenta_dilate3_seapad32_nb2_00.png",
        "success": "outputs/birmingham/stage2/develop/sea_outer_bfs_loop_mainline_v1_round07_run/win0515/coastline_extra_04/attempt/cand02/coastline_extra_04_attempt_cand02_magenta_dilate3_seapad32_nb2_00.png",
    },
    {
        "title": "Sea Case 3",
        "reason": "Shoreline discontinuity",
        "input": "outputs/birmingham/stage2/develop/sea_batch_inputs_mainline_v2/inputs/round_next_14_win0446_r02816_03840_c02816_03840_magenta_input.png",
        "fail": "outputs/birmingham/stage2/develop/sea_batch_run_mainline_v2/win0446/coastline_extra_14/attempt/cand00/coastline_extra_14_attempt_cand00_magenta_dilate3_seapad32_nb2_00.png",
        "success": "outputs/birmingham/stage2/develop/sea_batch_run_mainline_v2/win0446/coastline_extra_14/attempt/cand02/coastline_extra_14_attempt_cand02_magenta_dilate3_seapad32_nb2_00.png",
    },
]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
    ]:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def fit_crop(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    src_w, src_h = img.size
    dst_w, dst_h = size
    src_ratio = src_w / src_h
    dst_ratio = dst_w / dst_h
    if src_ratio > dst_ratio:
        crop_w = int(src_h * dst_ratio)
        x0 = (src_w - crop_w) // 2
        img = img.crop((x0, 0, x0 + crop_w, src_h))
    else:
        crop_h = int(src_w / dst_ratio)
        y0 = (src_h - crop_h) // 2
        img = img.crop((0, y0, src_w, y0 + crop_h))
    return img.resize(size, Image.Resampling.LANCZOS)


def draw_centered_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill, spacing: int = 4) -> None:
    bbox = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=spacing)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = box[0] + (box[2] - box[0] - tw) // 2
    y = box[1] + (box[3] - box[1] - th) // 2
    draw.multiline_text((x, y), text, font=font, fill=fill, align="center", spacing=spacing)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> str:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join(current + [word])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if current and (bbox[2] - bbox[0]) > max_width:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return "\n".join(lines)


def add_panel_border(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int) -> None:
    draw.rounded_rectangle((x, y, x + w, y + h), radius=6, outline=(210, 210, 210), width=2)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_FIG.mkdir(parents=True, exist_ok=True)

    tile_w = 390
    tile_h = 390
    reason_h = 70
    col_gap = 16
    row_gap = 18
    left_w = 150
    header_h = 64
    margin = 16

    cols = len(CASES)
    canvas_w = margin + left_w + cols * tile_w + (cols - 1) * col_gap + margin
    canvas_h = (
        margin
        + header_h
        + row_gap
        + tile_h
        + row_gap
        + reason_h
        + tile_h
        + row_gap
        + tile_h
        + margin
    )
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    font_col = load_font(28)
    font_row = load_font(28)
    font_reason = load_font(20)

    x0 = margin + left_w
    y_header = margin
    y_input = y_header + header_h + row_gap
    y_fail_label = y_input + tile_h + row_gap
    y_fail = y_fail_label + reason_h
    y_succ = y_fail + tile_h + row_gap

    row_boxes = [
        (margin, y_input, margin + left_w - 20, y_input + tile_h),
        (margin, y_fail_label, margin + left_w - 20, y_fail + tile_h),
        (margin, y_succ, margin + left_w - 20, y_succ + tile_h),
    ]
    row_names = ["Input", "Rejected\ncand00", "Accepted\nraw"]
    for box, name in zip(row_boxes, row_names):
        draw_centered_text(draw, box, name, font_row, (25, 25, 25))

    for i, case in enumerate(CASES):
        x = x0 + i * (tile_w + col_gap)
        draw_centered_text(draw, (x, y_header, x + tile_w, y_header + header_h), case["title"], font_col, (20, 20, 20))

        input_im = fit_crop(Image.open(ROOT / case["input"]).convert("RGB"), (tile_w, tile_h))
        fail_im = fit_crop(Image.open(ROOT / case["fail"]).convert("RGB"), (tile_w, tile_h))
        succ_im = fit_crop(Image.open(ROOT / case["success"]).convert("RGB"), (tile_w, tile_h))

        canvas.paste(input_im, (x, y_input))
        canvas.paste(fail_im, (x, y_fail))
        canvas.paste(succ_im, (x, y_succ))
        add_panel_border(draw, x, y_input, tile_w, tile_h)
        add_panel_border(draw, x, y_fail, tile_w, tile_h)
        add_panel_border(draw, x, y_succ, tile_w, tile_h)

        reason_text = wrap_text(draw, case["reason"], font_reason, tile_w - 24)
        draw.rounded_rectangle((x, y_fail_label, x + tile_w, y_fail_label + reason_h), radius=8, fill=(247, 240, 240))
        draw_centered_text(draw, (x + 10, y_fail_label + 4, x + tile_w - 10, y_fail_label + reason_h - 4), reason_text, font_reason, (130, 33, 33))

    png_path = OUT / "reviewer_failure_success_cases.png"
    pdf_path = OUT / "reviewer_failure_success_cases.pdf"
    canvas.save(png_path, dpi=(300, 300))
    canvas.save(pdf_path, resolution=300)

    report_png = REPORT_FIG / png_path.name
    report_pdf = REPORT_FIG / pdf_path.name
    canvas.save(report_png, dpi=(300, 300))
    canvas.save(report_pdf, resolution=300)

    print(png_path)
    print(pdf_path)
    print(report_png)
    print(report_pdf)


if __name__ == "__main__":
    main()
