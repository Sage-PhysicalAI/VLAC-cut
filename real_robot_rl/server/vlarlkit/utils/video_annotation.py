from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_annotation_font(
    size: int,
    font_path: str | Path | None = None,
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        font_path,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            return ImageFont.truetype(str(candidate), size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_width: int,
    max_lines: int,
) -> list[str]:
    text = " ".join(str(text).split())
    if not text:
        return []

    lines: list[str] = []
    remaining = text
    while remaining and len(lines) < max_lines:
        best = ""
        split_at = 0
        for index in range(1, len(remaining) + 1):
            candidate = remaining[:index]
            width = draw.textbbox((0, 0), candidate, font=font)[2]
            if width > max_width:
                break
            best = candidate
            split_at = index
        if not best:
            best = remaining[0]
            split_at = 1
        if split_at < len(remaining):
            word_break = best.rfind(" ")
            if word_break > 0:
                best = best[:word_break]
                split_at = word_break + 1
        lines.append(best.rstrip())
        remaining = remaining[split_at:].lstrip()

    if remaining:
        ellipsis = "..."
        last = lines[-1]
        while last and draw.textbbox((0, 0), last + ellipsis, font=font)[2] > max_width:
            last = last[:-1]
        lines[-1] = last.rstrip() + ellipsis
    return lines


def add_task_banner(
    frame: np.ndarray,
    task_description: str | None,
    *,
    font_path: str | Path | None = None,
) -> np.ndarray:
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    font = load_annotation_font(max(14, image.height // 28), font_path)
    task = str(task_description).strip() if task_description else "unavailable"
    margin = max(8, image.width // 80)
    lines = wrap_text(
        draw,
        f"Task: {task}",
        font=font,
        max_width=image.width - 2 * margin,
        max_lines=2,
    )
    line_height = max(font.getbbox("Ag")[3] - font.getbbox("Ag")[1], 14) + 4
    banner_height = len(lines) * line_height + 2 * margin
    top = max(0, image.height - banner_height)
    draw.rectangle((0, top, image.width, image.height), fill=(0, 0, 0, 180))
    for index, line in enumerate(lines):
        draw.text(
            (margin, top + margin + index * line_height),
            line,
            font=font,
            fill=(255, 255, 255, 255),
        )
    return np.asarray(image)
