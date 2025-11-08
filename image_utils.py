# Pillow-based utility to draw bounding boxes and labels from a dict `label -> [x_min,y_min,x_max,y_max]`
from typing import Dict, List, Union, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

Number = Union[int, float]


def _load_font(size: int = 16) -> ImageFont.FreeTypeFont:
    """Best-effort font loader with fallbacks."""
    # Common fonts to try
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    # Fallback to PIL's default bitmap font
    return ImageFont.load_default()


def draw_bboxes(
    img: Image.Image,
    boxes: Dict[str, List[Number]],
    color: Tuple[int, int, int] = (255, 0, 0),
    thickness: int = 3,
    font_size: int = 16,
    out_path: Optional[Union[str, Path]] = None,
) -> Image.Image:
    """
    Draw bounding boxes with labels below (if space allows) on the image.

    Args:
        image_path: Path to the input image file.
        boxes: Dict mapping label -> [x_min, y_min, x_max, y_max].
        color: RGB color for box/label outline.
        thickness: Rectangle outline width.
        font_size: Font size for labels.
        out_path: If provided, save the annotated image here.

    Returns:
        Annotated PIL Image.
    """
    draw = ImageDraw.Draw(img)
    W, H = img.size
    font = _load_font(font_size)

    for label, coords in boxes.items():
        try:
            x_min, y_min, x_max, y_max = [int(round(float(v))) for v in coords]
        except Exception:
            # Skip invalid entries
            continue
        if len(label) > 60:
            continue
        # Clamp to image bounds
        x_min = max(0, min(W - 1, x_min))
        x_max = max(0, min(W - 1, x_max))
        y_min = max(0, min(H - 1, y_min))
        y_max = max(0, min(H - 1, y_max))
        if x_max <= x_min or y_max <= y_min:
            continue

        # Draw rectangle (Pillow supports width param)
        draw.rectangle([(x_min, y_min), (x_max, y_max)], outline=color, width=thickness)

        # Measure text and decide placement (prefer below the box)
        # Use textbbox for precise measurement if available
        try:
            tb = draw.textbbox((0, 0), label, font=font)
            text_w, text_h = tb[2] - tb[0], tb[3] - tb[1]
        except Exception:
            text_w, text_h = draw.textsize(label, font=font)

        margin = 2
        # Preferred position: below the box
        text_x = max(0, min(W - text_w - 1, x_min))
        text_y = y_max + thickness + margin

        # If below would go out of image, place above the box instead
        if text_y + text_h + margin > H:
            text_y = max(0, y_min - text_h - thickness - margin)

        # Optional: draw a filled background rectangle for readability
        bg_pad = 2
        bg_x0 = max(0, text_x - bg_pad)
        bg_y0 = max(0, text_y - bg_pad)
        bg_x1 = min(W - 1, text_x + text_w + bg_pad)
        bg_y1 = min(H - 1, text_y + text_h + bg_pad)
        draw.rectangle([bg_x0, bg_y0, bg_x1, bg_y1], fill=(0, 0, 0))

        # Draw the text in contrasting color
        draw.text((text_x, text_y), label, fill=(255, 255, 255), font=font)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)

    return img