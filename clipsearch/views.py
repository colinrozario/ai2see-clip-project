"""Multi-view cropping of a frame for small-object retrieval.

CLIP-style encoders see a ~224-384 px square. A 1920x1080 surveillance frame squeezed
into that loses small objects (a cyclist is ~40 px tall in the source), and the
default center-crop preprocessing would also cut off the left/right 22% of a 16:9 frame.
So each frame is encoded as several square views:

  full   : the whole frame, letterboxed to a square (nothing cropped)
  s1_*   : full-height squares covering the width (2 for 16:9), ~1.8x more pixels per object
  s2_*   : half-height squares (2 rows x 4 cols for 16:9), ~3.6x more pixels per object

Views are generic (derived from the frame geometry only), not tuned to any query.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

VIEW_SETS = {
    "full": ["full"],
    "s1": ["full", "s1"],
    "s2": ["full", "s1", "s2"],
}


def _offsets(total: int, size: int, n: int) -> list[int]:
    if n == 1 or total <= size:
        return [max(0, (total - size) // 2)]
    return [round(i * (total - size) / (n - 1)) for i in range(n)]


def letterbox(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def view_boxes(width: int, height: int, view_set: str) -> list[tuple[str, tuple[int, int, int, int] | None]]:
    """Return [(view_name, box)] where box=(x0,y0,x1,y1); None means letterboxed full frame.

    Each tiling level uses the fewest equal squares that cover the frame, spread evenly
    (so neighbouring tiles overlap when the frame is not an exact multiple of the tile).
    """
    out: list[tuple[str, tuple[int, int, int, int] | None]] = []
    short = min(width, height)
    for lvl in VIEW_SETS[view_set]:
        if lvl == "full":
            out.append(("full", None))
            continue
        size = short if lvl == "s1" else short // 2
        nx = max(1, math.ceil(width / size - 1e-6))
        ny = max(1, math.ceil(height / size - 1e-6))
        for j, y in enumerate(_offsets(height, size, ny)):
            for i, x in enumerate(_offsets(width, size, nx)):
                out.append((f"{lvl}_{j}{i}", (x, y, x + size, y + size)))
    return out


def min_view_px(width: int, height: int, view_set: str) -> int:
    """Side length (source pixels) of the smallest view, which sets the needed decode resolution."""
    levels = VIEW_SETS[view_set]
    short = min(width, height)
    if "s2" in levels:
        return short // 2
    if "s1" in levels:
        return short
    return max(width, height)


def make_views(rgb: np.ndarray, boxes) -> list[Image.Image]:
    img = Image.fromarray(rgb)
    views = []
    for _, box in boxes:
        views.append(letterbox(img) if box is None else img.crop(box))
    return views
