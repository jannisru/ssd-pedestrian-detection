#!/usr/bin/env python3
"""visualize_detections.py — draw detection boxes onto images.

Overlays the boxes from a detections file (the format ``ssd/train.py`` writes for
the test split) onto the corresponding images and saves annotated copies. This is
the tool used to produce the demo/portfolio visuals.

No images are bundled with this repository (the dataset is course-provided; see
``scripts/get_data.sh`` for why). You supply your own images and a detections
file, and this script renders them locally.

Detections file format — one detection per line, space-separated::

    <image_id> <x1> <y1> <x2> <y2> <score>

matching the whole-body **person** boxes ``ssd/train.py`` exports. Each
``<image_id>`` is expected to have a matching ``<image_id>.jpg`` under the images
directory.

Usage
-----
    # default: images from $MMP_DATA_ROOT/test, score >= 0.5, output ./demo
    python scripts/visualize_detections.py --dets test_detections_bbr.txt

    # explicit paths, higher threshold, only the first 6 images
    python scripts/visualize_detections.py \
        --dets  test_detections_bbr.txt \
        --images /path/to/test \
        --score 0.7 --limit 6 --out demo/

    # only specific image ids
    python scripts/visualize_detections.py \
        --dets test_detections_bbr.txt --ids 02242016 02244010
"""

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont


# Data-root resolution mirrors ssd/paths.py so the script runs standalone
# (``python scripts/visualize_detections.py``) without installing the package.
DATA_ROOT = Path(
    os.environ.get(
        "MMP_DATA_ROOT",
        Path(__file__).resolve().parent.parent / "data",
    )
)
DEFAULT_IMAGES_DIR = DATA_ROOT / "test"


def parse_detections(dets_path, score_threshold):
    """Group detections by image id, keeping only boxes at or above the score.

    Returns ``{image_id: [(x1, y1, x2, y2, score), ...]}`` with each image's
    boxes sorted by descending score.
    """
    by_image = defaultdict(list)
    with open(dets_path) as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(
                    f"{dets_path}:{lineno}: expected 6 fields "
                    f"'<id> <x1> <y1> <x2> <y2> <score>', got {len(parts)}"
                )
            image_id = parts[0]
            x1, y1, x2, y2, score = (float(v) for v in parts[1:])
            if score >= score_threshold:
                by_image[image_id].append((x1, y1, x2, y2, score))

    for boxes in by_image.values():
        boxes.sort(key=lambda b: b[4], reverse=True)
    return by_image


def draw_boxes(image, boxes, max_boxes=None):
    """Draw person boxes (with score labels) onto a copy of ``image``."""
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    color = ImageColor.getrgb("#00e5a0")  # high-contrast on most photos
    try:
        font = ImageFont.load_default()
    except Exception:  # pragma: no cover - font is always available in practice
        font = None

    w, h = canvas.size
    line_width = max(2, round(min(w, h) / 250))

    if max_boxes is not None:
        boxes = boxes[:max_boxes]

    for x1, y1, x2, y2, score in boxes:
        # Boxes can extend past the image (the regressor is unclamped); clip
        # to the visible area so the outline stays on-canvas.
        cx1 = min(max(x1, 0), w - 1)
        cy1 = min(max(y1, 0), h - 1)
        cx2 = min(max(x2, 0), w - 1)
        cy2 = min(max(y2, 0), h - 1)
        draw.rectangle([cx1, cy1, cx2, cy2], outline=color, width=line_width)

        label = f"{score:.2f}"
        ty = cy1 - 12 if cy1 - 12 >= 0 else cy1 + 1
        draw.text((cx1 + 2, ty), label, fill=color, font=font)

    return canvas


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Overlay person-detection boxes onto their images.",
    )
    parser.add_argument(
        "--dets", required=True,
        help="detections file: '<id> <x1> <y1> <x2> <y2> <score>' per line",
    )
    parser.add_argument(
        "--images", default=str(DEFAULT_IMAGES_DIR),
        help=f"directory of <id>.jpg images (default: {DEFAULT_IMAGES_DIR})",
    )
    parser.add_argument(
        "--score", type=float, default=0.5,
        help="minimum detection score to draw (default: 0.5)",
    )
    parser.add_argument(
        "--out", default="demo",
        help="output directory for annotated images (default: ./demo)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="render at most this many images (default: all with a box)",
    )
    parser.add_argument(
        "--max-boxes", type=int, default=None,
        help="draw at most this many (highest-scoring) boxes per image",
    )
    parser.add_argument(
        "--ids", nargs="+", default=None,
        help="only render these image ids (default: all in the detections file)",
    )
    args = parser.parse_args(argv)

    images_dir = Path(args.images)
    if not images_dir.is_dir():
        parser.error(
            f"images directory not found: {images_dir}\n"
            f"Supply your own images (see scripts/get_data.sh) or pass --images."
        )

    by_image = parse_detections(args.dets, args.score)
    if not by_image:
        print(f"No detections at score >= {args.score} in {args.dets}.")
        return 1

    wanted = args.ids if args.ids is not None else sorted(by_image)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rendered = 0
    missing = 0
    for image_id in wanted:
        boxes = by_image.get(image_id)
        if not boxes:
            continue
        img_path = images_dir / f"{image_id}.jpg"
        if not img_path.exists():
            missing += 1
            continue
        with Image.open(img_path) as img:
            annotated = draw_boxes(img, boxes, max_boxes=args.max_boxes)
        out_path = out_dir / f"{image_id}_det.jpg"
        annotated.save(out_path, quality=90)
        rendered += 1
        print(f"  {out_path}  ({len(boxes)} box(es))")
        if args.limit is not None and rendered >= args.limit:
            break

    print(f"\nRendered {rendered} image(s) to {out_dir}/ (score >= {args.score}).")
    if missing:
        print(f"Skipped {missing} id(s) with no matching .jpg under {images_dir}.")
    return 0 if rendered else 1


if __name__ == "__main__":
    sys.exit(main())
