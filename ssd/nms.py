from typing import List, Sequence, Tuple

from .annotation import AnnotationRect

# further imports
from .label_grid import iou


def non_maximum_suppression(
    boxes_scores: Sequence[Tuple[AnnotationRect, float]], threshold: float
) -> List[Tuple[AnnotationRect, float]]:
    """Exercise 6.1
    @param boxes_scores: Sequence of tuples of annotations and scores
    @param threshold: Threshold for NMS

    @return: A list of tuples of the remaining boxes after NMS together with their scores
    """
    available = sorted(boxes_scores, key=lambda x:x[1], reverse=True)

    result = []

    while available:
        best = available.pop(0)
        result.append(best)

        best_box = best[0]
        available = [
            (box, score)
            for box, score in available
            if iou(best_box, box) < threshold
        ]
    return result


# testing
import os
from collections import defaultdict
from PIL import Image, ImageDraw
from .paths import TEST_DIR

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(__file__)

    model_output = os.path.join(BASE_DIR, "model_output.txt")
    images_path = str(TEST_DIR)
    output_path = os.path.join(BASE_DIR, "nms_output")
    iou_threshold = 0.3
    score_threshold = 0.5

    os.makedirs(output_path, exist_ok=True)


    image_detections: dict[str, list[tuple[AnnotationRect, float]]] = defaultdict(list)
    with open(model_output) as f:
        for line in f:
            parts = line.strip().split()
            img_id, x1, y1, x2, y2, score = parts[0], int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), float(parts[5])
            image_detections[img_id].append((AnnotationRect(x1, y1, x2, y2), score))


    for img_id, boxes_scores in image_detections.items():
        filtered = non_maximum_suppression(boxes_scores, threshold=iou_threshold)
        filtered = [(box, score) for box, score in filtered if score > score_threshold]

        img_path = os.path.join(images_path, f"{img_id}.jpg")
        img = Image.open(img_path)
        draw = ImageDraw.Draw(img)

        for box, score in filtered:
            draw.rectangle([box.x1, box.y1, box.x2, box.y2], outline="red", width=2)
            draw.text((max(box.x1, 0), max(box.y1 - 10, 0)), f"{score:.2f}", fill="red")

        out_path = os.path.join(output_path, f"{img_id}_nms.jpg")
        img.save(out_path)