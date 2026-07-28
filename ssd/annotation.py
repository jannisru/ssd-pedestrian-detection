from typing import List
import numpy as np

# further Imports for Exercise 3.1c
import os
from PIL import Image, ImageDraw


class AnnotationRect:
    """Exercise 3.1"""

    def __init__(self, x1, y1, x2, y2):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2


    def area(self):
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def __array__(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2])

    @staticmethod
    def fromarray(arr: np.ndarray):
        return AnnotationRect(arr[0], arr[1], arr[2], arr[3])


def read_groundtruth_file(path: str) -> List[AnnotationRect]:
    """Exercise 3.1b"""
    rects = []

    with open(path, "r") as file:
        for line in file:
            values = line.strip().split()

            x1 = float(values[0])
            y1 = float(values[1])
            x2 = float(values[2])
            y2 = float(values[3])

            rects.append(AnnotationRect(x1, y1, x2, y2))

    return rects


# put your solution for exercise 3.1c wherever you deem it right
PATH = "data/train"

def max_annotations(way):
    max_len = 0
    path_max_len = None
    image_path_max_len = None
    rects_max_len = None

    for filename in os.listdir(way):
        if filename.endswith(".gt_data.txt"):
            path = way + "/" + filename
            rects = read_groundtruth_file(path)

            if len(rects) > max_len:
                max_len = len(rects)
                path_max_len = path
                rects_max_len = rects

                image_filename = filename.replace(".gt_data.txt", ".jpg")
                image_path_max_len = way + "/" + image_filename

    if rects_max_len is None or image_path_max_len is None: # to eleminate Pylance warning in "for rect in rects_max_len"
        raise ValueError("No groundtruth files found.")

    print("Max. number of annotations:", max_len)
    print("Groundtruth file:", path_max_len)
    print("Image file:", image_path_max_len)

    img = Image.open(image_path_max_len)
    
    """
    References for the following code:
    https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html#PIL.ImageDraw.ImageDraw.rectangle
    https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html#PIL.ImageDraw.Draw
    """
    draw = ImageDraw.Draw(img) 
    

    for rect in rects_max_len:
        draw.rectangle( 
            [rect.x1, rect.y1, rect.x2, rect.y2],
            outline="red",
            width=3
        )

    img.show()
    img.save("max_annotations.jpg")
