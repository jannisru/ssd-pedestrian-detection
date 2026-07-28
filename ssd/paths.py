"""Central data-root configuration.

The dataset is not shipped with the repository. By default it is expected at
``<repo>/data/{train,val,test}``; override the location with the ``MMP_DATA_ROOT``
environment variable (e.g. when training on a GPU box with the data elsewhere).
"""

import os
from pathlib import Path

DATA_ROOT = Path(
    os.environ.get(
        "MMP_DATA_ROOT",
        Path(__file__).resolve().parent.parent / "data",  # <repo>/data
    )
)

TRAIN_DIR = DATA_ROOT / "train"
VAL_DIR = DATA_ROOT / "val"
TEST_DIR = DATA_ROOT / "test"
