import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import COCO, RESULTS
from models import MODELS
from validation import validate_models

IMGSZ = 640
BATCH = 4
DEVICE = 0
CONF = 0.001
IOU = 0.7
HALF = False
WORKERS = 0
MAX_DET = 300
SEED = 42


def settings(batch):
    return dict(
        imgsz=IMGSZ,
        batch=batch,
        device=DEVICE,
        conf=CONF,
        iou=IOU,
        half=HALF,
        workers=WORKERS,
        max_det=MAX_DET,
        seed=SEED,
    )


def add_validation_arguments(parser):
    parser.add_argument("--batch", type=int, default=BATCH, help="Velikost paketa za PyTorch.")
    parser.add_argument("--coco", type=Path, default=COCO, help="Korenska mapa COCO.")


def main():
    parser = argparse.ArgumentParser(
        description="Validacija vseh segmentacijskih modelov na COCO val2017."
    )
    add_validation_arguments(parser)
    args = parser.parse_args()
    validate_models(MODELS, RESULTS / "accuracy_rtx3070ti.csv", args.coco, settings(args.batch))


if __name__ == "__main__":
    main()
