import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import RESULTS
from validation import validate_models
from windows.test_accuracy import add_validation_arguments, settings

MODEL = "yoloe-26n-seg.pt"


def main():
    parser = argparse.ArgumentParser(
        description="Validacija enega segmentacijskega modela na COCO val2017."
    )
    parser.add_argument(
        "model", nargs="?", default=MODEL, help="Uradne uteži .pt ali poimenovan izvoz .engine."
    )
    add_validation_arguments(parser)
    args = parser.parse_args()
    validate_models([args.model], RESULTS / "single_model_results.csv", args.coco,
                    settings(args.batch))


if __name__ == "__main__":
    main()
