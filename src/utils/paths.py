from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIGS = ROOT / "configs"
DATASET_SRC = ROOT / "dataset_treinamento"
DATASET_YOLO = ROOT / "dataset_yolo"

IMAGES_TRAIN = DATASET_YOLO / "images" / "train"
IMAGES_VAL = DATASET_YOLO / "images" / "val"
IMAGES_TEST = DATASET_YOLO / "images" / "test"

LABELS_TRAIN = DATASET_YOLO / "labels" / "train"
LABELS_VAL = DATASET_YOLO / "labels" / "val"
LABELS_TEST = DATASET_YOLO / "labels" / "test"

RUNS = ROOT / "runs"