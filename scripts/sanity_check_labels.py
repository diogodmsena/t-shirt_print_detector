from pathlib import Path
from src.utils.paths import DATASET_YOLO, IMAGES_TRAIN, LABELS_TRAIN, IMAGES_VAL, LABELS_VAL, IMAGES_TEST, LABELS_TEST
from src.utils.logger import get_logger

logger = get_logger("sanity_check")

def check_split(images_dir: Path, labels_dir: Path) -> int:
    missing = 0
    for img in images_dir.glob("*"):
        if img.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
            continue
        lbl = labels_dir / f"{img.stem}.txt"
        if not lbl.exists():
            logger.warning(f"Label ausente para {img.name} em {labels_dir}")
            missing += 1
        else:
            # Checagem básica de formato
            try:
                txt = lbl.read_text(encoding="utf-8").strip()
                if not txt:
                    logger.warning(f"Label vazio: {lbl}")
                    missing += 1
                else:
                    for line in txt.splitlines():
                        parts = line.split()
                        if len(parts) != 5:
                            logger.warning(f"Linha inválida em {lbl}: {line}")
                            missing += 1
                            break
            except Exception as e:
                logger.warning(f"Erro lendo {lbl}: {e}")
                missing += 1
    return missing

def main() -> None:
    if not DATASET_YOLO.exists():
        logger.error("dataset_yolo não encontrado. Rode scripts/prepare_dataset.py antes.")
        return

    m = 0
    m += check_split(IMAGES_TRAIN, LABELS_TRAIN)
    m += check_split(IMAGES_VAL, LABELS_VAL)
    m += check_split(IMAGES_TEST, LABELS_TEST)

    if m == 0:
        logger.info("Sanity check OK. Todas as labels parecem válidas.")
    else:
        logger.warning(f"Sanity check encontrou {m} problema(s). Ajuste as labels e rode novamente.")

if __name__ == "__main__":
    main()