import argparse
import shutil
from pathlib import Path
from typing import List
from src.utils.paths import (
    DATASET_SRC, DATASET_YOLO,
    IMAGES_TRAIN, IMAGES_VAL, IMAGES_TEST,
    LABELS_TRAIN, LABELS_VAL, LABELS_TEST
)
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("prepare_dataset")

def find_images(root: Path) -> List[Path]:
    exts = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
    images = []
    for ext in exts:
        images.extend(root.rglob(f"*{ext}"))
    return images

def copy_pair(img_path: Path, labels_src_dirs: List[Path], dst_img: Path, dst_lbl: Path) -> bool:
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    dst_lbl.parent.mkdir(parents=True, exist_ok=True)
    
    # Copia a imagem independentemente
    shutil.copy2(img_path, dst_img)
    
    stem = img_path.stem

    # 1. [NOVO] Procura o label AO LADO da imagem (ex: img.jpg e img.txt na mesma pasta)
    label_alongside = img_path.with_suffix(".txt")
    if label_alongside.exists():
        shutil.copy2(label_alongside, dst_lbl)
        return True

    # 2. [LÓGICA ANTIGA] Procura em --labels_dir ou na raiz DATASET_SRC
    for src_dir in labels_src_dirs:
        cand = src_dir / f"{stem}.txt"
        if cand.exists():
            shutil.copy2(cand, dst_lbl)
            return True
            
    # Se não achar label em lugar nenhum, retorna False
    return False

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara dataset no formato YOLO (train/val/test).")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Proporção de treino")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Proporção de validação")
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    parser.add_argument("--labels_dir", type=str, default="", help="Diretório onde estão .txt no formato YOLO (opcional)")
    args = parser.parse_args()

    set_global_seed(args.seed)

    images = find_images(DATASET_SRC)
    if len(images) == 0:
        logger.error(f"Nenhuma imagem encontrada em {DATASET_SRC}.")
        return

    total = len(images)
    n_train = int(total * args.train_ratio)
    n_val = int(total * args.val_ratio)
    n_test = total - n_train - n_val

    logger.info(f"Total de imagens: {total} (train={n_train}, val={n_val}, test={n_test})")

    # Ordenado e reprodutível
    images = sorted(images, key=lambda p: str(p).lower())

    # Splits
    train_imgs = images[:n_train]
    val_imgs = images[n_train:n_train + n_val]
    test_imgs = images[n_train + n_val:]

    # Fontes de labels (ao lado das imagens ou diretório específico)
    labels_sources = []
    if args.labels_dir:
        labels_sources.append(Path(args.labels_dir))
    # Também tente localizar .txt ao lado da imagem
    labels_sources.append(DATASET_SRC)

    copied = {"train": 0, "val": 0, "test": 0}
    missing_labels = 0

    for img in train_imgs:
        ok = copy_pair(img, labels_sources, IMAGES_TRAIN / img.name, LABELS_TRAIN / f"{img.stem}.txt")
        if ok:
            copied["train"] += 1
        else:
            missing_labels += 1

    for img in val_imgs:
        ok = copy_pair(img, labels_sources, IMAGES_VAL / img.name, LABELS_VAL / f"{img.stem}.txt")
        if ok:
            copied["val"] += 1
        else:
            missing_labels += 1

    for img in test_imgs:
        ok = copy_pair(img, labels_sources, IMAGES_TEST / img.name, LABELS_TEST / f"{img.stem}.txt")
        if ok:
            copied["test"] += 1
        else:
            missing_labels += 1

    logger.info(f"Copiados com label: {copied}. Labels ausentes: {missing_labels}.")
    if missing_labels > 0:
        logger.warning("Existem imagens sem labels. Anote-as e rode novamente o prepare_dataset.py.")

if __name__ == "__main__":
    main()