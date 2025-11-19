import argparse
from pathlib import Path
from ultralytics import YOLO
from src.utils.logger import get_logger

logger = get_logger("grid_search_infer")

def main() -> None:
    parser = argparse.ArgumentParser(description="Varre conf/iou em um diretório de validação para calibrar inferência.")
    parser.add_argument("--weights", type=str, default="runs/detect/train/weights/best.pt")
    parser.add_argument("--images_dir", type=str, default="dataset_yolo/images/val")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    images = []
    for p in Path(args.images_dir).glob("*"):
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
            images.append(str(p))

    if not images:
        logger.warning("Nenhuma imagem encontrada para validação rápida.")
        return

    model = YOLO(args.weights)

    best_cfg = None
    best_count = -1

    for conf in [0.15, 0.2, 0.25, 0.3, 0.35]:
        for iou in [0.45, 0.5, 0.55, 0.6, 0.65]:
            detections = 0
            for img in images:
                res = model.predict(source=img, conf=conf, iou=iou, imgsz=args.imgsz, verbose=False)
                if res and len(res) > 0:
                    r = res[0]
                    if r.boxes and r.boxes.xyxy.shape[0] > 0:
                        detections += 1
            logger.info(f"conf={conf:.2f}, iou={iou:.2f} => imagens com detecção: {detections}/{len(images)}")
            if detections > best_count:
                best_count = detections
                best_cfg = (conf, iou)

    if best_cfg:
        logger.info(f"Melhor par: conf={best_cfg[0]:.2f}, iou={best_cfg[1]:.2f} (detecções={best_count}/{len(images)})")
    else:
        logger.info("Nenhuma configuração produziu detecções nas imagens fornecidas.")

if __name__ == "__main__":
    main()