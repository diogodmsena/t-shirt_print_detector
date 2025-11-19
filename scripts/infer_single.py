import argparse
from ultralytics import YOLO
import cv2
from src.postprocess.select_box import choose_box
from src.utils.logger import get_logger

logger = get_logger("infer_single")

def main() -> None:
    parser = argparse.ArgumentParser(description="Inferência em uma única imagem com seleção de caixa.")
    parser.add_argument("--weights", type=str, default="runs/detect/train/weights/best.pt", help="Checkpoint")
    parser.add_argument("--image", type=str, required=True, help="Caminho da imagem")
    parser.add_argument("--conf", type=float, default=0.25, help="Confiança mínima")
    parser.add_argument("--iou", type=float, default=0.5, help="IOU para NMS")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamanho da imagem")
    parser.add_argument("--strategy", type=str, default="confidence", choices=["confidence", "area"], help="Estratégia de seleção")
    args = parser.parse_args()

    model = YOLO(args.weights)
    results = model.predict(source=args.image, conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False)

    if not results or len(results) == 0:
        logger.warning("Nenhuma detecção retornada.")
        return

    r = results[0]
    boxes = []
    confs = []
    for b in r.boxes:
        xyxy = b.xyxy[0].tolist()
        boxes.append((xyxy[0], xyxy[1], xyxy[2], xyxy[3]))
        confs.append(float(b.conf[0].item()))

    idx = choose_box(boxes, confs, strategy=args.strategy)
    if idx < 0:
        logger.info("Sem caixas válidas.")
        return

    x1, y1, x2, y2 = boxes[idx]
    logger.info(f"Caixa escolhida: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}) conf={confs[idx]:.3f}")

    img = cv2.imread(args.image)
    if img is None:
        logger.warning("Falha ao carregar a imagem para visualização.")
        return
    x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
    cv2.rectangle(img, (x1i, y1i), (x2i, y2i), (0, 255, 0), 2)
    cv2.imshow("Detecção de Estampa", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()