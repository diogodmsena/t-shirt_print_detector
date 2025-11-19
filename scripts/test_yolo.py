import argparse
from ultralytics import YOLO
from src.utils.logger import get_logger

logger = get_logger("test_yolo")

def main() -> None:
    parser = argparse.ArgumentParser(description="Avaliação final no conjunto de teste.")
    parser.add_argument("--weights", type=str, default="runs/detect/train/weights/best.pt", help="Caminho para o checkpoint")
    parser.add_argument("--data", type=str, default="configs/data.yaml", help="data.yaml")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamanho da imagem")
    args = parser.parse_args()

    model = YOLO(args.weights)
    logger.info("Executando avaliação em TEST...")
    # Ultralytics usa o data.yaml que inclui 'test'; validação com split test
    results = model.val(data=args.data, imgsz=args.imgsz, split="test", plots=True)

if __name__ == "__main__":
    main()