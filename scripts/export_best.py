import argparse
from ultralytics import YOLO
from src.utils.logger import get_logger

logger = get_logger("export_best")

def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta o melhor modelo para formatos de produção.")
    parser.add_argument("--weights", type=str, default="runs/detect/train/weights/best.pt", help="Checkpoint")
    parser.add_argument("--format", type=str, default="torchscript", choices=["torchscript", "onnx"], help="Formato de exportação")
    args = parser.parse_args()

    model = YOLO(args.weights)
    logger.info(f"Exportando para {args.format}...")
    if args.format == "torchscript":
        model.export(format="torchscript")
    elif args.format == "onnx":
        model.export(format="onnx", opset=12, dynamic=True)
    logger.info("Exportação concluída.")

if __name__ == "__main__":
    main()