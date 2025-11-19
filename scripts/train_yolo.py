import argparse
from ultralytics import YOLO
from src.utils.paths import CONFIGS
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("train_yolo")

def main() -> None:
    parser = argparse.ArgumentParser(description="Treino YOLOv8 para detecção de área de estampa.")
    parser.add_argument("--config", type=str, default=str(CONFIGS / "train.yaml"), help="Arquivo YAML com hiperparâmetros")
    parser.add_argument("--data", type=str, default=str(CONFIGS / "data.yaml"), help="Arquivo data.yaml")
    parser.add_argument("--hyp", type=str, default=str(CONFIGS / "hyp_estampas.yaml"), help="Arquivo hyp.yaml")
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    args = parser.parse_args()

    set_global_seed(args.seed)

    logger.info(f"Lendo config de treino: {args.config}")
    import yaml
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_name = cfg.get("model", "yolov8s.pt")
    model = YOLO(model_name)

    logger.info("Iniciando treino...")
    results = model.train(
        data=args.data,
        imgsz=cfg.get("imgsz", 640),
        epochs=cfg.get("epochs", 150),
        batch=cfg.get("batch", 16),
        lr0=cfg.get("lr0", 0.005),
        lrf=cfg.get("lrf", 0.1),
        optimizer=cfg.get("optimizer", "sgd"),
        cos_lr=cfg.get("cos_lr", True),
        patience=cfg.get("patience", 30),
        device=cfg.get("device", 0),
        pretrained=cfg.get("pretrained", True),
        amp=cfg.get("amp", True),
        close_mosaic=cfg.get("close_mosaic", 10)
    )
    logger.info(f"Treino finalizado. Resultados em: {results}")

if __name__ == "__main__":
    main()