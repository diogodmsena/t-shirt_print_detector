from typing import List, Tuple

def choose_box(
    boxes_xyxy: List[Tuple[float, float, float, float]],
    confidences: List[float],
    strategy: str = "confidence"
) -> int:
    """
    Seleciona o índice da caixa preferida dentre múltiplas detecções.
    Estratégias:
      - "confidence": maior confiança
      - "area": maior área (w*h)
    """
    if not boxes_xyxy:
        return -1

    if strategy == "area":
        areas = []
        for b in boxes_xyxy:
            x1, y1, x2, y2 = b
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            areas.append(area)
        return int(max(range(len(areas)), key=lambda i: areas[i]))

    # default: confidence
    return int(max(range(len(confidences)), key=lambda i: confidences[i]))