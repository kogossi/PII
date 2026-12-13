# detector.py
# Детектор: находит на кадре все дорожные знаки и возвращает их рамки.
# Какой это знак, детектор не знает, этим занимается classifier.py.
# Модель ../models/detector.pt сохраняет training/train_detector.ipynb.

import torch
from ultralytics import YOLO

MODEL_PATH = "../models/detector.pt"
CONFIDENCE = 0.4   # рамки, в которых детектор уверен меньше чем на 40%, отбрасываем

# На чём считать. Видеокарту Mac (mps) ultralytics сам не выбирает,
# без этого детектор работал бы на процессоре в 3 раза медленнее.
if torch.backends.mps.is_available():
    DEVICE = "mps"     # видеокарта Mac
elif torch.cuda.is_available():
    DEVICE = "cuda"    # видеокарта NVIDIA
else:
    DEVICE = "cpu"     # процессор

# TODO 1: загрузить модель: model = YOLO(MODEL_PATH)
model = YOLO(MODEL_PATH)


def find_signs(frame):
    """
    frame: кадр из OpenCV, numpy-массив (высота, ширина, 3) в порядке цветов BGR.
           YOLO сам ожидает BGR, поэтому кадр передаём как есть.
    Возвращает список рамок [(x1, y1, x2, y2), ...] в пикселях, числа целые.
    """
    # TODO 2:
    #   results = model(frame, conf=CONFIDENCE, verbose=False)
    #   results[0].boxes.xyxy это тензор размера (число рамок, 4)
    #   .tolist() превращает его в обычный список списков
    #   координаты дробные, переведите в int
    results = model(frame, conf=CONFIDENCE, device=DEVICE, verbose=False)   # ищем знаки на кадре
    boxes = []
    for x1, y1, x2, y2 in results[0].boxes.xyxy.tolist():
        boxes.append((int(x1), int(y1), int(x2), int(y2)))   # дробные координаты -> целые
    return boxes
