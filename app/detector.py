# detector.py
# Детектор: находит на кадре все дорожные знаки и возвращает их рамки.
# Какой это знак, детектор не знает, этим занимается classifier.py.
# Модель ../models/detector.pt сохраняет training/train_detector.ipynb.

from ultralytics import YOLO

MODEL_PATH = "../models/detector.pt"
CONFIDENCE = 0.4   # рамки, в которых детектор уверен меньше чем на 40%, отбрасываем

# TODO 1: загрузить модель: model = YOLO(MODEL_PATH)
model = None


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
    raise NotImplementedError
