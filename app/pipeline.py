# pipeline.py
# Соединяет детектор и классификатор: обрабатывает один кадр видео.
#
#   кадр -> find_signs -> рамки -> вырезать каждую -> classify -> нарисовать рамку и подпись

import cv2
from PIL import Image

from classifier import classify
from detector import find_signs

MIN_PROBABILITY = 0.6   # если классификатор уверен меньше, знак не подписываем
MARGIN = 0.1            # насколько расширить рамку перед вырезанием (10% с каждой стороны)


def process_frame(frame):
    """
    frame: кадр из OpenCV (numpy, BGR).
    Возвращает тот же кадр с нарисованными рамками и список найденных знаков:
    [(название, уверенность, ширина рамки в пикселях), ...]
    """
    height, width = frame.shape[:2]                 # размер кадра
    signs = []                                      # знаки на этом кадре

    for x1, y1, x2, y2 in find_signs(frame):        # все знаки на кадре
        # а) расширяем рамку на 10% с каждой стороны, не выходя за края
        dx = int((x2 - x1) * MARGIN)
        dy = int((y2 - y1) * MARGIN)
        x1 = max(0, x1 - dx)
        y1 = max(0, y1 - dy)
        x2 = min(width, x2 + dx)
        y2 = min(height, y2 + dy)

        # б) вырезаем знак: сначала строки (y), потом столбцы (x)
        crop = frame[y1:y2, x1:x2]

        # в) BGR -> RGB и в картинку PIL, как ждёт классификатор
        crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        # г) какой это знак
        name, probability = classify(crop)

        # д) рисуем, только если классификатор уверен
        if probability >= MIN_PROBABILITY:
            signs.append((name, probability, x2 - x1))   # запоминаем для списка и озвучки
            text = f"{name} {probability:.0%}"      # например "Yield 98%"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    return frame, signs
