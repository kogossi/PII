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
    Возвращает тот же кадр с нарисованными рамками и названиями знаков.
    """
    # TODO 1: boxes = find_signs(frame)

    # TODO 2: для каждой рамки (x1, y1, x2, y2):
    #   а) Расширить рамку на MARGIN. Детектор даёт рамку впритык к знаку,
    #      а в GTSRB (на нём учился классификатор) вокруг знака есть поля.
    #      Не выйти за края кадра: max(0, ...) и min(ширина или высота кадра, ...).
    #      Размер кадра: height, width = frame.shape[:2]
    #   б) Вырезать: crop = frame[y1:y2, x1:x2]
    #      (в numpy сначала строки, то есть y, потом столбцы, то есть x)
    #   в) OpenCV хранит цвета как BGR, а классификатор учился на RGB:
    #      crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    #   г) name, probability = classify(crop)
    #   д) Если probability >= MIN_PROBABILITY, нарисовать:
    #      cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)              зелёная рамка толщиной 2
    #      cv2.putText(frame, текст, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    #      cv2.putText не умеет русские буквы, поэтому названия классов английские.

    return frame
