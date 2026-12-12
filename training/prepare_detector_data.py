# prepare_detector_data.py
# Готовит данные для обучения детектора (YOLO).
#
# Детектор должен научиться находить, ГДЕ на кадре знак (рамка), а не какой это знак.
# Для этого нужен датасет GTSDB: 900 кадров 1360x800 с немецких дорог,
# для каждого кадра в файле gt.txt записаны рамки знаков.
#
# YOLO хочет данные в своём формате:
#   gtsdb_yolo/images/train/00000.jpg      картинка
#   gtsdb_yolo/labels/train/00000.txt      рамки этой картинки, по строке на знак: "класс cx cy w h"
#   gtsdb_yolo/dataset.yaml                где лежат картинки и как называются классы
# cx, cy это центр рамки, w, h это её ширина и высота. Все четыре числа делятся
# на размер кадра, то есть лежат от 0 до 1.
#
# Запуск (из папки training):  python prepare_detector_data.py

import os

import certifi
from PIL import Image
from torchvision.datasets.utils import download_and_extract_archive

os.environ["SSL_CERT_FILE"] = certifi.where()  # чтобы Python на Mac мог скачивать по https

URL = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip"
RAW_FOLDER = "../data/gtsdb"                      # сюда распакуется архив
GTSDB_FOLDER = "../data/gtsdb/FullIJCNN2013"      # тут лежат 00000.ppm ... 00899.ppm и gt.txt
OUT_FOLDER = "../data/gtsdb_yolo"                 # сюда пишем данные в формате YOLO
IMG_W, IMG_H = 1360, 800                          # размер всех кадров GTSDB
TRAIN_COUNT = 600                                 # первые 600 кадров для обучения, остальные 300 для проверки

# Шаг 1. Скачать и распаковать архив (1,6 ГБ), если его ещё нет.
# TODO: если папки GTSDB_FOLDER нет (os.path.exists), вызвать
#       download_and_extract_archive(URL, download_root=RAW_FOLDER)


# Шаг 2. Прочитать gt.txt. Каждая строка выглядит так:
#     00000.ppm;774;411;815;446;11
#     имя файла; x1; y1; x2; y2; номер класса
# (x1, y1) это левый верхний угол рамки, (x2, y2) правый нижний, в пикселях.
# Номер класса нам не нужен: у детектора один класс "знак".
# TODO: собрать словарь boxes: имя файла -> список рамок [(x1, y1, x2, y2), ...]
#       Подсказка: line.strip().split(";"), числа перевести через int()
boxes = {}


# Шаг 3. Для каждого из 900 кадров (номера 0..899):
# TODO:
#   - имя файла: f"{i:05d}.ppm"  (0 -> "00000.ppm")
#   - split = "train", если i < TRAIN_COUNT, иначе "val"
#   - создать папки OUT_FOLDER/images/<split> и OUT_FOLDER/labels/<split>  (os.makedirs(..., exist_ok=True))
#   - открыть .ppm через Image.open и сохранить как .jpg в images/<split>
#     (YOLO не читает формат .ppm)
#   - создать labels/<split>/<номер>.txt и для каждой рамки этого кадра записать строку
#       "0 cx cy w h"
#     где cx = (x1 + x2) / 2 / IMG_W,  cy = (y1 + y2) / 2 / IMG_H,
#         w = (x2 - x1) / IMG_W,       h = (y2 - y1) / IMG_H
#     Если на кадре нет знаков, файл всё равно создать, просто пустым.


# Шаг 4. Записать файл dataset.yaml. Путь в нём должен быть полным (абсолютным).
DATASET_YAML = """path: {path}
train: images/train
val: images/val
names:
  0: sign
"""
# TODO: открыть OUT_FOLDER/dataset.yaml на запись и записать
#       DATASET_YAML.format(path=os.path.abspath(OUT_FOLDER))


# Шаг 5. Проверка: напечатать, сколько картинок и рамок получилось в train и val.
# TODO
