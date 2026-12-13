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
if not os.path.exists(GTSDB_FOLDER):
    download_and_extract_archive(URL, download_root=RAW_FOLDER)




# Шаг 2. Прочитать gt.txt. Каждая строка выглядит так:
boxes = {}

with open(GTSDB_FOLDER + "/gt.txt") as file:
    for line in file:
        parts = line.strip().split(";")
        name = parts[0]
        x1, y1, x2, y2 = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
        if name not in boxes:
            boxes[name] = []
        boxes[name].append((x1, y1, x2, y2))
        


# Шаг 3. Для каждого из 900 кадров (номера 0..899):
for i in range(900):
    number = f"{i:05d}"                      # 7 -> "00007"
    split = "train" if i < TRAIN_COUNT else "val"

    # папки для картинок и подписей
    images_folder = f"{OUT_FOLDER}/images/{split}"
    labels_folder = f"{OUT_FOLDER}/labels/{split}"
    os.makedirs(images_folder, exist_ok=True)
    os.makedirs(labels_folder, exist_ok=True)

    # картинка: открываем .ppm, сохраняем .jpg
    picture = Image.open(f"{GTSDB_FOLDER}/{number}.ppm")
    picture.save(f"{images_folder}/{number}.jpg")

    # подписи: по строке на каждый знак этого кадра
    with open(f"{labels_folder}/{number}.txt", "w") as file:
        for x1, y1, x2, y2 in boxes.get(number + ".ppm", []):
            cx = (x1 + x2) / 2 / IMG_W
            cy = (y1 + y2) / 2 / IMG_H
            w = (x2 - x1) / IMG_W
            h = (y2 - y1) / IMG_H
            file.write(f"0 {cx} {cy} {w} {h}\n")


# Шаг 4. Записать файл dataset.yaml. Путь в нём должен быть полным (абсолютным).
DATASET_YAML = """path: {path}
train: images/train
val: images/val
names:
  0: sign
"""
with open(OUT_FOLDER + "/dataset.yaml", "w") as file:
    file.write(DATASET_YAML.format(path=os.path.abspath(OUT_FOLDER)))


# Шаг 5. Проверка: напечатать, сколько картинок и рамок получилось в train и val.
# считаем картинки и знаки в train и val
for split in ["train", "val"]:
    pictures = os.listdir(f"{OUT_FOLDER}/images/{split}")    # список картинок
    signs = 0
    for name in os.listdir(f"{OUT_FOLDER}/labels/{split}"):  # перебираем файлы подписей
        with open(f"{OUT_FOLDER}/labels/{split}/{name}") as file:
            signs += len(file.readlines())                   # одна строка = один знак
    print(split, "картинок:", len(pictures), "знаков:", signs)
