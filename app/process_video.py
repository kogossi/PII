# process_video.py
# Обрабатывает всё видео целиком и сохраняет результат в новый файл.
# Запасной вариант для защиты: готовое видео можно просто открыть и показать.
#
# Запуск (из папки app):  python process_video.py

import cv2

from pipeline import process_frame

INPUT_VIDEO = "../videos/input.mp4"
OUTPUT_VIDEO = "../videos/output.mp4"

# TODO 1: открыть видео: video = cv2.VideoCapture(INPUT_VIDEO)
#         узнать fps, ширину и высоту:
#         video.get(cv2.CAP_PROP_FPS), video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)
#         (ширину и высоту перевести в int)

# TODO 2: создать файл для записи:
#         writer = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

# TODO 3: цикл по кадрам:
#         ok, frame = video.read()       ok == False, когда кадры кончились
#         frame, signs = process_frame(frame)   (signs здесь не нужны)
#         writer.write(frame)
#         каждые 100 кадров печатать номер кадра, чтобы видеть, что программа работает

# TODO 4: закрыть файлы: video.release(), writer.release()
