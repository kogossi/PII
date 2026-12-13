# app.py
# Веб-приложение: загружаем видео с регистратора, и оно проигрывается
# с рамками вокруг найденных знаков и их названиями.
#
# Запуск (из папки app):  python app.py
# Потом открыть в браузере http://127.0.0.1:7860

import cv2
import gradio as gr

from pipeline import process_frame

FRAME_STEP = 2   # обрабатываем каждый 2-й кадр, чтобы успевать в реальном времени


def run(video_path):
    """
    video_path: путь к загруженному видео (Gradio передаёт строку).
    Это генератор: вместо return он делает yield для каждого кадра,
    и Gradio сразу показывает этот кадр на странице.
    """
    video = cv2.VideoCapture(video_path)   # открываем видео
    frame_number = 0
    while True:
        ok, frame = video.read()            # читаем следующий кадр
        if not ok:                          # кадры закончились
            break
        frame_number += 1
        if frame_number % FRAME_STEP != 0:  # пропускаем лишние кадры
            continue
        result = process_frame(frame)       # рамки и подписи знаков
        # у OpenCV цвета BGR, а Gradio ждёт RGB
        yield cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    video.release()                         # закрываем видео


with gr.Blocks(title="Знаки с видеорегистратора") as demo:
    gr.Markdown("# Распознавание дорожных знаков на видео с регистратора")
    with gr.Row():
        video_input = gr.Video(label="Видео")
        frame_output = gr.Image(label="Результат")
    start_button = gr.Button("Запустить")
    start_button.click(run, inputs=video_input, outputs=frame_output)

demo.launch()
