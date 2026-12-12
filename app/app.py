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
    # TODO:
    #   video = cv2.VideoCapture(video_path)
    #   цикл: ok, frame = video.read(); если not ok, выйти из цикла
    #   пропускать кадры, номер которых не делится на FRAME_STEP
    #   result = process_frame(frame)
    #   Gradio показывает картинки в RGB, а у OpenCV BGR:
    #   yield cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    #   после цикла video.release()
    raise NotImplementedError


with gr.Blocks(title="Знаки с видеорегистратора") as demo:
    gr.Markdown("# Распознавание дорожных знаков на видео с регистратора")
    with gr.Row():
        video_input = gr.Video(label="Видео")
        frame_output = gr.Image(label="Результат")
    start_button = gr.Button("Запустить")
    start_button.click(run, inputs=video_input, outputs=frame_output)

demo.launch()
