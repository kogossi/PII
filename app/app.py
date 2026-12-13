# app.py
# Веб-приложение: загружаем видео с регистратора, и оно проигрывается
# с рамками вокруг найденных знаков и их названиями.
#
# Запуск (из папки app):  python app.py
# Потом открыть в браузере http://127.0.0.1:7860

import base64
import json
import time

import cv2
import gradio as gr

from classifier import class_names
from pipeline import process_frame

# Озвучиваем знак, только когда уверены, что он правильный:
SPEAK_PROBABILITY = 0.9   # классификатор уверен хотя бы на 90% (рисуем рамку уже от 60%)
MIN_SIZE = 30             # знак шириной хотя бы 30 пикселей, то есть уже близко
CONFIRM_FRAMES = 2        # и одинаковый ответ 2 обработанных кадра подряд
GONE_AFTER = 2            # знак считается пропавшим, если его не видно 2 секунды.
                          # Пока знак виден, второй раз его не называем,
                          # а после того как пропал и появился снова, назовём ещё раз

# Озвучка: для каждого из 43 знаков заранее записан файл в папке sounds
# (русский нейросетевой голос, тишина по краям обрезана; файл 00.m4a для знака номер 0 и так далее,
# тексты озвучки лежат в sounds/names_ru.txt, по строке на знак).
# Звуки вшиваются прямо в страницу, а проигрывает их браузер.
SOUNDS = {}
for number, name in enumerate(class_names):
    with open(f"sounds/{number:02d}.m4a", "rb") as file:
        SOUNDS[name] = "data:audio/mp4;base64," + base64.b64encode(file.read()).decode()

# Эта функция на JavaScript срабатывает, когда меняется скрытое поле "озвучить".
# Знаки в поле разделены ";", их звуки проигрываются по очереди.
# Каждая фраза звучит 2-3 секунды. Если знаков много, очередь растёт и голос
# отстаёт от видео. Поэтому:
#   - говорим в 1.5 раза быстрее;
#   - фразы, которые ждут в очереди дольше MAX_WAIT секунд, выбрасываем:
#     знак уже проехали, называть его поздно.
MAX_WAIT = 5
SPEAK_JS = """
(text) => {
    const SOUNDS = %s;
    const MAX_WAIT = %d * 1000;
    const now = Date.now();
    const names = text.split("|")[0].split(";").filter(n => n);
    window.signQueue = (window.signQueue || []).concat(names.map(n => ({name: n, time: now})));
    const playNext = () => {
        if (window.signPlaying) return;
        // выбрасываем устаревшие фразы
        while (window.signQueue.length && Date.now() - window.signQueue[0].time > MAX_WAIT) {
            window.signQueue.shift();
        }
        if (window.signQueue.length === 0) return;
        const sound = SOUNDS[window.signQueue.shift().name];
        if (!sound) return playNext();
        window.signPlaying = true;
        const audio = new Audio(sound);
        audio.playbackRate = 1.5;
        const done = () => { window.signPlaying = false; playNext(); };
        audio.onended = done;
        audio.onerror = done;
        audio.play().catch(done);
    };
    playNext();
}
""" % (json.dumps(SOUNDS), MAX_WAIT)


def run(video_path):
    """
    video_path: путь к загруженному видео (Gradio передаёт строку).
    Это генератор: вместо return он делает yield для каждого кадра,
    и Gradio сразу показывает этот кадр на странице.

    Одна обработка кадра (две сети) занимает около 70 мс, а у видео
    кадр идёт каждые 17-33 мс. Если обрабатывать все кадры подряд,
    видео будет как в замедленной съёмке. Поэтому смотрим на часы:
    какой кадр должен быть на экране сейчас, его и обрабатываем,
    а кадры, которые не успели, пропускаем.
    """
    video = cv2.VideoCapture(video_path)       # открываем видео
    fps = video.get(cv2.CAP_PROP_FPS)          # сколько кадров в секунду
    start = time.time()                        # когда начали показ
    frame_number = 0                           # номер последнего прочитанного кадра
    all_signs = []                             # все знаки, встреченные за поездку
    last_seen = {}                             # знак -> когда его последний раз видели (секунда видео)
    spoken = set()                             # знаки, которые уже назвали и которые всё ещё видны
    streak = {}                                # знак -> сколько кадров подряд он надёжно виден
    say = ""                                   # что озвучить

    while True:
        # какой кадр должен быть на экране, если видео идёт с обычной скоростью
        needed = int((time.time() - start) * fps)

        # быстро проматываем кадры, которые не успели обработать
        while frame_number < needed:
            video.grab()                       # grab пропускает кадр почти мгновенно
            frame_number += 1

        ok, frame = video.read()               # читаем нужный кадр
        if not ok:                             # кадры закончились
            break
        frame_number += 1

        frame, signs = process_frame(frame)    # рамки, подписи и список знаков
        names = [name for name, probability, size in signs]   # только названия

        for name in names:                     # запоминаем новые знаки
            if name not in all_signs:
                all_signs.append(name)

        # знаки, которые на этом кадре видны надёжно: сеть уверена и знак крупный
        reliable = []
        for name, probability, size in signs:
            if probability >= SPEAK_PROBABILITY and size >= MIN_SIZE:
                reliable.append(name)

        # считаем, сколько кадров подряд каждый знак виден надёжно.
        # если на этом кадре знака нет, счёт для него начинается заново
        new_streak = {}
        for name in reliable:
            new_streak[name] = streak.get(name, 0) + 1
        streak = new_streak

        # запоминаем, когда каждый знак видели последний раз
        video_time = frame_number / fps            # сколько секунд видео прошло
        for name in names:
            last_seen[name] = video_time

        # знаки, которых не видно уже GONE_AFTER секунд, считаем пропавшими:
        # если они появятся снова, их можно будет назвать ещё раз
        for name in list(spoken):
            if video_time - last_seen[name] > GONE_AFTER:
                spoken.remove(name)

        # озвучиваем подтверждённые знаки, которые ещё не называли
        new_names = []
        for name, count in streak.items():
            if count >= CONFIRM_FRAMES and name not in spoken:
                spoken.add(name)
                new_names.append(name)
        if new_names:
            # время в конце нужно, чтобы поле менялось даже при повторе того же знака
            say = ";".join(new_names) + "|" + str(time.time())
            print(f"{video_time:5.1f} с  озвучиваю: {', '.join(new_names)}")   # для проверки в терминале

        now_text = "\n".join(names) if names else "нет"
        all_text = "\n".join(all_signs) if all_signs else "пока нет"

        # у OpenCV цвета BGR, а Gradio ждёт RGB
        yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), now_text, all_text, say

    video.release()                            # закрываем видео


with gr.Blocks(title="Знаки с видеорегистратора") as demo:
    gr.Markdown("# Распознавание дорожных знаков на видео с регистратора")
    with gr.Row():
        video_input = gr.Video(label="Видео", elem_id="source_video")
        frame_output = gr.Image(label="Результат")
    with gr.Row():
        now_output = gr.Textbox(label="Знаки на кадре сейчас", lines=4)
        all_output = gr.Textbox(label="Все знаки за поездку", lines=4)
    say_output = gr.Textbox(visible="hidden")  # скрытое поле: что озвучить
    start_button = gr.Button("Запустить")
    # PLAY_JS выполняется в браузере в тот же момент, когда нажали кнопку:
    # запускает с начала исходное видео слева. Потом вызывается run для видео справа.
    # Функция должна вернуть входные данные дальше (video), иначе run их не получит.
    PLAY_JS = """(video) => {
        const player = document.querySelector("#source_video video");
        if (player) { player.currentTime = 0; player.muted = true; player.play(); }
        return video;
    }"""
    start_button.click(run, inputs=video_input, outputs=[frame_output, now_output, all_output, say_output], js=PLAY_JS)
    say_output.change(None, inputs=say_output, js=SPEAK_JS)   # поле поменялось -> браузер говорит

demo.launch()
