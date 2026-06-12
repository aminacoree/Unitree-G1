"""
Главный цикл робота: снять кадр -> описать через VLM -> если описание
заметно новое, озвучить. Один и тот же файл работает в обоих режимах —
автономном и со стримом на ноут. Различие только в .env (LLM_BASE_URL).

Запуск:  python main.py
Стоп:    Ctrl+C
"""
import time
from difflib import SequenceMatcher

import config
import vision
import speech
from camera import Camera


def too_similar(a: str, b: str) -> bool:
    """Похоже ли новое описание на предыдущее — чтобы не бубнить одно и то же."""
    if not a:
        return False
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= config.DEDUP_THRESHOLD


def main():
    cam = Camera()
    last_said = ""
    print(f"VLM endpoint: {config.LLM_BASE_URL}  |  model: {config.LLM_MODEL}")
    print("Поехали. Ctrl+C для выхода.\n")
    try:
        while True:
            t0 = time.time()
            frame = cam.grab_jpeg()
            if frame is None:
                time.sleep(0.1)
                continue

            try:
                desc = vision.describe(frame)
            except Exception as e:
                print(f"[VLM error] {e}")
                time.sleep(config.POLL_INTERVAL)
                continue

            if desc and not too_similar(desc, last_said):
                speech.speak(desc)
                last_said = desc

            # выдерживаем интервал опроса, вычитая уже потраченное время
            dt = config.POLL_INTERVAL - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        cam.close()


if __name__ == "__main__":
    main()
