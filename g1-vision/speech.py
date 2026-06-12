"""
Озвучка. Это адаптер к ТВОЕМУ существующему пайплайну XTTS v2 + G1SpeakerPlayer.

Здесь намеренно нет реализации XTTS — у тебя она уже есть на роботе.
Замени тело speak() вызовом своего синтеза и проигрывания через Unitree SDK.
Пока твой модуль не подключён, оно просто печатает текст — репозиторий
запускается «из коробки» и цикл проверяется без железа.
"""

try:
    # TODO: подставь свой модуль. Например:
    # from xtts_g1 import synthesize, G1SpeakerPlayer
    # _player = G1SpeakerPlayer(...)
    raise ImportError  # убери, когда подключишь свой код
except ImportError:
    synthesize = None
    _player = None


def speak(text: str) -> None:
    if not text:
        return
    if synthesize is None or _player is None:
        # Фолбэк без железа — видно, что цикл работает.
        print(f"[SPEAK] {text}")
        return
    # Боевой путь:
    # wav = synthesize(text, language="ru")   # XTTS v2
    # _player.play(wav)                        # маршрут на динамик G1
    wav = synthesize(text, language="ru")
    _player.play(wav)
