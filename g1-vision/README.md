# g1-vision

Зрение для Unitree G1: камера → VLM (Qwen3-VL-4B) → описание → XTTS → динамик G1.

## Главный принцип

**Код робота один и тот же в обоих режимах.** `main.py` — это OpenAI-клиент,
который шлёт кадр на endpoint и получает текст. Он не знает, где крутится
модель. Режим переключается ТОЛЬКО строкой в `.env`:

| Режим | Где модель | `LLM_BASE_URL` |
|-------|-----------|----------------|
| Автономный | на самом Orin NX внутри G1 | `http://localhost:8000/v1` |
| Стрим на ноут | vLLM на Legion (RTX 3060) | `http://<IP_Legion>:8000/v1` |

Одна версия в гите, два деплоя. Сервер запускается отдельно (`server/`),
клиент — `python main.py`.

## Установка клиента (на Orin в обоих режимах)

```bash
python3 -m venv --system-site-packages .venv   # --system-site-packages: видеть jetson-колёса
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # отредактируй под режим
```

## Режим 1 — стрим на ноут (работает сегодня, полное качество)

На **Legion**:
```bash
uv pip install -U "vllm>=0.11.0" qwen-vl-utils==0.0.14
bash server/serve_laptop.sh
```
На **роботе** в `.env`: `LLM_BASE_URL=http://<IP_Legion>:8000/v1`, затем `python main.py`.

## Режим 2 — автономно на Orin NX

vLLM на Jetson ставится через `jetson-containers` (aarch64), см. `server/serve_orin.sh`.
В `.env`: `LLM_BASE_URL=http://localhost:8000/v1`, затем `python main.py`.

Если vLLM на Jetson не заведётся — в том же скрипте описан фолбэк на Ollama
(`qwen2.5vl:3b`, идёт на GPU). Код робота при этом не меняется, только `.env`.

## Камера

По умолчанию `cv2.VideoCapture(CAMERA_INDEX)` — USB/CSI. Для RealSense поставь
`pyrealsense2` и перепиши `Camera.grab_jpeg()` в `camera.py` на pipeline RealSense.

## Стыковка с XTTS

`speech.py` — точка подключения твоего готового XTTS v2 + `G1SpeakerPlayer`.
Без него цикл печатает текст в консоль (для проверки без железа).

## Память (Orin NX 16 ГБ)

Память на Jetson общая CPU+GPU. На 16 ГБ Qwen3-VL-4B (~4 ГБ FP8) + vision-энкодер
+ KV-кэш + XTTS уживаются. `gpu-memory-utilization` в `serve_orin.sh` намеренно
занижен — поднимай, если XTTS не грузишь параллельно.
