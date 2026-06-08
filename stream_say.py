import os, sys, re, time, queue, threading
os.environ.setdefault("COQUI_TOS_AGREED", "1")

import torch
import numpy as np
import sounddevice as sd
from TTS.api import TTS

REF = "voice_ref.wav"
SR = 24000
PREBUFFER = 3

def detect_lang(t):
    if re.search(r"[\u0600-\u06FF]", t): return "ar"
    if re.search(r"[\u0400-\u04FF]", t): return "ru"
    return "en"

text = " ".join(sys.argv[1:]).strip()
if not text:
    print('Использование: python3 stream_say.py "любой текст"')
    sys.exit(1)

lang = detect_lang(text)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Устройство: {device} | язык: {lang}")

# --- замер: загрузка модели ---
t0 = time.perf_counter()
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
model = tts.synthesizer.tts_model
t_load = time.perf_counter() - t0

# --- замер: обработка образца голоса ---
t1 = time.perf_counter()
gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=[REF])
t_ref = time.perf_counter() - t1

q = queue.Queue()
t_gen_start = None
t_first_chunk = None

def producer():
    global t_gen_start, t_first_chunk
    t_gen_start = time.perf_counter()
    first = True
    for chunk in model.inference_stream(
        text, lang, gpt_cond_latent, speaker_embedding,
        temperature=0.3, enable_text_splitting=True,
    ):
        if first:
            t_first_chunk = time.perf_counter()
            first = False
        audio = chunk.squeeze().detach().cpu().numpy().astype(np.float32)
        q.put(audio)
    q.put(None)

threading.Thread(target=producer, daemon=True).start()

stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32", blocksize=0)
stream.start()

buf = []
while len(buf) < PREBUFFER:
    item = q.get()
    if item is None: break
    buf.append(item)

t_play_start = time.perf_counter()
for a in buf:
    stream.write(a)
while True:
    item = q.get()
    if item is None: break
    stream.write(item)

t_end = time.perf_counter()
stream.stop(); stream.close()

# --- отчёт по времени ---
print("\n--- ВРЕМЯ ---")
print(f"Загрузка модели:        {t_load:6.2f} сек")
print(f"Обработка образца:      {t_ref:6.2f} сек")
if t_first_chunk and t_gen_start:
    print(f"До первого звука (TTFB): {t_first_chunk - t_gen_start:6.2f} сек")
print(f"Полное проигрывание:    {t_end - t_play_start:6.2f} сек")
print(f"ИТОГО от запуска:       {t_end - t0:6.2f} сек")