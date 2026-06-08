import os, re, time, gc
os.environ.setdefault("COQUI_TOS_AGREED", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import numpy as np
import soundfile as sf
from TTS.api import TTS

# G1 hardware: инициализация DDS + динамик головы
from core.hardware import init_dds, init_speaker, G1SpeakerPlayer

REF = "voice_ref.wav"
SR = 24000
LEAD_SILENCE = 0.15   # сек тишины в начале, чтобы не съедало первый звук


def detect_lang(t):
    if re.search(r"[\u0600-\u06FF]", t): return "ar"
    if re.search(r"[\u0400-\u04FF]", t): return "ru"
    return "en"


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ─── Инициализация робота G1 ────────────────────────────────────────────────
# DDS должен подняться ДО создания AudioClient (один раз на процесс).
init_dds()                       # интерфейс берётся из core/config.py (DDS_INTERFACE)
speaker_client = init_speaker()  # создаёт AudioClient + выставляет громкость
player = G1SpeakerPlayer(speaker_client)

t0 = time.perf_counter()
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
model = tts.synthesizer.tts_model
gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=[REF])
print(f"Model ready: {time.perf_counter()-t0:.2f} sec")
print("Ready. Enter text (exit/quit to stop).\n")

silence = np.zeros(int(SR * LEAD_SILENCE), dtype=np.float32)


def speak(text):
    lang = detect_lang(text)
    # затравка: точка в начале помогает модели не глотать первое слово
    primed = text if text[0] in ".,!?…" else ". " + text

    t_gen = time.perf_counter()
    parts = [silence]   # тишина в начале
    for chunk in model.inference_stream(
        primed, lang, gpt_cond_latent, speaker_embedding,
        temperature=0.3, enable_text_splitting=True,
    ):
        parts.append(chunk.squeeze().detach().cpu().numpy().astype(np.float32))
    audio = np.concatenate(parts)
    gen_time = time.perf_counter() - t_gen

    # ── воспроизведение через динамик головы G1 ──
    # play() сам ресэмплит 24000 -> G1_SAMPLE_RATE, делает PCM16 и блокирует
    # до конца проигрывания.
    player.play(audio, source_rate=SR)

    sf.write("output.wav", audio, SR)
    dur = len(audio) / SR
    rtf = gen_time / dur if dur else 0
    print(f"  generation: {gen_time:.2f}s | audio: {dur:.2f}s | RTF: {rtf:.2f} | -> output.wav\n")

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


try:
    while True:
        try:
            text = input("Text> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExit.")
            break
        if not text:
            continue
        if text.lower() in ("exit", "quit", "выход"):
            break
        speak(text)
finally:
    player.stop()