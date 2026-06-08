import os, sys, re
os.environ.setdefault("COQUI_TOS_AGREED", "1")

import torch
from TTS.api import TTS

OUT_FILE = "output.wav"
DEFAULT_REF = "voice_ref.wav"

def detect_lang(t):
    if re.search(r"[\u0600-\u06FF]", t):
        return "ar"
    if re.search(r"[\u0400-\u04FF]", t):
        return "ru"
    return "en"

text = " ".join(sys.argv[1:]).strip()
if not text:
    print('Использование: python3 xtts_say.py "любой текст"')
    sys.exit(1)

lang = detect_lang(text)
ref = f"ref_{lang}.wav"
if not os.path.exists(ref):
    ref = DEFAULT_REF

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Используем устройство: {device}")
print(f"Язык: {lang} | образец: {ref}")
print(f"Текст: {text}")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
tts.tts_to_file(
    text=text, language=lang, file_path=OUT_FILE, speaker_wav=ref,
    temperature=0.3, repetition_penalty=10.0, length_penalty=1.0,
)
print(f"Готово -> {OUT_FILE}")
