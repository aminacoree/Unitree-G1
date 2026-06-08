import os
os.environ.setdefault("COQUI_TOS_AGREED", "1")

import torch
from TTS.api import TTS

OUT_DIR = "tts_out"
SPEAKER = "Claribel Dervla"
SPEAKER_WAV = "voice_ref.wav"   # свой образец голоса; None = встроенный голос

TEXTS = {
    "ar": "مرحبًا، أنا روبوت. كيف يمكنني مساعدتك اليوم؟",
    "en": "Hello, I am a robot. How can I help you today?",
    "ru": "Здравствуйте, я робот. Чем могу помочь сегодня?",
}

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    speaker_kwargs = {"speaker_wav": SPEAKER_WAV} if SPEAKER_WAV else {"speaker": SPEAKER}
    for lang, text in TEXTS.items():
        out_path = os.path.join(OUT_DIR, f"out_{lang}.wav")
        print(f"[{lang}] -> {out_path}")
        tts.tts_to_file(text=text, language=lang, file_path=out_path, **speaker_kwargs)
    print(f"Готово. Файлы в ./{OUT_DIR}/")

if __name__ == "__main__":
    main()
