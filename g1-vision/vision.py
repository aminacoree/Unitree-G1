"""
VLM-клиент. Это ядро «одной версии»: код не знает и не должен знать,
крутится ли модель на самом роботе или на ноуте за сетью. Он просто
шлёт кадр на OpenAI-совместимый endpoint (vLLM) и получает текст.

Что именно отвечает на том конце — vLLM на Orin (localhost) или vLLM
на Legion (по IP) — определяется только LLM_BASE_URL в .env.
"""
import base64
from openai import OpenAI
import config

_client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)


def describe(jpeg_bytes: bytes, prompt: str = config.PROMPT) -> str:
    b64 = base64.b64encode(jpeg_bytes).decode()
    resp = _client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
        max_tokens=128,
        temperature=0.2,
    )
    return (resp.choices[0].message.content or "").strip()
