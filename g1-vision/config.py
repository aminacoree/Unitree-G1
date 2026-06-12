"""Конфиг из .env. Ничего специфичного для режима — режим задаётся только URL."""
import os
from dotenv import load_dotenv

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct-FP8")
LLM_API_KEY = os.getenv("LLM_API_KEY", "not-needed")

CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
POLL_INTERVAL = float(os.getenv("POLL_INTERVAL", "2.0"))
PROMPT = os.getenv("PROMPT", "Опиши одним предложением, что перед роботом.")
DEDUP_THRESHOLD = float(os.getenv("DEDUP_THRESHOLD", "0.85"))
