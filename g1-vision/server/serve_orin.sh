#!/usr/bin/env bash
# vLLM на самом Orin NX (16 ГБ) — автономный режим, мозг внутри G1.
# Робот в .env оставляет LLM_BASE_URL=http://localhost:8000/v1
#
# ВАЖНО: vLLM на Jetson ставится не через pip, а через jetson-containers
# (aarch64-сборка). Orin — Ampere (sm87), нативного FP8 нет, поедет через
# FP8 Marlin как w8a16 — работает, но без полного выигрыша FP8.
set -e

# 1) Поставить jetson-containers (один раз):
#    git clone https://github.com/dusty-nv/jetson-containers
#    bash jetson-containers/install.sh
#
# 2) Запустить контейнер с vLLM и поднять сервер:
jetson-containers run $(autotag vllm) \
  vllm serve Qwen/Qwen3-VL-4B-Instruct-FP8 \
    --host 0.0.0.0 --port 8000 \
    --served-model-name Qwen/Qwen3-VL-4B-Instruct-FP8 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.55 \
    --limit-mm-per-prompt '{"image":1}'

# gpu-memory-utilization 0.55 — память на Orin общая CPU+GPU и её делит
# ещё XTTS. На 16 ГБ это безопасный старт; если XTTS не грузишь — подними.
#
# ── ФОЛБЭК, если vLLM на Jetson не заведётся ───────────────────────────
# Ollama даёт OpenAI-совместимый endpoint на :11434/v1, КОД РОБОТА НЕ МЕНЯЕТСЯ.
# Но: qwen3-vl:4b в Ollama на Jetson сейчас грузится в CPU (баг #13247),
# поэтому в фолбэке берём qwen2.5-vl:3b — он на Orin идёт на GPU.
# В .env тогда:
#   LLM_BASE_URL=http://localhost:11434/v1
#   LLM_MODEL=qwen2.5vl:3b
# Команды:
#   curl -fsSL https://ollama.com/install.sh | sh
#   ollama pull qwen2.5vl:3b
