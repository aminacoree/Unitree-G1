#!/usr/bin/env bash
# vLLM на Legion (RTX 3060). Полное качество FP8.
# Робот в .env ставит LLM_BASE_URL=http://<IP_этого_ноута>:8000/v1
set -e

vllm serve Qwen/Qwen3-VL-4B-Instruct-FP8 \
  --host 0.0.0.0 --port 8000 \
  --served-model-name Qwen/Qwen3-VL-4B-Instruct-FP8 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image":1}'
