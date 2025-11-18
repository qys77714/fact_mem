CUDA_VISIBLE_DEVICES=4 vllm serve /path/to/models/Qwen/Qwen3-Embedding-8B \
  --task embed \
  --served-model-name qwen3-embedding-8b \
  --port 7104 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 32768 \
  --api-key your_vllm_key