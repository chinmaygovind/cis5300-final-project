#!/usr/bin/env bash
# One-time RunPod setup: bash setup.sh qwen|glm
# Pod: RunPod PyTorch template (CUDA 12), volume at /workspace, container disk >= 20 GB (the vLLM venv lives in /root/venv).
#   qwen: Qwen3.5-27B (54 GB of bf16 weights): a 96 GB GPU (RTX PRO 6000), 200 GB volume
#   glm:  GLM-4.6V-Flash (21 GB): a 48 GB GPU (RTX A6000, L40S), 60 GB volume
set -euo pipefail
model=${1:?usage: bash setup.sh qwen|glm}
export HF_HOME=/workspace/hf HF_XET_HIGH_PERFORMANCE=1
cd /workspace
[ -d cis5300-final-project ] || git clone https://github.com/chinmaygovind/cis5300-final-project.git

[ -d /root/venv ] || python3 -m venv /root/venv
source /root/venv/bin/activate
pip install -q -U pip
pip install -q -r "cis5300-final-project/Full Paper/requirements.txt" vllm trl peft bitsandbytes

case $model in
qwen) hf download Qwen/Qwen3.5-27B --quiet ;;
glm)  hf download zai-org/GLM-4.6V-Flash --quiet ;;
esac
echo "setup done"
