#!/usr/bin/env bash
# One-time setup on a RunPod pod. Everything goes in /workspace (the volume), so a pod restart keeps it.
# Usage: bash setup.sh [qwen|glm]   (default qwen; safe to rerun: each step skips what is already done)
set -euo pipefail
model=${1:-qwen}
cd /workspace
export HF_HOME=/workspace/hf HF_XET_HIGH_PERFORMANCE=1

echo "== GPU and disk (COLAB_PITFALLS 3: bf16 27B = 54 GB of weights; GLM-4.6V-Flash = 21 GB) =="
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
df -h /workspace

echo "== repo =="
[ -d cis5300-final-project ] || git clone https://github.com/chinmaygovind/cis5300-final-project.git
cd cis5300-final-project && git pull --ff-only && cd ..

echo "== python env in /root/venv: local disk, faster than the network volume; rebuilt after a pod restart =="
[ -d /root/venv ] || python3 -m venv /root/venv
source /root/venv/bin/activate
pip install -q -U pip
pip install -q -r cis5300-final-project/requirements.txt vllm trl peft bitsandbytes
pip list 2>/dev/null | grep -iE "^(vllm|torch|transformers|trl|peft|bitsandbytes|lm.eval) " || true  # COLAB_PITFALLS 4

if [ "$model" = glm ]; then
    echo "== GLM-4.6V-Flash weights (~21 GB) =="
    hf download zai-org/GLM-4.6V-Flash --quiet
    du -sh "$HF_HOME"
    echo "setup done"
    exit 0
fi

echo "== base evaluation: reuse the finished G4 summary, so evaluate.py skips it =="
mkdir -p cis5300-final-project/results/Qwen3.5-27B
cp -n "cis5300-final-project/Milestone 4/summary_qwen3.5-27B.json" cis5300-final-project/results/Qwen3.5-27B/summary.json || true

echo "== Qwen3.5-27B weights (~54 GB) =="
hf download Qwen/Qwen3.5-27B --quiet
du -sh "$HF_HOME"
df -h /workspace
echo "setup done"
