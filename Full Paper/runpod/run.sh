#!/usr/bin/env bash
# RunPod: base and QLoRA evaluation of one open-weight model, with every system prompt.
#   tmux new -s run, then bash run.sh qwen|glm   (detach with Ctrl-b d; reattach with tmux attach -t run)
# qwen trains the adapter first (train_qwen_qlora.py). glm uses the adapter trained on Kaggle
# (notebooks/glm_qlora_kaggle.ipynb): upload it to "Full Paper/results/GLM-4.6V-Flash/adapter" first.
# Rerunning resumes training from its last checkpoint and skips the evaluations already done.
set -euo pipefail
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
source /root/venv/bin/activate
cd "$(dirname "$0")/.."
case ${1:?usage: bash run.sh qwen|glm} in
qwen) model=Qwen3.5-27B ;;
glm)  model=GLM-4.6V-Flash ;;
*)    echo "usage: bash run.sh qwen|glm"; exit 1 ;;
esac
out=results/$model
mkdir -p "$out/logs"

if [ "$model" = Qwen3.5-27B ] && [ ! -f "$out/adapter/adapter_model.safetensors" ]; then
    python train_qwen_qlora.py 2>&1 | tee -a "$out/logs/qlora_train.log"
fi
python evaluate.py "$model" 2>&1 | tee -a "$out/logs/base_eval.log"
python evaluate.py "$model" --adapter "$out/adapter" 2>&1 | tee -a "$out/logs/qlora_eval.log"
