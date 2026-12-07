#!/usr/bin/env bash
# Run inside tmux, so closing the browser or SSH does not stop it:
#   tmux new -s qwen      then   bash run.sh smoke   (about 15 min)   or   bash run.sh full
# Detach with Ctrl-b d; reattach with tmux attach -t qwen. Logs are in /workspace/logs.
set -euo pipefail
mode=${1:?usage: bash run.sh smoke|full}
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
source /root/venv/bin/activate
cd /workspace/cis5300-final-project
mkdir -p /workspace/logs
scripts="Milestone 4/runpod"
filter='it/s\]$|s/it\]$|Kwargs passed'

if pgrep -af "qlora_train.py|vllm serve" | grep -v pgrep; then
    echo "another training or vLLM process is running (above); not starting a second one (COLAB_PITFALLS 2)"; exit 1
fi

case $mode in
smoke)
    # 10 training steps -> adapter -> vLLM serves it with LoRA -> 32 items per task. Tests the whole pipeline.
    rm -rf /workspace/smoke
    python -u "$scripts/qlora_train.py" /workspace/smoke/adapter --max-steps 10 2>&1 \
        | tee /workspace/logs/smoke_train.log | grep --line-buffered -vE "$filter"
    python -u "$scripts/evaluate.py" smoke --adapter /workspace/smoke/adapter --limit 32 \
        --personas "no persona" --results-dir /workspace/smoke/results 2>&1 | tee /workspace/logs/smoke_eval.log
    echo; echo "== smoke summary =="; grep -hE "^\[(timer|estimate|template check|raw)\]" /workspace/logs/smoke_*.log
    ;;
full)
    # Training resumes from the last checkpoint (every 50 steps) and is skipped once the adapter is saved
    if [ ! -f /workspace/Qwen3.5-27B-qlora/adapter_model.safetensors ]; then
        python -u "$scripts/qlora_train.py" /workspace/Qwen3.5-27B-qlora 2>&1 \
            | tee -a /workspace/logs/qlora_train.log | grep --line-buffered -vE "$filter"
    fi
    test -f /workspace/Qwen3.5-27B-qlora/adapter_model.safetensors || { echo "training did not finish"; exit 1; }
    # Skipped once results/Qwen3.5-27B-qlora/summary.json has every persona
    python -u "$scripts/evaluate.py" Qwen3.5-27B-qlora --adapter /workspace/Qwen3.5-27B-qlora 2>&1 \
        | tee -a /workspace/logs/qlora_eval.log
    python - <<'EOF'
import json
for run in ('Qwen3.5-27B', 'Qwen3.5-27B-qlora'):
    summary = json.load(open(f'results/{run}/summary.json'))
    for persona in ('no persona', 'female lawyer', 'judge', 'new yorker reader'):
        e = summary[persona]
        print(f"{run:18} {persona:18} matching {e['matching']*100:5.1f}  ranking {e['ranking']*100:5.1f}  easy {e['easy']*100:5.1f}  hard {e['hard']*100:5.1f}")
EOF
    echo "done. Copy off: /workspace/Qwen3.5-27B-qlora (adapter) and /workspace/cis5300-final-project/results/Qwen3.5-27B-qlora"
    ;;
*) echo "usage: bash run.sh smoke|full"; exit 1 ;;
esac
