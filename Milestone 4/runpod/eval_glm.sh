#!/usr/bin/env bash
# GLM-4.6V-Flash evaluation only (the adapter was trained on Kaggle): base and + QLoRA, x 4 personas, with evaluate.py --model glm.
# About 1.5 hours in all (each persona takes about 8 min, mostly lm_eval preparing the tasks on the CPU), $0.75-1.50.
#
# Pod: a 48 GB GPU is enough (bf16 weights are about 21 GB): RTX A6000, L40S or A40. Template: RunPod PyTorch (CUDA 12).
#      Volume: 60 GB at /workspace. Container disk: 20 GB or more (the default 5 GB can't hold the vLLM venv in /root/venv).
# 1. Upload the adapter (gitignored, 190 MB): "Milestone 4/GLM-4.6V-Flash/adapter" -> /workspace/GLM-4.6V-Flash/adapter
#    (Jupyter file browser, or runpodctl send). It is checked by sha256 before anything else runs.
# 2. cd /workspace && git clone https://github.com/chinmaygovind/cis5300-final-project.git
#    bash "cis5300-final-project/Milestone 4/runpod/setup.sh" glm        (about 15 min)
#    tmux new -s glm
#    bash "/workspace/cis5300-final-project/Milestone 4/runpod/eval_glm.sh" smoke    (about 10 min: check its summary)
#    bash "/workspace/cis5300-final-project/Milestone 4/runpod/eval_glm.sh" full
#    Detach with Ctrl-b d; reattach with tmux attach -t glm. If it stops, run the same command again: finished runs are skipped.
# 3. Download /workspace/GLM-4.6V-Flash/ into "Milestone 4/GLM-4.6V-Flash/" (results/, logs/), then terminate the pod.
#    STOP_POD=1 stops the pod when `full` ends (a stopped pod still bills for its volume).
set -euo pipefail
mode=${1:?usage: bash eval_glm.sh smoke|full}
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
source /root/venv/bin/activate
cd /workspace/cis5300-final-project
OUT=/workspace/GLM-4.6V-Flash
ADAPTER=$OUT/adapter
mkdir -p "$OUT/logs"
evaluate=(python -u "Milestone 4/runpod/evaluate.py" --model glm)

echo "76f3bc057bdeb7bc1167e586ef3dd78c98c23cd15e4a99940f2e836df3efde5b  $ADAPTER/adapter_model.safetensors" | sha256sum -c --quiet \
    || { echo "upload the trained adapter to $ADAPTER first"; exit 1; }
if pgrep -af "evaluate.py|vllm serve" | grep -v pgrep; then
    echo "another evaluation or vLLM process is running (above); not starting a second one (COLAB_PITFALLS 2)"; exit 1
fi

case $mode in
smoke)
    # 32 items per task, no persona, base and adapter: tests vLLM, the LoRA loading and the reply cleanup
    rm -rf /workspace/smoke
    for run in GLM-4.6V-Flash GLM-4.6V-Flash-qlora; do
        adapter=(); if [ "$run" = GLM-4.6V-Flash-qlora ]; then adapter=(--adapter "$ADAPTER"); fi
        "${evaluate[@]}" "$run" "${adapter[@]}" --limit 32 --personas "no persona" --results-dir /workspace/smoke 2>&1 \
            | tee -a "$OUT/logs/smoke_eval.log"
    done
    echo; echo "== smoke summary =="; grep -hE "^\[raw\]" "$OUT/logs/smoke_eval.log" || true
    python - <<'EOF'
import json, sys
runs = ('GLM-4.6V-Flash', 'GLM-4.6V-Flash-qlora')
problems = []
for run in runs:
    entry = json.load(open(f'/workspace/smoke/{run}/summary.json'))['no persona']
    print(f"{run:21} matching {entry['matching'] * 100:5.1f}  ranking {entry['ranking'] * 100:5.1f}  {entry['minutes']} min  picks {entry['picks']}")
    for task, letters in (('matching', 'ABCDE'), ('ranking', 'AB')):
        # the base model often answers with a description instead of a letter (scored wrong): a finding, not a failure
        if run.endswith('qlora') and set(entry['picks'][task]) - set(letters):
            problems.append(f'{run} {task}: replies other than single letters')
if len({json.dumps(json.load(open(f'/workspace/smoke/{run}/ranking_picks.json'))) for run in runs}) == 1:
    problems.append('base and adapter gave identical picks: is the adapter applied? (see /workspace/smoke/GLM-4.6V-Flash-qlora/vllm.log)')
if problems:
    sys.exit('SMOKE TEST FAILED: ' + '; '.join(problems))
print('smoke test passed')
EOF
    ;;
full)
    "${evaluate[@]}" GLM-4.6V-Flash 2>&1 | tee -a "$OUT/logs/base_eval.log"
    "${evaluate[@]}" GLM-4.6V-Flash-qlora --adapter "$ADAPTER" 2>&1 | tee -a "$OUT/logs/qlora_eval.log"
    mkdir -p "$OUT/results" && cp -r results/GLM-4.6V-Flash results/GLM-4.6V-Flash-qlora "$OUT/results/"
    python - <<'EOF'
import json
for run in ('GLM-4.6V-Flash', 'GLM-4.6V-Flash-qlora'):
    summary = json.load(open(f'results/{run}/summary.json'))
    for persona in ('no persona', 'female lawyer', 'judge', 'new yorker reader'):
        e = summary[persona]
        print(f"{run:21} {persona:18} matching {e['matching']*100:5.1f}  ranking {e['ranking']*100:5.1f}  easy {e['easy']*100:5.1f}  hard {e['hard']*100:5.1f}")
EOF
    echo "done. Download $OUT (results/, logs/), then terminate the pod."
    if [ "${STOP_POD:-0}" = 1 ] && [ -n "${RUNPOD_POD_ID:-}" ]; then runpodctl stop pod "$RUNPOD_POD_ID"; fi
    ;;
*) echo "usage: bash eval_glm.sh smoke|full"; exit 1 ;;
esac
