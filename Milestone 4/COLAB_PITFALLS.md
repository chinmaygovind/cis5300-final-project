# Colab pitfalls: how not to waste GPU credits

Written after Milestone 4's Qwen2.5-VL-72B run. The base evaluation finished, but the QLoRA training was lost about 1,150 of 1,902 steps in, when Colab reclaimed the G4 VM. Its checkpoints were only on the VM's disk. That cost roughly 30 compute units and about 2.5 hours. Every rule below comes from something that actually went wrong.

## The checklist (read before any run longer than 30 minutes)

1. **Everything you can't afford to lose goes to Google Drive**: checkpoints, results, logs. Not `/content`.
2. **Training resumes from the last checkpoint** and **finished evaluations are skipped** when the notebook is rerun. Check both before launching.
3. **Smoke-test first**: about 32 eval items and about 10 training steps. Read the outputs, not just the exit code.
4. **Estimate the cost before committing**: seconds per step × steps, plus eval minutes, times about 12.4 units per hour on a G4. Compare that with the units left in *Runtime → View resources*.
5. **Check disk and GPU memory against the model** before picking one: `df -h /content`, `nvidia-smi`.
6. **Run long jobs from a notebook cell**, not from the terminal, and in a subprocess so the GPU is freed when they end.
7. **Check in on the tab** every 30–60 minutes during a long run.

## 1. The runtime can disappear at any time

- **We are pay-as-you-go** ("You are not subscribed" in Resources), not Colab Pro+. There's no background execution and no guaranteed lifetime.
  - Colab reclaimed our G4 VM mid-training even though a cell was running.
  - When a GPU type runs out, requests for it hang on **"Allocating runtime"** indefinitely. Both G4 and A100 did this right after the loss.
- **Idle disconnects:** the browser connection dropped once when the kernel was idle and only terminal processes (`nohup`) were running.
  - That time the VM survived, and reconnecting got back the same terminal.
  - Don't count on it: a second drop meant a new VM, and everything was lost.
- **Fix: persist and resume.** The Qwen3.5-27B notebook is the template:
  - Mount Drive, then symlink `results/` and the adapter/checkpoint folder into `MyDrive/...`.
  - Training: `save_steps=50`, `save_total_limit=2`, `trainer.train(resume_from_checkpoint=get_last_checkpoint(dir))`.
  - Evaluation: skip a run whose `summary.json` already has every persona. Write the partial summary after each persona.
  - Send the training log to Drive too: `| tee -a "$DRIVE_DIR/train.log"`.
- **A pending allocation is free, but don't leave it.** It can connect while nobody is watching, run the queued cells and start billing. Cancel by closing the tab and choosing "Leave".
- **If one GPU type won't allocate within a few minutes,** another type may still be available, but check that the job fits (see section 3).

## 2. The kernel and the GPU

- **A finished evaluation can still hold GPU memory.** The exception traceback kept a reference to the 72B model, so the kernel held about 81 GB. The training launched next hit out-of-memory.
  - Run each heavy stage in its own process: the training script, and the vLLM server.
  - Otherwise restart the session (*Runtime → Restart session*) between stages, then check `nvidia-smi` shows 0 MiB.
- **Launch from a cell:** `!python -u train.py ... 2>&1 | tee -a log`. That keeps the kernel busy, which is what Colab watches for activity.
- **`python -u`, or losses never show up.** Under `nohup`/redirection, stdout is block-buffered.
- **Don't run two copies at once.** Before starting anything, `pgrep -af python` and kill leftovers.

## 3. Disk and memory: check the arithmetic first

- **G4:** RTX PRO 6000, 96 GB of GPU memory, about 107 GB free disk, 176 GB RAM.
- **A100 in our Colab:** 40 GB (80 GB isn't guaranteed).
- **bf16 weights ≈ 2 bytes × parameters.** 72B is 146 GB, which doesn't fit the disk. 27B is 54 GB.
  - vLLM also needs KV-cache room, so bf16 27B needs the G4.
  - On an A100 40 GB, use FP8 (≈ 1 byte × parameters) or smaller.
- **NF4 (4-bit) ≈ 0.55–0.6 bytes × parameters.** 72B was 42 GB. Training batch 8 with gradient checkpointing used about 53 GB on the G4.
- **Downloading 50 GB or more takes minutes** even with `HF_XET_HIGH_PERFORMANCE=1`. Download once, before anything else.

## 4. Library versions move under you

- `pip install vllm` pulled vLLM 0.34, which **dropped bitsandbytes**. Serving a 4-bit checkpoint failed with "Unknown quantization method".
- transformers 5 **renamed modules**, so the pre-quantized unsloth checkpoint's skip list missed the vision merger. Its bf16 weights got wrapped in 4-bit layers, and generation crashed (an `AssertionError` from bitsandbytes).
- Before relying on something, `pip list | grep -iE "vllm|torch|transformers|trl|peft|bitsandbytes|lm.eval"` and check the release notes. Prefer official checkpoints over third-party pre-quantized ones.
- **Defaults in TRL change too.** TRL 1.19 no longer runs PEFT's k-bit preparation step on its own. Don't assume a recipe from a blog post matches the installed version.

## 5. Data pipelines that only fail at full scale

- **Arrow's 2 GB limit:** `Dataset.from_list` with every image's bytes inline failed at 15k examples with `ArrowInvalid: offset overflow while concatenating arrays`. The model had already loaded, so that load was wasted.
  - Fix (in `src/newyorker_task_functions.py`): write each image to disk once, named by its hash, and keep only the path in the dataset.
- **Build the full dataset on CPU before loading the model**, or at least in the smoke test, so a data error costs seconds, not a model load.

## 6. Smoke tests that catch the expensive failures

- **Evaluation:** `limit=32`. Print the raw replies and targets. A bare letter is expected; check the prompt has the image in the right place.
  - lm_eval's `hf-multimodal` only puts an image where the prompt says `<image>`. Our tasks have none, so we needed a subclass that puts the image first.
- **Training:** about 10 steps. Note seconds per step and GPU memory, then estimate the full run's time and cost (checklist item 4).
- **Template check:** with thinking off, the training prompt must be an exact prefix of prompt plus answer, so the loss lands on the answer letter only.

## 7. Watching a run

- In the terminal: `tr '\r' '\n' < train.log | grep -a 's/it]' | tail -1` for progress, `grep -ao "'loss': [^,]*" train.log | tail` for loss.
- In *Runtime → View resources*: compute units left and the per-hour rate.
- If the tab shows "disconnected", click *Reconnect* and check whether it's the **same VM**. The terminal's tmux name and the training process (`pgrep -af python`) should still be there.
  - "Allocating runtime" means the old VM is gone: resume from Drive.
