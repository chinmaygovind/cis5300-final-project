"""QLoRA fine-tuning of GLM-4.6V-Flash on both tasks' train splits, on Kaggle's free 2x T4 (16 GB each).

Usage (from Full Paper/): python train_glm_qlora.py OUTPUT_DIR [--stop-at UNIX_TIME]
Resumes from OUTPUT_DIR's newest checkpoint; checkpoints and stops at --stop-at (before Kaggle's 12-hour limit).

T4s have no bfloat16, so the frozen NF4 base computes under float16 autocast and the LoRA weights stay in float32,
with dynamic loss scaling (a step whose gradients overflow is skipped). The model is split layer-wise over both GPUs.
TRL's SFTTrainer builds the LoRA model, dataset and collator; training is a custom loop on the model's own
cross-entropy (answer letter only), because TRL's loss returns NaN in float16.
"""

import argparse, glob, json, math, os, shutil, sys, time
import torch
from lm_eval.tasks import TaskManager
from peft import LoraConfig, set_peft_model_state_dict
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Subset
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

sys.path.append("src")
from newyorker_task_functions import build_finetuning_dataset

MODEL = "zai-org/GLM-4.6V-Flash"
ACCUMULATION, LEARNING_RATE, MAX_GRAD_NORM, SEED = 8, 2e-4, 1.0, 42
LORA_RANK, LORA_ALPHA, INITIAL_LOSS_SCALE = 16, 32, 2.0 ** 12
LOG_EVERY, SAVE_EVERY, KEEP_CHECKPOINTS = 10, 100, 2

parser = argparse.ArgumentParser()
parser.add_argument("output_dir")
parser.add_argument("--stop-at", type=float, default=math.inf, help="checkpoint and stop at this Unix time")
args = parser.parse_args()
output_dir = args.output_dir

raw_dataset = build_finetuning_dataset(TaskManager(include_path="src"), image_folder="/tmp/finetuning_images")
print(f"{len(raw_dataset)} training examples", flush=True)

# 512x512 pixels of area: GLM's processor counts an image as 2 frames, so the budget is twice the area
processor = AutoProcessor.from_pretrained(MODEL, size={"shortest_edge": 2 * 512 * 512, "longest_edge": 2 * 512 * 512})
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, dtype=torch.float16, device_map="auto", max_memory={0: "12GiB", 1: "14GiB"},
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                           bnb_4bit_compute_dtype=torch.float16,
                                           llm_int8_skip_modules=["model.visual", "lm_head"]))  # vision encoder stays unquantized

trainer = SFTTrainer(
    model=model,
    train_dataset=raw_dataset,
    processing_class=processor,
    args=SFTConfig(output_dir=output_dir, per_device_train_batch_size=1, gradient_checkpointing=True, fp16=True,
                   max_length=None, seed=SEED,
                   remove_unused_columns=False,  # keeps the images and chat_template_kwargs (thinking off) columns
                   report_to="none"),
    peft_config=LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA,
                           target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_up_proj|down_proj)"),
)
model = trainer.model
for parameter in model.parameters():  # LoRA weights in float32; the frozen base computes in float16 under autocast
    if parameter.requires_grad:
        parameter.data = parameter.data.float()
model.print_trainable_parameters()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.config.use_cache = False
model.train()
trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, foreach=False)

dataset = trainer.train_dataset
total_steps = math.ceil(len(dataset) / ACCUMULATION)
order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(SEED)).tolist()  # fixed, so a resumed run continues it


def checkpoint_step(path):
    return int(path.rstrip("/").rsplit("-", 1)[1])


step, loss_scale, steps_since_overflow, log_history = 0, INITIAL_LOSS_SCALE, 0, []
checkpoints = sorted(glob.glob(f"{output_dir}/checkpoint-*/training_state.pt"),
                     key=lambda path: checkpoint_step(os.path.dirname(path)))
if checkpoints:
    folder = os.path.dirname(checkpoints[-1])
    set_peft_model_state_dict(model, load_file(f"{folder}/adapter_model.safetensors"))
    state = torch.load(f"{folder}/training_state.pt", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    step, loss_scale, steps_since_overflow = state["step"], state["loss_scale"], state["steps_since_overflow"]
    log_history = state.get("log_history", [])
    print(f"resuming from {folder} (step {step}/{total_steps})", flush=True)


def save_checkpoint():
    folder = f"{output_dir}/checkpoint-{step}"
    model.save_pretrained(folder)
    torch.save({"optimizer": optimizer.state_dict(), "step": step, "loss_scale": loss_scale,
                "steps_since_overflow": steps_since_overflow, "log_history": log_history}, f"{folder}/training_state.pt")
    for old in sorted(glob.glob(f"{output_dir}/checkpoint-*"), key=checkpoint_step)[:-KEEP_CHECKPOINTS]:
        shutil.rmtree(old)
    print(f"checkpoint saved: {folder}", flush=True)


batches = iter(DataLoader(Subset(dataset, order[step * ACCUMULATION:]), batch_size=1, shuffle=False,
                          collate_fn=trainer.data_collator, num_workers=2))
first_device = next(model.parameters()).device
window_losses, window_skipped, window_start, grad_norm = [], 0, time.time(), float("nan")
while step < total_steps:
    micro_batches = min(ACCUMULATION, len(dataset) - step * ACCUMULATION)
    for _ in range(micro_batches):
        batch = {key: value.to(first_device) if torch.is_tensor(value) else value for key, value in next(batches).items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**batch).loss
        window_losses.append(loss.item())
        (loss.float() * loss_scale / micro_batches).backward()

    if all(torch.isfinite(parameter.grad).all() for parameter in trainable if parameter.grad is not None):
        for parameter in trainable:
            if parameter.grad is not None:
                parameter.grad.div_(loss_scale)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM).item()
        for group in optimizer.param_groups:  # linear decay to 0, no warmup
            group["lr"] = LEARNING_RATE * (1 - step / total_steps)
        optimizer.step()
        steps_since_overflow += 1
        if steps_since_overflow % 200 == 0:
            loss_scale = min(loss_scale * 2, 2.0 ** 16)
    else:  # overflow: skip the update and halve the loss scale
        window_skipped, steps_since_overflow = window_skipped + 1, 0
        loss_scale = max(loss_scale / 2, 1.0)
    optimizer.zero_grad(set_to_none=True)
    step += 1

    if step % LOG_EVERY == 0 or step == total_steps:
        entry = {"step": step, "loss": round(sum(window_losses) / len(window_losses), 4), "grad_norm": round(grad_norm, 4),
                 "learning_rate": optimizer.param_groups[0]["lr"], "skipped_steps": window_skipped, "loss_scale": loss_scale}
        log_history.append(entry)
        seconds_per_step = (time.time() - window_start) / (len(window_losses) / ACCUMULATION)
        print(f"step {step}/{total_steps} ({seconds_per_step:.1f} s/step): {entry}", flush=True)
        window_losses, window_skipped, window_start = [], 0, time.time()
    if step % SAVE_EVERY == 0 and step < total_steps:
        save_checkpoint()
    if time.time() >= args.stop_at and step < total_steps:
        save_checkpoint()
        print(f"time budget reached; checkpointed at step {step}/{total_steps}", flush=True)
        break

if step >= total_steps:
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    json.dump({"global_step": step, "log_history": log_history}, open(f"{output_dir}/trainer_state.json", "w"), indent=2)
    for old in glob.glob(f"{output_dir}/checkpoint-*"):
        shutil.rmtree(old)
    print("adapter saved to", output_dir, flush=True)
