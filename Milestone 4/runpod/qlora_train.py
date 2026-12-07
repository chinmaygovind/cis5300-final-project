"""QLoRA-train Qwen3.5-27B on both tasks' train splits (RunPod version of the Colab notebook's qlora_train.py).

Usage (from the repo root):
    python -u "Milestone 4/runpod/qlora_train.py" OUTPUT_DIR               # full run: 1 epoch, resumes from OUTPUT_DIR's last checkpoint
    python -u "Milestone 4/runpod/qlora_train.py" OUTPUT_DIR --max-steps 10 # smoke test: prints s/step, GPU memory, cost estimate

Same recipe as the Colab notebook: NF4 + double quantization, LoRA r=16 / alpha=32 on the language model's
attention and MLP projections, 1 epoch, lr 2e-4, batch 8, gradient checkpointing, bf16.
"""

import argparse, os, sys, time
import torch
from datasets import load_from_disk
from lm_eval.tasks import TaskManager
from peft import LoraConfig
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainerCallback,
)
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

sys.path.append("src")
from newyorker_task_functions import build_finetuning_dataset

QWEN_27B = "Qwen/Qwen3.5-27B"
BATCH_SIZE = 8
fixed_image_size = {"size": {"shortest_edge": 512 * 512, "longest_edge": 512 * 512}}

parser = argparse.ArgumentParser()
parser.add_argument("output_dir")
parser.add_argument(
    "--max-steps",
    type=int,
    default=-1,
    help="stop after this many steps (smoke test); -1 = one full epoch",
)
parser.add_argument(
    "--dollars-per-hour",
    type=float,
    default=1.5,
    help="$/hour of the pod, for the cost estimate",
)
args = parser.parse_args()
smoke = args.max_steps > 0


class StepTimer(TrainerCallback):
    """Prints seconds per step, peak GPU memory, and (in the smoke test) the full run's estimated time and cost."""

    def __init__(self, every):
        self.every, self.last, self.times = every, None, []

    def on_step_begin(self, args_, state, control, **kwargs):
        self.last = time.time()

    def on_step_end(self, args_, state, control, **kwargs):
        self.times.append(time.time() - self.last)
        if state.global_step % self.every == 0 or state.global_step == state.max_steps:
            recent = self.times[-self.every :]
            print(
                f"[timer] step {state.global_step}/{state.max_steps}: {sum(recent) / len(recent):.1f} s/step, "
                f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                flush=True,
            )

    def on_train_end(self, args_, state, control, **kwargs):
        if smoke and len(self.times) > 2:
            per_step = sum(self.times[2:]) / len(
                self.times[2:]
            )  # the first steps include warm-up
            full_steps = -(-len(dataset) // BATCH_SIZE)
            hours = per_step * full_steps / 3600
            print(
                f"[estimate] {per_step:.1f} s/step x {full_steps} steps = {hours:.1f} h of training "
                f"(~${hours * args.dollars_per_hour:.0f} at ${args.dollars_per_hour}/h)",
                flush=True,
            )


# Build the dataset before loading the model
DATASET_CACHE = "/workspace/finetuning_dataset"
if os.path.isdir(DATASET_CACHE):
    dataset = load_from_disk(DATASET_CACHE)
else:
    dataset = build_finetuning_dataset(
        TaskManager(include_path="src"), image_folder="/workspace/finetuning_images"
    )
    dataset.save_to_disk(DATASET_CACHE)
print(f"{len(dataset)} training examples", flush=True)

model = AutoModelForImageTextToText.from_pretrained(
    QWEN_27B,
    dtype=torch.bfloat16,
    device_map={"": 0},
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
)
print(
    f"model loaded: {torch.cuda.memory_allocated() / 2**30:.1f} GiB on GPU", flush=True
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    processing_class=AutoProcessor.from_pretrained(QWEN_27B, **fixed_image_size),
    args=SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=1,
        max_steps=args.max_steps,
        learning_rate=2e-4,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=1 if smoke else 10,
        save_steps=50,
        save_total_limit=2,
        remove_unused_columns=False,  # keeps the images and chat_template_kwargs columns
        report_to="none",
    ),
    # These names occur only in the language model (the vision encoder's layers are qkv/proj/linear_fc*)
    peft_config=LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    ),
    callbacks=[StepTimer(every=1 if smoke else 10)],
)
trainer.model.print_trainable_parameters()

if smoke:
    batch = next(iter(trainer.get_train_dataloader()))
    tokenizer = trainer.processing_class.tokenizer
    for row in range(min(3, len(batch["labels"]))):
        labels = batch["labels"][row]
        supervised = labels[labels != -100]
        print(
            f'[template check] example {row}: {len(batch["input_ids"][row])} tokens, '
            f"supervised = {tokenizer.decode(supervised)!r}",
            flush=True,
        )

trainer.train(
    resume_from_checkpoint=(
        get_last_checkpoint(args.output_dir) if os.path.isdir(args.output_dir) else None
    )
)
trainer.save_model()
print("adapter saved to", args.output_dir, flush=True)
