"""QLoRA fine-tuning of Qwen3.5-27B on both tasks' train splits (one RunPod GPU, bfloat16).

Usage (from Full Paper/): python train_qwen_qlora.py
Writes the adapter to results/Qwen3.5-27B/adapter, and resumes from its newest checkpoint (saved every 50 steps).

NF4 + double quantization, LoRA r=16 / alpha=32 on the language model's attention and MLP projections,
1 epoch, learning rate 2e-4, batch 8, gradient checkpointing. The loss is on the answer letter only.
"""

import os, sys
import torch
from lm_eval.tasks import TaskManager
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

sys.path.append("src")
from newyorker_task_functions import build_finetuning_dataset

MODEL = "Qwen/Qwen3.5-27B"
OUTPUT = "results/Qwen3.5-27B/adapter"

dataset = build_finetuning_dataset(TaskManager(include_path="src"), image_folder="/workspace/finetuning_images")
print(f"{len(dataset)} training examples", flush=True)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL,
    dtype=torch.bfloat16,
    device_map={"": 0},
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                           bnb_4bit_compute_dtype=torch.bfloat16),
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    # every image at 512x512 pixels of area, as in evaluation
    processing_class=AutoProcessor.from_pretrained(MODEL, size={"shortest_edge": 512 * 512, "longest_edge": 512 * 512}),
    args=SFTConfig(
        output_dir=OUTPUT,
        num_train_epochs=1,
        learning_rate=2e-4,
        per_device_train_batch_size=8,
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=10,
        save_steps=50,
        save_total_limit=2,
        remove_unused_columns=False,  # keeps the images and chat_template_kwargs (thinking off) columns
        report_to="none",
    ),
    # these names occur only in the language model (the vision encoder's layers are qkv/proj/linear_fc*)
    peft_config=LoraConfig(r=16, lora_alpha=32,
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
)
trainer.model.print_trainable_parameters()
trainer.train(resume_from_checkpoint=get_last_checkpoint(OUTPUT) if os.path.isdir(OUTPUT) else None)
trainer.save_model()
print("adapter saved to", OUTPUT, flush=True)
