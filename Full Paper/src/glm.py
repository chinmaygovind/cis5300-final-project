import json, math, os, shutil, sys, time
import torch
from peft import LoraConfig, PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Subset
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL = "zai-org/GLM-4.6V-Flash"

# GLM counts an image as 2 frames, so 512x512 pixels of area is a budget of twice that
processor = AutoProcessor.from_pretrained(
    MODEL, size={"shortest_edge": 2 * 512 * 512, "longest_edge": 2 * 512 * 512}
)


# NF4 on Kaggle's 2x T4, split layer-wise over both GPUs; the vision encoder stays unquantized
def load_model(adapter=None):
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        dtype=torch.float16,
        device_map="auto",
        max_memory={0: "12GiB", 1: "14GiB"},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=["model.visual", "lm_head"],
        ),
    )
    return PeftModel.from_pretrained(model, adapter) if adapter else model


# T4s have no bfloat16, and TRL's loss is NaN in float16. So TRL only builds the LoRA model
# and collator, and this loop trains with float32 LoRA weights and dynamic loss scaling.
def train(dataset, output_dir, seed, stop_at):
    trainer = SFTTrainer(
        model=load_model(),
        train_dataset=dataset,
        processing_class=processor,
        args=SFTConfig(
            output_dir=output_dir,
            per_device_train_batch_size=1,
            gradient_checkpointing=True,
            fp16=True,
            max_length=None,
            seed=seed,
            remove_unused_columns=False,  # keeps the images and chat_template_kwargs
            report_to="none",
        ),
        peft_config=LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_up_proj|down_proj)",
        ),
    )
    model, dataset = trainer.model, trainer.train_dataset
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()
    optimizer = torch.optim.AdamW(trainable, lr=2e-4, foreach=False)

    total_steps = math.ceil(len(dataset) / 8)  # batch 8 by gradient accumulation
    order = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(seed)
    ).tolist()
    step, scale, good_steps, log = 0, 2.0**12, 0, []
    checkpoint = f"{output_dir}/checkpoint"
    if os.path.exists(f"{checkpoint}/training_state.pt"):
        set_peft_model_state_dict(
            model, load_file(f"{checkpoint}/adapter_model.safetensors")
        )
        state = torch.load(f"{checkpoint}/training_state.pt", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        step, scale, good_steps, log = (
            state["step"],
            state["scale"],
            state["good_steps"],
            state["log"],
        )
        print(f"resuming at step {step}/{total_steps}", flush=True)

    batches = iter(
        DataLoader(
            Subset(dataset, order[step * 8 :]),
            collate_fn=trainer.data_collator,
            num_workers=2,
        )
    )
    device = next(model.parameters()).device
    losses, skipped, grad_norm, start = [], 0, float("nan"), time.time()
    while step < total_steps:
        micro_batches = min(8, len(dataset) - step * 8)
        for _ in range(micro_batches):
            batch = next(batches)
            batch = {
                k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()
            }
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss
            losses.append(loss.item())
            (loss.float() * scale / micro_batches).backward()

        grads = [p.grad for p in trainable if p.grad is not None]
        if all(torch.isfinite(g).all() for g in grads):
            for g in grads:
                g.div_(scale)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
            optimizer.param_groups[0]["lr"] = 2e-4 * (1 - step / total_steps)
            optimizer.step()
            good_steps += 1
            if good_steps % 200 == 0:
                scale = min(scale * 2, 2.0**16)
        else:  # overflow: skip the step and halve the loss scale
            skipped, good_steps, scale = skipped + 1, 0, max(scale / 2, 1.0)
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % 10 == 0 or step == total_steps:
            log.append(
                {
                    "step": step,
                    "loss": round(sum(losses) / len(losses), 4),
                    "grad_norm": round(grad_norm, 4),
                    "skipped_steps": skipped,
                    "loss_scale": scale,
                }
            )
            seconds = (time.time() - start) / len(losses) * 8
            print(
                f"step {step}/{total_steps} ({seconds:.1f} s/step): {log[-1]}",
                flush=True,
            )
            losses, skipped, start = [], 0, time.time()
        out_of_time = time.time() >= stop_at
        if step < total_steps and (step % 100 == 0 or out_of_time):
            model.save_pretrained(checkpoint)
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "scale": scale,
                    "good_steps": good_steps,
                    "log": log,
                },
                f"{checkpoint}/training_state.pt",
            )
            if out_of_time:
                sys.exit(
                    f"time limit reached; checkpointed at step {step}/{total_steps}"
                )

    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    json.dump(
        {"global_step": step, "log_history": log},
        open(f"{output_dir}/trainer_state.json", "w"),
        indent=2,
    )
    shutil.rmtree(checkpoint, ignore_errors=True)
    print("adapter saved to", output_dir, flush=True)
