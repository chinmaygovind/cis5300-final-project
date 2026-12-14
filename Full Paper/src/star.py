import json, os, re
from io import BytesIO
import PIL.Image
import torch
from datasets import load_dataset
from glm import processor
from newyorker_task_functions import (
    ZHANG_DATASET_COMMIT,
    ZHANG_DATASET_REPO,
    build_ranking_pairs,
    save_image_once,
)

FINAL_ANSWER = r"(?:final\s+answer|answer|choice)\s*[:=]\s*([AB])\b"
BARE_LETTER = r"(?:^|\n)\s*([AB])\s*[.!]?\s*$"


def load_pairs(split):
    ratings = load_dataset(
        ZHANG_DATASET_REPO,
        revision=ZHANG_DATASET_COMMIT,
        split=split,
        data_files={split: f"ranking/{split}.jsonl"},
    )
    pairs = []
    for pair in build_ranking_pairs(ratings, split):
        png = BytesIO()
        pair.pop("image").save(png, format="PNG")
        pairs.append(
            pair | {"image_path": save_image_once(png.getvalue(), "/tmp/star_images")}
        )
    return pairs


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def prompt(pair, hint=None):
    text = (
        "Choose the caption that New Yorker caption-contest readers rated as funnier for this cartoon.\n"
        f"A: {pair['caption_A']}\nB: {pair['caption_B']}\n\n"
        "Give a concise rationale comparing the humor, then finish with Final answer: A or B."
    )
    if hint:
        text += f"\n\nThe crowd-derived correct answer is {hint}. Explain briefly why it is funnier and end with Final answer: {hint}."
    return text


def parse_letter(reply):
    letters = re.findall(FINAL_ANSWER, reply, re.I) or re.findall(
        BARE_LETTER, reply, re.I
    )
    return letters[-1].upper() if letters else None


def rationale_only(reply):
    reply = re.sub(FINAL_ANSWER, "", reply, flags=re.I)
    return re.sub(BARE_LETTER, "", reply, flags=re.I).strip()


# Greedy, with the demonstrations as earlier chat turns
def generate(model, pair, demos, hint=None):
    messages, images = [], []
    for demo in demos:
        messages += [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt(demo)}],
            },
            {
                "role": "assistant",
                "content": f"{demo['rationale']}\nFinal answer: {demo['label']}",
            },
        ]
        images.append(PIL.Image.open(demo["image_path"]).convert("RGB"))
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt(pair, hint)},
            ],
        }
    )
    images.append(PIL.Image.open(pair["image_path"]).convert("RGB"))
    text = processor.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    device = next(model.parameters()).device
    inputs = processor(text=[text], images=images, return_tensors="pt").to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        output = model.generate(**inputs, do_sample=False, max_new_tokens=192)
    reply = processor.tokenizer.decode(output[0][inputs["input_ids"].shape[1] :])
    # drop thinking, GLM's box markers, and the next-turn marker GLM may stop on
    reply = reply.split("</think>")[-1].split("<|user|>")[0]
    for marker in ("<|begin_of_box|>", "<|end_of_box|>", "<|assistant|>"):
        reply = reply.replace(marker, "")
    return reply.strip()
