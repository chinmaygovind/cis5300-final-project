"""Usage: python train_glm_star.py OUTPUT_DIR [--stop-at UNIX_TIME]"""

import argparse, gc, json, math, os, sys, time
import torch
from datasets import Dataset, Image, Sequence

sys.path.append("src")
from glm import load_model, train
from star import generate, load_pairs, parse_letter, prompt, rationale_only, read_jsonl

parser = argparse.ArgumentParser()
parser.add_argument("output_dir")
parser.add_argument("--stop-at", type=float, default=math.inf)
args = parser.parse_args()
out = args.output_dir
os.makedirs(out, exist_ok=True)
if os.path.exists(f"{out}/adapter/adapter_config.json"):
    sys.exit("adapter already trained")

pairs = load_pairs("train")
demos = read_jsonl(f"{out}/few_shot.jsonl")
rationales = read_jsonl(f"{out}/rationales.jsonl")

if len(rationales) < len(pairs):
    model = load_model()
    if not demos:  # rationales for the first 3 pairs, written with the crowd's answer
        for pair in pairs[:3]:
            reply = generate(model, pair, [], hint=pair["label"])
            demos.append(pair | {"rationale": rationale_only(reply) or reply})
        with open(f"{out}/few_shot.jsonl", "w") as file:
            file.writelines(json.dumps(demo) + "\n" for demo in demos)

    with open(f"{out}/rationales.jsonl", "a") as file:
        for pair in pairs[len(rationales) :]:
            shots = [demo for demo in demos if demo["pair_id"] != pair["pair_id"]]
            reply = generate(model, pair, shots)
            correct = parse_letter(reply) == pair["label"]
            if not correct:  # rationalization
                reply = generate(model, pair, shots, hint=pair["label"])
            rationales.append(
                {
                    "pair_id": pair["pair_id"],
                    "label": pair["label"],
                    "correct": correct,
                    "rationale": rationale_only(reply),
                }
            )
            file.write(json.dumps(rationales[-1]) + "\n")
            file.flush()
            if len(rationales) % 100 == 0:
                n_correct = sum(r["correct"] for r in rationales)
                print(
                    f"rationales {len(rationales)}/{len(pairs)} ({n_correct} answered correctly)",
                    flush=True,
                )
            if time.time() >= args.stop_at:
                sys.exit("time limit reached")
    del model
    gc.collect()
    torch.cuda.empty_cache()

pair_by_id = {pair["pair_id"]: pair for pair in pairs}
dataset = Dataset.from_list(
    [
        {
            "prompt": [{"role": "user", "content": prompt(pair_by_id[r["pair_id"]])}],
            "completion": [
                {
                    "role": "assistant",
                    "content": f"{r['rationale']}\nFinal answer: {r['label']}",
                }
            ],
            "images": [pair_by_id[r["pair_id"]]["image_path"]],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for r in rationales
        if r["rationale"]
    ]
).cast_column("images", Sequence(Image()))
print(f"{len(dataset)} training examples", flush=True)
train(dataset, f"{out}/adapter", seed=5301, stop_at=args.stop_at)
