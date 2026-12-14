"""Usage: python train_glm_qlora.py OUTPUT_DIR [--stop-at UNIX_TIME]"""

import argparse, math, sys
from lm_eval.tasks import TaskManager

sys.path.append("src")
from glm import train
from newyorker_task_functions import build_finetuning_dataset

parser = argparse.ArgumentParser()
parser.add_argument("output_dir")
parser.add_argument("--stop-at", type=float, default=math.inf)
args = parser.parse_args()

dataset = build_finetuning_dataset(
    TaskManager(include_path="src"), image_folder="/tmp/finetuning_images"
)
print(f"{len(dataset)} training examples", flush=True)
train(dataset, args.output_dir, seed=42, stop_at=args.stop_at)
