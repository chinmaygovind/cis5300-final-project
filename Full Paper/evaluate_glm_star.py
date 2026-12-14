"""Usage: python evaluate_glm_star.py OUTPUT_DIR [--stop-at UNIX_TIME]"""

import argparse, json, math, sys, time

sys.path.append("src")
from glm import load_model
from star import generate, load_pairs, parse_letter, read_jsonl

parser = argparse.ArgumentParser()
parser.add_argument("output_dir")
parser.add_argument("--stop-at", type=float, default=math.inf)
args = parser.parse_args()
out = args.output_dir

pairs = load_pairs("test")
demos = read_jsonl(f"{out}/few_shot.jsonl")
predictions = read_jsonl(f"{out}/test_predictions.jsonl")

if len(predictions) < len(pairs):
    model = load_model(f"{out}/adapter")
    with open(f"{out}/test_predictions.jsonl", "a") as file:
        for pair in pairs[len(predictions) :]:
            reply = generate(model, pair, demos)
            predictions.append(
                {
                    "pair_id": pair["pair_id"],
                    "difficulty": pair["difficulty"],
                    "label": pair["label"],
                    "prediction": parse_letter(reply),
                    "reply": reply,
                }
            )
            file.write(json.dumps(predictions[-1]) + "\n")
            file.flush()
            if len(predictions) % 100 == 0:
                print(f"test {len(predictions)}/{len(pairs)}", flush=True)
            if time.time() >= args.stop_at:
                sys.exit("time limit reached")


def accuracy(difficulty=None):
    scored = [p for p in predictions if difficulty in (None, p["difficulty"])]
    return sum(p["prediction"] == p["label"] for p in scored) / len(scored)


results = {"ranking": accuracy(), "easy": accuracy("easy"), "hard": accuracy("hard")}
json.dump(results, open(f"{out}/evaluation.json", "w"), indent=1)
print("test accuracy:", results, flush=True)
