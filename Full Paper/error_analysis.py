"""Usage:
python evaluate.py gpt-6.1-sol --personas "no persona" --results-dir results/error-analysis
python error_analysis.py "results/error-analysis/gpt-6.1-sol/no persona_samples.jsonl"
"""

import argparse, csv, json, os
from collections import Counter
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from lm_eval.tasks import TaskManager, get_task_dict
from src.newyorker_task_functions import HESSEL_DATASET_COMMIT, HESSEL_DATASET_REPO


def caption(sample, letter):
    doc = sample["doc"]
    if sample["task"] == "matching":
        return (
            doc["caption_choices"]["ABCDE".index(letter)]
            if letter in list("ABCDE")
            else ""
        )
    return doc[f"caption_{letter}"] if letter in ("A", "B") else ""


def pick(sample):
    return (sample["reply"] or "").strip()


def contest(sample):
    doc = sample["doc"]
    return int(
        doc["contest_number"]
        if sample["task"] == "matching"
        else doc["pair_id"].split("_")[0]
    )


def scene_descriptions():
    folder = snapshot_download(
        HESSEL_DATASET_REPO,
        repo_type="dataset",
        revision=HESSEL_DATASET_COMMIT,
        allow_patterns=["matching/*.parquet"],
    )
    descriptions = {}
    for name in os.listdir(f"{folder}/matching"):
        columns = ["contest_number", "image_description", "image_uncanny_description"]
        for row in pq.read_table(
            f"{folder}/matching/{name}", columns=columns
        ).to_pylist():
            descriptions[int(row["contest_number"])] = (
                row["image_description"],
                row["image_uncanny_description"],
            )
    return descriptions


def save_cartoons(samples, folder):
    os.makedirs(folder, exist_ok=True)
    tasks = get_task_dict(
        ["newyorker_caption_matching", "newyorker_caption_ranking"],
        TaskManager(include_path="src"),
    )
    contests = {(s["task"], s["doc_id"]): contest(s) for s in samples}
    for name, task in tasks.items():
        short = name.removeprefix("newyorker_caption_")
        for doc_id, doc in enumerate(task.test_docs()):
            path = f"{folder}/{contests.get((short, doc_id))}.png"
            if (short, doc_id) in contests and not os.path.exists(path):
                doc["image"].save(path)


def share(count, total):
    return f"{count}/{total} ({100 * count / total:.1f}%)" if total else "0/0"


def statistics(samples):
    for task in ("matching", "ranking"):
        items = [s for s in samples if s["task"] == task]
        wrong = [s for s in items if not s["correct"]]
        print(f"\n== {task}: {share(len(wrong), len(items))} wrong")
        print(
            "  reply not a single valid letter:",
            sum(not caption(s, pick(s)) for s in wrong),
        )
        print(
            "  wrong items by gold letter:",
            dict(sorted(Counter(s["target"] for s in wrong).items())),
            "| by chosen letter:",
            dict(sorted(Counter(pick(s) for s in wrong).items())),
        )
        if task == "ranking":
            for difficulty in ("easy", "hard"):
                subset = [s for s in items if s["doc"]["difficulty"] == difficulty]
                print(
                    f"  {difficulty} pairs wrong:",
                    share(sum(not s["correct"] for s in subset), len(subset)),
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", help="<persona>_samples.jsonl from evaluate.py")
    args = parser.parse_args()
    folder = os.path.dirname(os.path.abspath(args.samples))
    samples = [json.loads(line) for line in open(args.samples, encoding="utf-8")]
    statistics(samples)

    descriptions = scene_descriptions()
    wrong = [s for s in samples if not s["correct"]]
    with open(f"{folder}/errors.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "task",
                "item",
                "contest",
                "cartoon",
                "difficulty",
                "choices",
                "gold",
                "gold_caption",
                "reply",
                "chosen_caption",
                "scene",
                "uncanny",
                "category",
            ]
        )
        for s in wrong:
            doc = s["doc"]
            choices = doc.get("caption_choices") or [doc["caption_A"], doc["caption_B"]]
            scene, uncanny = descriptions.get(contest(s), ("", ""))
            writer.writerow(
                [
                    s["task"],
                    doc.get("pair_id") or doc["instance_id"],
                    contest(s),
                    f"cartoons/{contest(s)}.png",
                    doc.get("difficulty", ""),
                    "\n".join(f"{'ABCDE'[i]}: {c}" for i, c in enumerate(choices)),
                    s["target"],
                    caption(s, s["target"]),
                    s["reply"],
                    caption(s, pick(s)),
                    scene,
                    uncanny,
                    "",
                ]
            )
    save_cartoons(samples, f"{folder}/cartoons")
    print(
        f"\n{len(wrong)} wrong items written to {folder}/errors.csv; cartoons in {folder}/cartoons"
    )


if __name__ == "__main__":
    main()
