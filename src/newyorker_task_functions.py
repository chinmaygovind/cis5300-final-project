import hashlib
import math
import os
import random

import PIL.Image
from datasets import Dataset, Image, Sequence, load_dataset
from huggingface_hub import snapshot_download
from lm_eval.tasks import get_task_dict

HESSEL_DATASET_REPO = "jmhessel/newyorker_caption_contest"
HESSEL_DATASET_COMMIT = (
    "d81cbab7d0392708d5371d3a4960e69261824db4"  # keep in sync with caption_matching.yaml
)
ZHANG_DATASET_REPO = "yguooo/newyorker_caption_ranking"
ZHANG_DATASET_COMMIT = (
    "1cd70477b6a99a473690a25a2fed359f75184c64"  # keep in sync with caption_ranking.yaml
)
MILESTONE_1_SHUFFLE_SEED = 5300
# Milestone 1 drew A/B slots with one RNG over train (5420 pairs), then dev (880), then test
SHUFFLE_DRAWS_BEFORE_SPLIT = {"train": 0, "test": 5420 + 880}
# 0-indexed crowd ranks (0 = funniest): easy = #1-10 vs #1000-1009, hard = #30-39 vs #300-309
FUNNY_AND_UNFUNNY_RANKS_BY_DIFFICULTY = {
    "easy": (range(0, 10), range(999, 1009)),
    "hard": (range(29, 39), range(299, 309)),
}
# Every cartoon is resized to 512x512 pixels of area (aspect ratio kept), for every model, in evaluation and training
IMAGE_AREA = 512 * 512


def resize_to_fixed_area(image):
    scale = math.sqrt(IMAGE_AREA / (image.width * image.height))
    return image.convert("RGB").resize(
        (round(image.width * scale), round(image.height * scale)),
        PIL.Image.Resampling.BICUBIC,
    )


def resize_matching_images(matching_items):
    return matching_items.map(
        lambda item: {"image": resize_to_fixed_area(item["image"])}
    )


def build_ranking_test_pairs(test_caption_ratings):
    return build_ranking_pairs(test_caption_ratings, "test")


def build_ranking_pairs(caption_ratings, split):
    """20 caption pairs per contest, each joined to that contest's cartoon (downloaded once from Zhang's repo and resized)."""
    contests = sorted(set(caption_ratings["contest_number"]))
    zhang_snapshot_folder = snapshot_download(
        ZHANG_DATASET_REPO,
        repo_type="dataset",
        revision=ZHANG_DATASET_COMMIT,
        allow_patterns=[f"cartoons/source/{contest}.jpg" for contest in contests],
    )
    cartoon_by_contest = {
        contest: resize_to_fixed_area(
            PIL.Image.open(f"{zhang_snapshot_folder}/cartoons/source/{contest}.jpg")
        )
        for contest in contests
    }
    caption_by_contest_and_rank = {
        (contest, rank): caption
        for contest, rank, caption in zip(
            caption_ratings["contest_number"],
            caption_ratings["rank"],
            caption_ratings["caption"],
        )
    }

    slot_shuffler = random.Random(MILESTONE_1_SHUFFLE_SEED)
    for _ in range(SHUFFLE_DRAWS_BEFORE_SPLIT[split]):
        slot_shuffler.random()

    pairs = []
    for contest in contests:
        for difficulty, (
            funny_ranks,
            unfunny_ranks,
        ) in FUNNY_AND_UNFUNNY_RANKS_BY_DIFFICULTY.items():
            for pair_index, (funny_rank, unfunny_rank) in enumerate(
                zip(funny_ranks, unfunny_ranks)
            ):
                funnier_caption = caption_by_contest_and_rank[contest, funny_rank]
                less_funny_caption = caption_by_contest_and_rank[contest, unfunny_rank]
                if slot_shuffler.random() < 0.5:
                    caption_A, caption_B, label = (
                        funnier_caption,
                        less_funny_caption,
                        "A",
                    )
                else:
                    caption_A, caption_B, label = (
                        less_funny_caption,
                        funnier_caption,
                        "B",
                    )
                pairs.append(
                    {
                        "pair_id": f"{contest}_{difficulty}_{pair_index}",
                        "difficulty": difficulty,
                        "caption_A": caption_A,
                        "caption_B": caption_B,
                        "label": label,
                        "image": cartoon_by_contest[contest],
                    }
                )
    return Dataset.from_list(pairs).cast_column("image", Image())


def save_image_once(image_bytes, image_folder):
    """Writes an encoded image to image_folder under its content hash (once per distinct image) and returns its path."""
    path = os.path.join(image_folder, hashlib.sha1(image_bytes).hexdigest())
    if not os.path.exists(path):
        with open(path, "wb") as image_file:
            image_file.write(image_bytes)
    return path


def build_finetuning_dataset(task_manager, image_folder="finetuning_images"):
    """Train-split items of both tasks, prompted exactly as lm_eval prompts the test split (thinking off), in TRL's prompt-completion format.
    Images are referenced by path in image_folder: all their bytes in one dataset exceed what one Arrow array holds (2 GB)."""
    image_folder = os.path.abspath(image_folder)
    os.makedirs(image_folder, exist_ok=True)
    matching_train_items = resize_matching_images(
        load_dataset(
            HESSEL_DATASET_REPO,
            revision=HESSEL_DATASET_COMMIT,
            split="train",
            data_files="matching/train-*.parquet",
        )
    )
    ranking_train_caption_ratings = load_dataset(
        ZHANG_DATASET_REPO,
        revision=ZHANG_DATASET_COMMIT,
        split="train",
        data_files="ranking/train.jsonl",
    )
    ranking_train_pairs = build_ranking_pairs(ranking_train_caption_ratings, "train")
    newyorker_tasks = get_task_dict(
        ["newyorker_caption_matching", "newyorker_caption_ranking"], task_manager
    )

    examples = []
    for task_name, train_items in [
        ("newyorker_caption_matching", matching_train_items),
        ("newyorker_caption_ranking", ranking_train_pairs),
    ]:
        task = newyorker_tasks[task_name]
        for item in train_items.cast_column("image", Image(decode=False)):
            examples.append(
                {
                    "prompt": [{"role": "user", "content": task.doc_to_text(item)}],
                    "completion": [
                        {"role": "assistant", "content": task.doc_to_target(item)}
                    ],
                    "images": [save_image_once(item["image"]["bytes"], image_folder)],
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            )
    return (
        Dataset.from_list(examples)
        .cast_column("images", Sequence(Image()))
        .shuffle(seed=MILESTONE_1_SHUFFLE_SEED)
    )


def score_reply_against_label(doc, model_replies):
    """Right only if the whole reply is the correct letter. Ranking pairs also count toward their difficulty."""
    is_correct = float(model_replies[0].strip() == doc["label"])
    scores = {"accuracy": is_correct}
    if "difficulty" in doc:
        scores[f'{doc["difficulty"]}_pair_accuracy'] = is_correct
    return scores
