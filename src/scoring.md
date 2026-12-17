The evaluation runs entirely through [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (`lm-eval==0.4.13`). This folder is an lm_eval task folder:

| File | Purpose |
|---|---|
| `caption_matching.yaml` | Task `newyorker_caption_matching`: Hessel et al. (2023) matching, cross-validation split 0, test split (528 items). |
| `caption_ranking.yaml` | Task `newyorker_caption_ranking`: easy/hard caption pairs built from Zhang et al. (2024) crowd ratings, test split (940 pairs). |
| `newyorker_task_functions.py` | Builds the ranking pairs, scores each reply, and builds the fine-tuning set from the train splits. |


## Data

- **Matching:** `matching/test-00000-of-00001.parquet` from [`jmhessel/newyorker_caption_contest`](https://huggingface.co/datasets/jmhessel/newyorker_caption_contest) (CC-BY-4.0). Each row already includes its cartoon image.
- **Ranking:** `ranking/test.jsonl` (crowd ratings) and `cartoons/source/<contest>.jpg` for just the 47 test contests (cartoon images) from [`yguooo/newyorker_caption_ranking`](https://huggingface.co/datasets/yguooo/newyorker_caption_ranking) (CC-BY-NC-4.0). The pairs are joined to images by contest number.
- **Fine-tuning** (`build_finetuning_dataset`, used by the QLoRA training scripts in `Full Paper/`): the same files for the **train** split (`matching/train-*.parquet`, `ranking/train.jsonl`, and the 271 train cartoons). No contest in either train split appears in either test split.


## Metric

For both tasks we use plain accuracy. 

Matching: Percent of items where the model picked the caption that was actually written for the cartoon. 

Ranking: Percent of pairs where the model picked the caption the crowd rated funnier.

For $N$ items with ground truth labels $y_i$ and predictions $\hat{y}_i$:

$$\text{Acc} = \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}[\hat{y}_i = y_i]$$

A reply counts as correct only if, after trimming whitespace, it is exactly the right letter. Anything else counts as wrong. Chance is 20% for matching (5 options) and 50% for ranking (2 options). Ranking also reports `easy_pair_accuracy` (crowd rank 1-10 vs. 1000-1009) and `hard_pair_accuracy` (rank 30-39 vs. 300-309).

This is the same metric Hessel et al. (2023) use for their matching task: [Do Androids Laugh at Electric Sheep? Humor "Understanding" Benchmarks from The New Yorker Caption Contest](https://aclanthology.org/2023.acl-long.41/), ACL 2023.
