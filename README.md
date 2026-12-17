# CIS 5300 Final Project: Cartoon Caption Matching and Humor Ranking

Alex Yang, Maggie Du, Chinmay Govind, Celia Tung

The final code is in `Full Paper/`:

| Path | What it does |
|---|---|
| `src/` | lm-evaluation-harness task definitions (`caption_matching.yaml`, `caption_ranking.yaml`) and their Python hooks; GLM training loop (`glm.py`) and STaR helpers (`star.py`) |
| `evaluate.py` | Evaluates one model with every system prompt (local models through vLLM, GPT models through the OpenAI API) |
| `train_qwen_qlora.py`, `train_glm_qlora.py` | QLoRA fine-tuning of Qwen3.5-27B and GLM-4.6V-Flash |
| `train_glm_star.py`, `evaluate_glm_star.py` | STaR rationale generation, fine-tuning and evaluation for GLM-4.6V-Flash |
| `error_analysis.py` | Exports the wrong answers of one run to a CSV with the cartoons |
| `runpod/` | Setup and run scripts for the RunPod GPU runs |
| `notebooks/` | Colab and Kaggle notebooks for the API models and the free-tier GLM runs |

Example: `cd "Full Paper" && pip install -r requirements.txt && python evaluate.py GPT-4o`

The `Milestone *` folders hold earlier milestone work.
