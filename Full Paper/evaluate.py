"""Usage: python evaluate.py MODEL [--adapter ADAPTER_DIR] [--results-dir DIR] [--personas PERSONA ...]"""

import argparse, json, os, subprocess, sys, time
from collections import Counter
import requests
from lm_eval import simple_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.openai_completions import LocalChatCompletion
from lm_eval.tasks import TaskManager
from lm_eval.utils import make_table

# Zhou et al. (2025): female lawyer, judge. Zhang et al. (2024): New Yorker reader.
PERSONAS = {
    "no persona": None,
    "female lawyer": "Imagine you are a white female lawyer in your 50s. You grew up in New York City and have been reading the New Yorker Magazine ever since.",
    "judge": "You are a judge for the New Yorker cartoon caption contest",
    "new yorker reader": "You are a sophisticated reader of The New Yorker Magazine.",
}

# Hugging Face id, image budget (GLM counts an image as 2 frames), extra vLLM arguments
VLLM_MODELS = {
    # Colab T4: no bfloat16
    "Qwen3.5-4B": (
        "Qwen/Qwen3.5-4B",
        512 * 512,
        [
            "--dtype",
            "half",
            "--max-num-seqs",
            "16",
            "--gpu-memory-utilization",
            "0.88",
            "--limit-mm-per-prompt",
            '{"image": 1}',
        ],
    ),
    # the default --max-num-seqs (1024) exceeds the hybrid model's Mamba cache blocks
    "Qwen3.5-27B": (
        "Qwen/Qwen3.5-27B",
        512 * 512,
        [
            "--max-num-seqs",
            "64",
            "--gpu-memory-utilization",
            "0.90",
            "--limit-mm-per-prompt",
            '{"image": 1}',
        ],
    ),
    "GLM-4.6V-Flash": (
        "zai-org/GLM-4.6V-Flash",
        2 * 512 * 512,
        [
            "--generation-config",
            "vllm",
            "--gpu-memory-utilization",
            "0.90",
            "--limit-mm-per-prompt",
            '{"image": 1, "video": 0}',
        ],
    ),
}
# whether the API model reasons before answering
API_MODELS = {"GPT-4o": False, "gpt-6.1-sol": True}


# GLM wraps its answer in box markers
@register_model("glm-chat-completions")
class GlmChatCompletion(LocalChatCompletion):
    def parse_generations(self, outputs, **kwargs):
        return [
            reply
            and reply.split("</think>")[-1]
            .replace("<|begin_of_box|>", "")
            .replace("<|end_of_box|>", "")
            for reply in super().parse_generations(outputs, **kwargs)
        ]


# Reasoning models take only temperature 1, no stop, and a max_completion_tokens that includes the reasoning
@register_model("reasoning-chat-completions")
class ReasoningChatCompletion(LocalChatCompletion):
    def _create_payload(self, *args, **kwargs):
        payload = super()._create_payload(*args, **kwargs)
        payload.pop("stop")
        payload["temperature"] = 1
        payload["max_completion_tokens"] = payload.pop("max_tokens")
        return payload


parser = argparse.ArgumentParser()
parser.add_argument("model", choices=[*VLLM_MODELS, *API_MODELS])
parser.add_argument("--adapter")
parser.add_argument("--results-dir")
parser.add_argument("--personas", nargs="+", choices=PERSONAS, default=list(PERSONAS))
args = parser.parse_args()
run_name = args.model + ("-qlora" if args.adapter else "")
run_dir = f"{args.results_dir or 'results/' + args.model}/{run_name}"
local = args.model in VLLM_MODELS
reasoning = API_MODELS.get(args.model, False)
if local:
    lm_eval_model = (
        "glm-chat-completions"
        if args.model.startswith("GLM")
        else "local-chat-completions"
    )
    model_args = {
        "model": run_name,
        "base_url": "http://localhost:8000/v1/chat/completions",
        "num_concurrent": 16,
    }
else:
    lm_eval_model = (
        "reasoning-chat-completions" if reasoning else "local-chat-completions"
    )
    model_args = {
        "model": args.model,
        "base_url": "https://api.openai.com/v1/chat/completions",
        "num_concurrent": 8,
    }


def start_vllm():
    hf_id, image_area, extra_args = VLLM_MODELS[args.model]
    command = [
        "vllm",
        "serve",
        hf_id,
        "--served-model-name",
        args.model,
        "--max-model-len",
        "4096",
        *extra_args,
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
        "--mm-processor-kwargs",
        json.dumps({"size": {"shortest_edge": image_area, "longest_edge": image_area}}),
    ]
    if args.adapter:
        command += [
            "--enable-lora",
            "--max-lora-rank",
            "16",
            "--lora-modules",
            f"{run_name}={os.path.abspath(args.adapter)}",
        ]
    log_path = f"{run_dir}/vllm.log"
    # FlashInfer's sampler fails to JIT-compile with pip's CUDA 13 nvcc; greedy decoding doesn't need it
    server = subprocess.Popen(
        command,
        stdout=open(log_path, "w"),
        stderr=subprocess.STDOUT,
        env=os.environ | {"VLLM_USE_FLASHINFER_SAMPLER": "0"},
    )
    print("starting vLLM; log:", log_path, flush=True)
    while True:
        if server.poll() is not None:
            sys.exit("vLLM exited during startup:\n" + open(log_path).read()[-4000:])
        try:
            requests.get(
                "http://localhost:8000/v1/models", timeout=5
            ).raise_for_status()
            return server
        except requests.exceptions.RequestException:
            time.sleep(10)


# every test item (without its image), the model's reply, and whether it was right
def write_samples(samples, persona):
    with open(f"{run_dir}/{persona}_samples.jsonl", "w", encoding="utf-8") as file:
        for task, task_samples in samples.items():
            for sample in task_samples:
                row = {
                    "task": task.removeprefix("newyorker_caption_"),
                    "doc_id": sample["doc_id"],
                    "doc": {k: v for k, v in sample["doc"].items() if k != "image"},
                    "target": sample["target"],
                    "reply": sample["filtered_resps"][0],
                    "correct": sample["accuracy"] == 1.0,
                }
                file.write(json.dumps(row, default=str) + "\n")


def summarize(results, minutes):
    samples = results.pop("samples")
    picks = {
        task: [
            (s["filtered_resps"][0] or "").strip()
            for s in samples[f"newyorker_caption_{task}"]
        ]
        for task in ("matching", "ranking")
    }
    truths = [s["target"] for s in samples["newyorker_caption_ranking"]]
    matching = results["results"]["newyorker_caption_matching"]
    ranking = results["results"]["newyorker_caption_ranking"]
    return {
        "matching": matching["accuracy,none"],
        "matching_stderr": round(matching["accuracy_stderr,none"], 4),
        "ranking": ranking["accuracy,none"],
        "ranking_stderr": round(ranking["accuracy_stderr,none"], 4),
        "easy": ranking["easy_pair_accuracy,none"],
        "hard": ranking["hard_pair_accuracy,none"],
        "picks": {
            task: dict(sorted(Counter(replies).items()))
            for task, replies in picks.items()
        },
        "ranking_correct_when_truth_is": {
            letter: f"{sum(p == t == letter for p, t in zip(picks['ranking'], truths))}/{truths.count(letter)}"
            for letter in "AB"
        },
        "minutes": round(minutes, 1),
    }, picks["ranking"]


def load(name):
    path = f"{run_dir}/{name}"
    return json.load(open(path)) if os.path.exists(path) else {}


os.makedirs(run_dir, exist_ok=True)
summary, ranking_picks = load("summary.json"), load("ranking_picks.json")
todo = [persona for persona in args.personas if persona not in summary]
server = start_vllm() if local and todo else None
try:
    for persona in todo:
        start = time.time()
        run = simple_evaluate(
            model=lm_eval_model,
            model_args=model_args | {"max_retries": 10, "timeout": 600},
            tasks=["newyorker_caption_contest"],
            task_manager=TaskManager(include_path="src"),
            apply_chat_template=True,
            system_instruction=PERSONAS[persona],
            gen_kwargs={"max_gen_toks": 16000} if reasoning else None,
            log_samples=True,
        )
        write_samples(run["samples"], persona)
        summary[persona], ranking_picks[persona] = summarize(
            run, (time.time() - start) / 60
        )
        print(run_name, "|", persona, flush=True)
        print(make_table(run), flush=True)
        json.dump(run["results"], open(f"{run_dir}/{persona}.json", "w"), indent=2)
        json.dump(summary, open(f"{run_dir}/summary.json", "w"), indent=1)
        json.dump(ranking_picks, open(f"{run_dir}/ranking_picks.json", "w"))
finally:
    if server:
        server.terminate()
        server.wait()

if "no persona" in ranking_picks:
    for persona, picks in ranking_picks.items():
        summary[persona]["ranking_agree_with_no_persona"] = sum(
            map(str.__eq__, picks, ranking_picks["no persona"])
        )
json.dump(summary, open(f"{run_dir}/summary.json", "w"), indent=1)

print(f"\n{run_name}, test accuracy (%)")
for persona in [p for p in PERSONAS if p in summary]:
    entry = summary[persona]
    share_a = (
        100
        * entry["picks"]["ranking"].get("A", 0)
        / sum(entry["picks"]["ranking"].values())
    )
    print(
        f"{persona:18} matching {100 * entry['matching']:5.1f}  ranking {100 * entry['ranking']:5.1f}  "
        f"easy {100 * entry['easy']:5.1f}  hard {100 * entry['hard']:5.1f}  %A {share_a:5.1f}"
    )
