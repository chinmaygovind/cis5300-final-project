"""Evaluate one model, zero-shot, on the test splits of caption matching and caption ranking, once per system prompt.

Every model is queried through lm_eval's chat-completions interface: open-weight models behind a local vLLM server
(optionally with a LoRA adapter), API models through the OpenAI endpoint (OPENAI_API_KEY in the environment).

Usage (from Full Paper/):
    python evaluate.py Qwen3.5-27B
    python evaluate.py Qwen3.5-27B --adapter results/Qwen3.5-27B/adapter
    python evaluate.py gpt-6.1-sol --results-dir /content/drive/MyDrive/results/gpt-6.1-sol

Writes <results-dir>/<run>/ (<run> is the model name, plus "-qlora" with an adapter): one lm_eval results file per
system prompt, summary.json and ranking_picks.json. A rerun skips the system prompts already evaluated.
"""

import argparse, json, os, subprocess, sys, time
from collections import Counter
from datetime import date
import requests
from lm_eval import simple_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.openai_completions import LocalChatCompletion
from lm_eval.tasks import TaskManager
from lm_eval.utils import make_table

# System prompts verbatim from Zhou et al. (2025) (female lawyer, judge) and Zhang et al. (2024) (New Yorker reader)
PERSONAS = {
    "no persona": None,
    "female lawyer": "Imagine you are a white female lawyer in your 50s. You grew up in New York City and have been reading the New Yorker Magazine ever since.",
    "judge": "You are a judge for the New Yorker cartoon caption contest",
    "new yorker reader": "You are a sophisticated reader of The New Yorker Magazine.",
}

# Open-weight models: Hugging Face id, image budget, extra vLLM arguments. Every image is 512x512 pixels of area;
# GLM's processor counts an image as 2 frames, so its budget is twice the area.
VLLM_MODELS = {
    # Colab T4: no bfloat16
    "Qwen3.5-4B": ("Qwen/Qwen3.5-4B", 512 * 512,
                   ["--dtype", "half", "--max-num-seqs", "16", "--gpu-memory-utilization", "0.88",
                    "--limit-mm-per-prompt", '{"image": 1}']),
    # the default --max-num-seqs (1024) exceeds the hybrid model's Mamba cache blocks
    "Qwen3.5-27B": ("Qwen/Qwen3.5-27B", 512 * 512,
                    ["--max-num-seqs", "64", "--gpu-memory-utilization", "0.90",
                     "--limit-mm-per-prompt", '{"image": 1}']),
    "GLM-4.6V-Flash": ("zai-org/GLM-4.6V-Flash", 2 * 512 * 512,
                       ["--generation-config", "vllm", "--gpu-memory-utilization", "0.90",
                        "--limit-mm-per-prompt", '{"image": 1, "video": 0}']),
}
# API models: model name on the endpoint, whether it reasons before answering
API_MODELS = {"GPT-4o": ("gpt-4o", False), "gpt-6.1-sol": ("gpt-6.1-sol", True)}


@register_model("glm-chat-completions")
class GlmChatCompletion(LocalChatCompletion):
    """GLM wraps its answer in box markers; they are removed before scoring."""

    def parse_generations(self, outputs, **kwargs):
        return [None if reply is None else
                reply.split("</think>")[-1].replace("<|begin_of_box|>", "").replace("<|end_of_box|>", "")
                for reply in super().parse_generations(outputs, **kwargs)]


@register_model("reasoning-chat-completions")
class ReasoningChatCompletion(LocalChatCompletion):
    """Reasoning models take only temperature 1, no `stop`, and `max_completion_tokens` (a budget that includes the reasoning)."""

    def _create_payload(self, *args, **kwargs):
        payload = super()._create_payload(*args, **kwargs)
        payload.pop("stop")
        payload["temperature"] = 1
        payload["max_completion_tokens"] = payload.pop("max_tokens")
        return payload


parser = argparse.ArgumentParser()
parser.add_argument("model", choices=[*VLLM_MODELS, *API_MODELS])
parser.add_argument("--adapter", help="LoRA adapter folder (open-weight models)")
parser.add_argument("--results-dir", help="default: results/<model>")
args = parser.parse_args()
local = args.model in VLLM_MODELS
run_name = args.model + ("-qlora" if args.adapter else "")
run_dir = f"{args.results_dir or 'results/' + args.model}/{run_name}"

if local:
    hf_id, image_area, vllm_args = VLLM_MODELS[args.model]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().split("\n")[0]
    lm_eval_model = "glm-chat-completions" if args.model.startswith("GLM") else "local-chat-completions"
    model_args = {"model": run_name, "base_url": "http://localhost:8000/v1/chat/completions", "num_concurrent": 16}
    reasoning = False
    settings = {"model": hf_id, "server": "vLLM", "dtype": "float16" if "half" in vllm_args else "bfloat16", "gpu": gpu}
    if args.adapter:
        settings["adapter"] = "QLoRA, rank 16, language-model attention and MLP projections, 1 epoch on both train splits"
else:
    api_name, reasoning = API_MODELS[args.model]
    lm_eval_model = "reasoning-chat-completions" if reasoning else "local-chat-completions"
    model_args = {"model": api_name, "base_url": "https://api.openai.com/v1/chat/completions", "num_concurrent": 8}
    settings = {"model": api_name, "server": "OpenAI API (chat completions)"}
max_gen_toks = 16000 if reasoning else 16
settings |= {"thinking": reasoning, "image_area": "512x512", "shots": 0, "temperature": 1 if reasoning else 0,
             "max_gen_toks": max_gen_toks, "date": date.today().isoformat()}


def start_vllm():
    command = ["vllm", "serve", hf_id, "--served-model-name", args.model, "--max-model-len", "4096", *vllm_args,
               "--default-chat-template-kwargs", '{"enable_thinking": false}',
               "--mm-processor-kwargs", json.dumps({"size": {"shortest_edge": image_area, "longest_edge": image_area}})]
    if args.adapter:
        command += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"{run_name}={os.path.abspath(args.adapter)}"]
    log_path = f"{run_dir}/vllm.log"
    # FlashInfer's sampler is JIT-compiled at startup and fails with pip's CUDA 13 nvcc; greedy decoding doesn't need it
    server = subprocess.Popen(command, stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
                              env=os.environ | {"VLLM_USE_FLASHINFER_SAMPLER": "0"})
    print("starting vLLM; log:", log_path, flush=True)
    while True:
        if server.poll() is not None:
            sys.exit("vLLM exited during startup:\n" + open(log_path).read()[-4000:])
        try:
            requests.get("http://localhost:8000/v1/models", timeout=5).raise_for_status()
            print("vLLM ready", flush=True)
            return server
        except requests.exceptions.RequestException:
            time.sleep(10)


def summarize(results, minutes):
    """One system prompt's entry in summary.json, plus its ranking picks (the logged samples, which hold every image, are dropped)."""
    samples = results.pop("samples")
    picks = {task: [(sample["filtered_resps"][0] or "").strip() for sample in samples[f"newyorker_caption_{task}"]]
             for task in ("matching", "ranking")}
    truths = [sample["target"] for sample in samples["newyorker_caption_ranking"]]
    matching = results["results"]["newyorker_caption_matching"]
    ranking = results["results"]["newyorker_caption_ranking"]
    return {
        "matching": matching["accuracy,none"],
        "matching_stderr": round(matching["accuracy_stderr,none"], 4),
        "ranking": ranking["accuracy,none"],
        "ranking_stderr": round(ranking["accuracy_stderr,none"], 4),
        "easy": ranking["easy_pair_accuracy,none"],
        "hard": ranking["hard_pair_accuracy,none"],
        "picks": {task: dict(sorted(Counter(replies).items())) for task, replies in picks.items()},
        "ranking_correct_when_truth_is": {
            letter: f"{sum(pick == truth == letter for pick, truth in zip(picks['ranking'], truths))}/{truths.count(letter)}"
            for letter in "AB"},
        "minutes": round(minutes, 1),
    }, picks["ranking"]


def load(name, default):
    path = f"{run_dir}/{name}"
    return json.load(open(path)) if os.path.exists(path) else default


def main():
    os.makedirs(run_dir, exist_ok=True)
    summary = load("summary.json", {"model_settings": settings})
    ranking_picks = load("ranking_picks.json", {})
    todo = [persona for persona in PERSONAS if persona not in summary]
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
                gen_kwargs={"max_gen_toks": max_gen_toks} if reasoning else None,
                log_samples=True,
            )
            summary[persona], ranking_picks[persona] = summarize(run, (time.time() - start) / 60)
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
            summary[persona]["ranking_agree_with_no_persona"] = sum(map(str.__eq__, picks, ranking_picks["no persona"]))
    json.dump(summary, open(f"{run_dir}/summary.json", "w"), indent=1)

    print(f"\n{run_name}, test accuracy (%)")
    for persona in PERSONAS:
        entry = summary[persona]
        share_a = 100 * entry["picks"]["ranking"].get("A", 0) / sum(entry["picks"]["ranking"].values())
        print(f"{persona:18} matching {100 * entry['matching']:5.1f}  ranking {100 * entry['ranking']:5.1f}  "
              f"easy {100 * entry['easy']:5.1f}  hard {100 * entry['hard']:5.1f}  %A {share_a:5.1f}")


if __name__ == "__main__":
    main()
