"""Evaluate Qwen3.5-27B or GLM-4.6V-Flash (optionally with a LoRA adapter) with every persona: vLLM server + lm_eval chat completions.
RunPod version of the Colab notebook's evaluation cells; same settings, so results are comparable with the base run.

Usage (from the repo root):
    python -u "Milestone 4/runpod/evaluate.py" Qwen3.5-27B-qlora --adapter /workspace/Qwen3.5-27B-qlora
    python -u "Milestone 4/runpod/evaluate.py" smoke --adapter /workspace/smoke/adapter --limit 32 --results-dir /workspace/smoke/results
    python -u "Milestone 4/runpod/evaluate.py" GLM-4.6V-Flash-qlora --model glm --adapter /workspace/GLM-4.6V-Flash/adapter
    python -u "Milestone 4/runpod/evaluate.py" GLM-4.6V-Flash --model glm --server hf     # Kaggle 2x T4: transformers instead of vLLM

A run whose summary.json already has every persona is skipped. The partial summary is written after each persona.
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

# 512x512 pixels of area, as in the lm_eval tasks; GLM's processor counts an image as 2 frames, so its budget is twice the area
models = {
    "qwen": {
        "hf_id": "Qwen/Qwen3.5-27B",
        "served_name": "Qwen3.5-27B",
        "image_area": 512 * 512,
        "vllm_args": [
            "--max-num-seqs",
            "64",  # default 1024 > the hybrid model's Mamba cache blocks; lm_eval sends 16 at a time
            "--limit-mm-per-prompt",
            '{"image": 1}',
        ],
        "lm_eval_model": "local-chat-completions",
        "adapter": "QLoRA, rank 16, language-model attention and MLP projections, 1 epoch on both train splits",
        "gpu": "RTX PRO 6000 Blackwell (RunPod)",
    },
    "glm": {
        "hf_id": "zai-org/GLM-4.6V-Flash",
        "served_name": "GLM-4.6V-Flash",
        "image_area": 2 * 512 * 512,
        "vllm_args": [
            "--generation-config",
            "vllm",
            "--limit-mm-per-prompt",
            '{"image": 1, "video": 0}',
        ],
        "lm_eval_model": "glm-chat-completions",
        "adapter": "QLoRA (NF4, float16, Kaggle 2x T4), rank 16, language-model attention and MLP projections, 1 epoch on both train splits",
        "gpu": None,  # read from nvidia-smi
    },
}


class GlmChatCompletion(LocalChatCompletion):
    """Chat completions with GLM's answer-box markers (and any thinking) removed from each reply."""

    def parse_generations(self, outputs, **kwargs):
        return [
            None
            if reply is None
            else reply.split("</think>")[-1]
            .replace("<|begin_of_box|>", "")
            .replace("<|end_of_box|>", "")
            for reply in super().parse_generations(outputs, **kwargs)
        ]


register_model("glm-chat-completions")(GlmChatCompletion)
personas = {
    "no persona": None,
    "female lawyer": "Imagine you are a white female lawyer in your 50s. You grew up in New York City and have been reading the New Yorker Magazine ever since.",
    "judge": "You are a judge for the New Yorker cartoon caption contest",
    "new yorker reader": "You are a sophisticated reader of The New Yorker Magazine.",
}

parser = argparse.ArgumentParser()
parser.add_argument(
    "run_name", help="the served model name and the results folder name"
)
parser.add_argument("--model", choices=list(models), default="qwen")
parser.add_argument(
    "--server",
    choices=["vllm", "hf"],
    default="vllm",
    help="hf: Milestone 4/kaggle/glm_hf_server.py (GLM only), for GPUs vLLM can't use",
)
parser.add_argument(
    "--adapter", help="LoRA adapter folder, served with vLLM --enable-lora"
)
parser.add_argument("--limit", type=int, help="items per task (smoke test)")
parser.add_argument(
    "--personas", nargs="+", default=list(personas), help="subset of persona names"
)
parser.add_argument("--results-dir", default="results")
parser.add_argument("--gpu-memory-utilization", default="0.90")
parser.add_argument("--gpu", help="for model_settings; default: the model's, or nvidia-smi's")
args = parser.parse_args()
model = models[args.model]
assert args.server == "vllm" or args.model == "glm", "--server hf supports GLM only"
personas = {name: personas[name] for name in args.personas}
run_dir = f"{args.results_dir}/{args.run_name}"
gpu = args.gpu or model["gpu"]
if gpu is None:
    names = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.split("\n")
    names = [name for name in names if name]
    gpu = f"{len(names)}x {names[0]}"
model_settings = {
    "model": model["hf_id"],
    "server": "vLLM"
    if args.server == "vllm"
    else "transformers + PEFT behind an OpenAI-compatible endpoint (Milestone 4/kaggle/glm_hf_server.py), batch size 1, layers split over the GPUs",
    "dtype": "bfloat16" if args.server == "vllm" else "float16",
    "gpu": gpu,
    "thinking": False,
    "image_area": "512x512",
    "shots": 0,
    "temperature": 0,
    "max_gen_toks": 16,
}
if args.model == "glm":
    model_settings["reply_cleanup"] = "GLM answer-box markers removed before scoring"
if args.adapter:
    model_settings["adapter"] = model["adapter"]
if args.limit:
    model_settings["limit"] = args.limit


def summarize(results, minutes):
    """One persona's entry in summary.json, plus its ranking picks; drops the logged samples, which hold every cartoon image."""
    samples = results.pop("samples")
    if args.limit:
        for task in ("matching", "ranking"):
            for sample in samples[f"newyorker_caption_{task}"][:5]:
                print(
                    f'[raw] {task}: reply={sample["resps"][0][0]!r} filtered={sample["filtered_resps"][0]!r} target={sample["target"]!r}'
                )
    picks = {
        task: [
            sample["filtered_resps"][0].strip()
            for sample in samples[f"newyorker_caption_{task}"]
        ]
        for task in ("matching", "ranking")
    }
    truths = [sample["target"] for sample in samples["newyorker_caption_ranking"]]
    matching, ranking = (
        results["results"]["newyorker_caption_matching"],
        results["results"]["newyorker_caption_ranking"],
    )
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
            letter: f"{sum(pick == truth == letter for pick, truth in zip(picks['ranking'], truths))}/{truths.count(letter)}"
            for letter in "AB"
        },
        "minutes": round(minutes, 1),
    }, picks["ranking"]


def finished():
    path = f"{run_dir}/summary.json"
    if os.path.exists(path):
        summary = json.load(open(path))
        return all(
            "ranking_agree_with_no_persona" in summary.get(persona, {})
            for persona in personas
        )
    return False


def start_server():
    if args.server == "hf":
        server_script = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "kaggle", "glm_hf_server.py"
        )
        command = [sys.executable, "-u", server_script, model["hf_id"], "--base-name", model["served_name"]]
        if args.adapter:
            command += ["--adapter", args.adapter, "--adapter-name", args.run_name]
        return launch(command)
    image_size = {
        "size": {"shortest_edge": model["image_area"], "longest_edge": model["image_area"]}
    }
    command = [
        "vllm",
        "serve",
        model["hf_id"],
        "--served-model-name",
        model["served_name"],
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        args.gpu_memory_utilization,
        *model["vllm_args"],
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
        "--mm-processor-kwargs",
        json.dumps(image_size),
    ]
    if args.adapter:
        command += [
            "--enable-lora",
            "--max-lora-rank",
            "16",
            "--lora-modules",
            f"{args.run_name}={os.path.abspath(args.adapter)}",
        ]
    return launch(command)


def launch(command):
    log_path = f"{run_dir}/vllm.log" if args.server == "vllm" else f"{run_dir}/server.log"
    # FlashInfer's sampler is JIT-compiled at startup, and pip's CUDA 13 nvcc rejects its bundled CCCL headers
    # ("CUDA compiler and CUDA toolkit headers are incompatible"); greedy decoding doesn't need it.
    env = os.environ | {"VLLM_USE_FLASHINFER_SAMPLER": "0"}
    server = subprocess.Popen(
        command, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env
    )
    print("starting the server; log:", log_path, flush=True)
    while True:
        if server.poll() is not None:
            sys.exit("the server exited during startup:\n" + open(log_path).read()[-4000:])
        try:
            served = requests.get("http://localhost:8000/v1/models", timeout=5).json()
            print("server ready, serving", [m["id"] for m in served["data"]], flush=True)
            return server
        except requests.exceptions.RequestException:
            time.sleep(10)


def main():
    os.makedirs(run_dir, exist_ok=True)
    if finished():
        print(args.run_name, "already evaluated:", f"{run_dir}/summary.json")
        return
    server = start_server()
    try:
        ranking_picks, summary = {}, {
            "model_settings": model_settings | {"date": date.today().isoformat()}
        }
        for persona_name, persona_prompt in personas.items():
            start = time.time()
            run = simple_evaluate(
                model=model["lm_eval_model"],
                model_args={
                    "model": args.run_name if args.adapter else model["served_name"],
                    "base_url": "http://localhost:8000/v1/chat/completions",
                    # the hf server answers one request at a time; more in flight would only wait (and time out)
                    "num_concurrent": 16 if args.server == "vllm" else 4,
                    "max_retries": 10,
                    "timeout": 600,
                },
                tasks=["newyorker_caption_contest"],
                task_manager=TaskManager(include_path="src"),
                apply_chat_template=True,
                system_instruction=persona_prompt,
                log_samples=True,
                limit=args.limit,
            )
            summary[persona_name], ranking_picks[persona_name] = summarize(
                run, (time.time() - start) / 60
            )
            print(args.run_name, "|", persona_name, flush=True)
            print(make_table(run), flush=True)
            json.dump(
                run["results"], open(f"{run_dir}/{persona_name}.json", "w"), indent=2
            )
            json.dump(
                summary, open(f"{run_dir}/summary.json", "w"), indent=1
            )  # partial results survive a crash

        if "no persona" in ranking_picks:
            for persona_name, picks in ranking_picks.items():
                summary[persona_name]["ranking_agree_with_no_persona"] = sum(
                    map(str.__eq__, picks, ranking_picks["no persona"])
                )
        json.dump(summary, open(f"{run_dir}/summary.json", "w"), indent=1)
        json.dump(ranking_picks, open(f"{run_dir}/ranking_picks.json", "w"))
        print(json.dumps(summary, indent=1))
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
