"""Evaluate Qwen3.5-27B (optionally with a LoRA adapter) with every persona: vLLM server + lm_eval chat completions.
RunPod version of the Colab notebook's evaluation cells; same settings, so results are comparable with the base run.

Usage (from the repo root):
    python -u "Milestone 4/runpod/evaluate.py" Qwen3.5-27B-qlora --adapter /workspace/Qwen3.5-27B-qlora
    python -u "Milestone 4/runpod/evaluate.py" smoke --adapter /workspace/smoke/adapter --limit 32 --results-dir /workspace/smoke/results

A run whose summary.json already has every persona is skipped. The partial summary is written after each persona.
"""

import argparse, json, os, subprocess, sys, time
from collections import Counter
from datetime import date
import requests
from lm_eval import simple_evaluate
from lm_eval.tasks import TaskManager
from lm_eval.utils import make_table

QWEN_27B = "Qwen/Qwen3.5-27B"
fixed_image_size = {
    "size": {"shortest_edge": 512 * 512, "longest_edge": 512 * 512}
}  # 512x512 pixels of area, as in the lm_eval tasks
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
parser.add_argument(
    "--adapter", help="LoRA adapter folder, served with vLLM --enable-lora"
)
parser.add_argument("--limit", type=int, help="items per task (smoke test)")
parser.add_argument(
    "--personas", nargs="+", default=list(personas), help="subset of persona names"
)
parser.add_argument("--results-dir", default="results")
parser.add_argument("--gpu-memory-utilization", default="0.90")
parser.add_argument("--gpu", default="RTX PRO 6000 Blackwell (RunPod)")
args = parser.parse_args()
personas = {name: personas[name] for name in args.personas}
run_dir = f"{args.results_dir}/{args.run_name}"
model_settings = {
    "model": QWEN_27B,
    "server": "vLLM",
    "dtype": "bfloat16",
    "gpu": args.gpu,
    "thinking": False,
    "image_area": "512x512",
    "shots": 0,
    "temperature": 0,
    "max_gen_toks": 16,
}
if args.adapter:
    model_settings["adapter"] = (
        "QLoRA, rank 16, language-model attention and MLP projections, 1 epoch on both train splits"
    )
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
    command = [
        "vllm",
        "serve",
        QWEN_27B,
        "--served-model-name",
        "Qwen3.5-27B",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        args.gpu_memory_utilization,
        "--max-num-seqs",
        "64",  # default 1024 > the hybrid model's Mamba cache blocks; lm_eval sends 16 at a time
        "--limit-mm-per-prompt",
        '{"image": 1}',
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
        "--mm-processor-kwargs",
        json.dumps(fixed_image_size),
    ]
    if args.adapter:
        command += [
            "--enable-lora",
            "--max-lora-rank",
            "16",
            "--lora-modules",
            f"{args.run_name}={os.path.abspath(args.adapter)}",
        ]
    log_path = f"{run_dir}/vllm.log"
    # FlashInfer's sampler is JIT-compiled at startup, and pip's CUDA 13 nvcc rejects its bundled CCCL headers
    # ("CUDA compiler and CUDA toolkit headers are incompatible"); greedy decoding doesn't need it.
    env = os.environ | {"VLLM_USE_FLASHINFER_SAMPLER": "0"}
    server = subprocess.Popen(
        command, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env
    )
    print("starting vLLM; log:", log_path, flush=True)
    while True:
        if server.poll() is not None:
            sys.exit("vLLM exited during startup:\n" + open(log_path).read()[-4000:])
        try:
            served = requests.get("http://localhost:8000/v1/models", timeout=5).json()
            print("vLLM ready, serving", [m["id"] for m in served["data"]], flush=True)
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
                model="local-chat-completions",
                model_args={
                    "model": args.run_name if args.adapter else "Qwen3.5-27B",
                    "base_url": "http://localhost:8000/v1/chat/completions",
                    "num_concurrent": 16,
                    "max_retries": 10,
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
        print(json.dumps(summary, indent=1))
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
