"""Run vLLM eval from preprocessed cache.

Two modes:
- `--mode shard`: per-rank vLLM inference over the rank's preprocessed cache.
  Invoked via `ibrun -np 8`. Reads rank from MPI env. Writes one JSONL shard
  per bench to RESULTS_DIR/<file_name>/shards/.
- `--mode aggregate`: reads all shards for a given file_name, merges in
  original sample order, computes per-bench final_acc (strict + loose
  tag-tolerant metrics), writes one JSON per bench to
  RESULTS_DIR/<file_name>/.

Correctness-critical pieces (templates, reward_fn, vision handling) live in
`config.py`. This file handles the vLLM engine + shard/aggregate plumbing only.
"""
import argparse
import json
import os
import pickle
import sys
import time

# vLLM spawns subprocesses; spawn method is required when mixing with torch
# preprocessing. Set before importing vllm.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)  # config + vendored qwen_vl_utils

import torch  # noqa: E402

from config import (  # noqa: E402
    ALL_BENCHMARKS, MODEL_FAMILIES, RESULTS_DIR, SAMPLING_KWARGS,
    build_messages, extract_answer, extract_think, get_rank_world_size,
    llm_kwargs, loose_reward_fn, reward_fn, video_cache_hash, videos_cache_file,
)


def _shard_path(file_name, bench, rank):
    return f"{RESULTS_DIR}/{file_name}/shards/eval_{bench}_{file_name}_rank{rank}.jsonl"


def _aggregate_path(file_name, bench):
    return f"{RESULTS_DIR}/{file_name}/eval_{bench}_{file_name}_greedy_output.json"


def run_shard_bench(bench, file_name, llm, sampling, rank, processor, video_hash,
                    model_family):
    videos_path = videos_cache_file(video_hash, bench, rank)
    shard_path = _shard_path(file_name, bench, rank)
    if os.path.exists(shard_path):
        print(f"[{bench}] rank {rank}: shard exists, skipping", flush=True)
        return
    if not os.path.exists(videos_path):
        print(f"[{bench}] rank {rank}: MISSING VIDEOS CACHE {videos_path}; "
              f"run preprocess first.", flush=True)
        return

    with open(videos_path, "rb") as f:
        videos = pickle.load(f)

    # Build prepared entries: render prompt + model-family media handling.
    prepared = []
    for v in videos:
        entry = {"idx": v["idx"], "sample": v["sample"]}
        if "error" in v:
            entry["error"] = v["error"]
            prepared.append(entry)
            continue
        try:
            messages = build_messages(v["sample"], model_family=model_family)
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception as e:
            entry["error"] = f"render: {type(e).__name__}: {e}"
            prepared.append(entry)
            continue
        mm_data = dict(v["multi_modal_data"])
        if model_family == "qwen2.5-vl":
            # Cached video tensors are uint8; cast back to the float32 the
            # processor expects, and pass the cached processor kwargs (fps).
            if "video" in mm_data:
                mm_data["video"] = mm_data["video"].to(torch.float32)
            entry["mm_processor_kwargs"] = v.get("mm_processor_kwargs", {})
        # internvl2.5: videos are raw (T, H, W, C) uint8 frame arrays —
        # passed to vLLM as-is; the InternVL processor handles resize/normalize.
        entry["prompt"] = prompt
        entry["multi_modal_data"] = mm_data
        prepared.append(entry)

    # Separate errored entries (no vLLM call) from live ones.
    llm_inputs = []
    entry_to_gen_idx = []  # parallel to prepared; gen_idx or None for errored
    for p in prepared:
        if "error" in p:
            entry_to_gen_idx.append(None)
        else:
            entry_to_gen_idx.append(len(llm_inputs))
            llm_input = {
                "prompt": p["prompt"],
                "multi_modal_data": p["multi_modal_data"],
            }
            if "mm_processor_kwargs" in p:
                llm_input["mm_processor_kwargs"] = p["mm_processor_kwargs"]
            llm_inputs.append(llm_input)

    print(f"[{bench}] rank {rank}: generating {len(llm_inputs)} samples "
          f"({len(prepared)-len(llm_inputs)} preprocess errors skipped)", flush=True)
    t0 = time.time()
    outputs = llm.generate(llm_inputs, sampling_params=sampling) if llm_inputs else []
    print(f"[{bench}] rank {rank}: generation {time.time()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(shard_path), exist_ok=True)
    tmp = shard_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for p, gen_idx in zip(prepared, entry_to_gen_idx):
            sample = dict(p["sample"])
            if gen_idx is None:
                sample["output"] = "<answer>error</answer>"
                sample["prediction"] = ""
                sample["reward"] = 0.0
                sample["correct"] = False
            else:
                out = outputs[gen_idx].outputs[0].text
                think = extract_think(out)
                final_ans = extract_answer(out) or out
                q_type = sample.get("problem_type", "")
                r = reward_fn(sample, out, q_type)
                sample["output"] = out
                sample["prediction"] = final_ans
                sample["reward"] = r
                sample["correct"] = r == 1.0
                if think:
                    sample["process"] = f"<think>{think}</think>"
            f.write(json.dumps({"idx": p["idx"], "sample": sample}, ensure_ascii=False) + "\n")
    os.replace(tmp, shard_path)
    print(f"[{bench}] rank {rank}: wrote {shard_path}", flush=True)


def do_shard(args):
    from transformers import AutoProcessor, AutoTokenizer
    from vllm import LLM, SamplingParams

    rank, world = get_rank_world_size()
    video_hash = video_cache_hash(args.model_path, args.model_family)
    print(f"[rank {rank}/{world}] model={args.model_path}", flush=True)
    print(f"[rank {rank}/{world}] video hash={video_hash}", flush=True)

    # Each eval model uses its own processor's chat template.
    processor = AutoProcessor.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "left"
    processor.tokenizer = tokenizer

    t0 = time.time()
    llm = LLM(model=args.model_path, **llm_kwargs(args.model_family))
    print(f"[rank {rank}] LLM ready in {time.time()-t0:.1f}s", flush=True)
    sampling = SamplingParams(**SAMPLING_KWARGS)

    benches = args.benchmarks.split(",") if args.benchmarks else ALL_BENCHMARKS
    for b in benches:
        run_shard_bench(b, args.file_name, llm, sampling, rank, processor,
                        video_hash, args.model_family)
    print(f"[rank {rank}] all shards done", flush=True)


def _annotate_loose(results):
    """Add loose_reward + answer_tagged to each sample, recomputed from the
    stored raw output text."""
    for s in results:
        out = s.get("output", "")
        s["answer_tagged"] = extract_answer(out) != ""
        s["loose_reward"] = loose_reward_fn(s, out, s.get("problem_type", ""))


def _final_acc(bench, results):
    mean_acc, mean_mra = [], []
    loose_acc, loose_mra = [], []
    for s in results:
        if s.get("problem_type") != "regression":
            mean_acc.append(s.get("reward", 0.0))
            loose_acc.append(s.get("loose_reward", 0.0))
        else:
            mean_mra.append(s.get("reward", 0.0))
            loose_mra.append(s.get("loose_reward", 0.0))
    final_acc = {"mean_acc": 0.0, "mean_mra": 0.0}
    if mean_acc:
        final_acc["mean_acc"] = float(torch.tensor(mean_acc).mean().item())
    if mean_mra:
        final_acc["mean_mra"] = float(torch.tensor(mean_mra).mean().item())

    final_acc["loose_acc"] = float(torch.tensor(loose_acc).mean().item()) if loose_acc else 0.0
    final_acc["loose_mra"] = float(torch.tensor(loose_mra).mean().item()) if loose_mra else 0.0
    final_acc["tag_rate"] = (
        sum(1 for s in results if s.get("answer_tagged")) / len(results)
        if results else 0.0
    )

    return final_acc


def _write_aggregate(bench, file_name, results):
    out_path = _aggregate_path(file_name, bench)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    final_acc = _final_acc(bench, results)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"results": results, "final_acc": [final_acc]}, f,
                  indent=2, ensure_ascii=False)
    os.replace(tmp, out_path)
    print(f"[{bench}] wrote {len(results)} samples "
          f"final_acc={final_acc} → {out_path}", flush=True)


def aggregate_bench(bench, file_name, world):
    results_by_idx = {}
    missing_ranks = []
    for rank in range(world):
        sp = _shard_path(file_name, bench, rank)
        if not os.path.exists(sp):
            missing_ranks.append(rank)
            continue
        with open(sp, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                results_by_idx[obj["idx"]] = obj["sample"]
    if missing_ranks:
        print(f"[{bench}] WARN missing shards from ranks {missing_ranks}; "
              f"aggregate is incomplete", flush=True)

    sorted_idx = sorted(results_by_idx.keys())
    results = [results_by_idx[i] for i in sorted_idx]

    _annotate_loose(results)
    _write_aggregate(bench, file_name, results)


def do_aggregate(args):
    benches = args.benchmarks.split(",") if args.benchmarks else ALL_BENCHMARKS
    for b in benches:
        aggregate_bench(b, args.file_name, args.world_size)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["shard", "aggregate"], required=True)
    p.add_argument("--file_name", required=True, help="Run label (appears in output filenames)")
    p.add_argument("--model_path", help="Required for --mode shard")
    p.add_argument("--model_family", choices=MODEL_FAMILIES, default="qwen2.5-vl",
                   help="Model family of --model_path (shard mode)")
    p.add_argument("--world_size", type=int, default=8, help="Aggregate: number of ranks")
    p.add_argument("--benchmarks", default=None, help="Comma-separated bench names; default: all from ALL_BENCHMARKS")
    args = p.parse_args()

    if args.mode == "shard":
        if not args.model_path:
            p.error("--model_path is required for --mode shard")
        do_shard(args)
    else:
        do_aggregate(args)


if __name__ == "__main__":
    main()
