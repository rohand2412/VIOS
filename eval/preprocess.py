"""Preprocess eval benchmarks: decode videos, pickle per-rank to a cache
directory keyed on the model family's vision scheme.

Writes:  cache/videos/<video_hash>/<bench>_rank<i>.pkl
         one per (bench, rank): list of
         {idx, sample, multi_modal_data[, mm_processor_kwargs]} or
         {idx, sample, error}

- qwen2.5-vl: videos decoded with the vendored qwen_vl_utils, verified to
  hold integer values, and stored as uint8 tensors (lossless size
  reduction).
- internvl2.5: videos stored as RAW (T, 448, 448, C) uint8 frame arrays
  (InternVL-style middle-of-segment sampling; no model-specific normalize —
  that happens inside vLLM's processor at eval time).

Prompts are rendered on the fly at eval time (see run_eval.py) — rendering
is sub-second per bench, not worth caching.

Run via `ibrun -np 8 python eval/preprocess.py [--model_family <family>]`.
Idempotent: skips any (video_hash, bench, rank) whose cache pickle already exists.
"""
import argparse
import json
import os
import pickle
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)  # config + vendored qwen_vl_utils

import torch  # noqa: E402

from config import (  # noqa: E402
    ALL_BENCHMARKS, BENCHMARKS_DIR, MODEL_FAMILIES, PROCESSOR_PATH,
    build_messages, get_rank_world_size, resolve_media_path,
    sample_video_frames, video_cache_hash, videos_cache_file,
)


def _integer_check(v):
    """Return max |x - round(x)| — 0.0 iff every value is a discrete integer."""
    return (v - v.round()).abs().max().item()


def decode_videos_qwen(bench_name, rank, world, data, my_indices, video_hash):
    """Decode videos with qwen_vl_utils, integer-check, cast to uint8, pickle."""
    from qwen_vl_utils import process_vision_info

    videos_path = videos_cache_file(video_hash, bench_name, rank)
    entries = []
    max_frac_err = 0.0
    non_integer_count = 0
    t0 = time.time()
    for j, idx in enumerate(my_indices):
        sample = data[idx]
        entry = {"idx": idx, "sample": sample}
        try:
            messages = build_messages(sample, model_family="qwen2.5-vl")
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                messages, return_video_kwargs=True
            )
            mm_data = {}
            mm_kw = {}
            v = video_inputs[0]
            err = _integer_check(v)
            max_frac_err = max(max_frac_err, err)
            if err > 1e-6:
                non_integer_count += 1
            mm_data["video"] = v.to(torch.uint8)
            for k, vk in video_kwargs.items():
                mm_kw[k] = vk[0]
            entry["multi_modal_data"] = mm_data
            entry["mm_processor_kwargs"] = mm_kw
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            print(f"[{bench_name}] rank {rank} idx {idx} FAIL: {entry['error']}", flush=True)
        entries.append(entry)
        if (j + 1) % 50 == 0:
            print(f"[{bench_name}] rank {rank}: {j+1}/{len(my_indices)} "
                  f"({time.time()-t0:.1f}s) max_frac_err={max_frac_err:.2e} "
                  f"non_integer={non_integer_count}", flush=True)

    _write_cache(videos_path, entries, bench_name, rank, t0)


def decode_videos_internvl(bench_name, rank, world, data, my_indices, video_hash):
    """Sample frames per video (InternVL-native), pickle as uint8."""
    videos_path = videos_cache_file(video_hash, bench_name, rank)
    entries = []
    t0 = time.time()
    for j, idx in enumerate(my_indices):
        sample = data[idx]
        entry = {"idx": idx, "sample": sample}
        try:
            abs_path = resolve_media_path(sample["path"])
            entry["multi_modal_data"] = {"video": sample_video_frames(abs_path)}
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            print(f"[{bench_name}] rank {rank} idx {idx} FAIL: {entry['error']}", flush=True)
        entries.append(entry)
        if (j + 1) % 50 == 0:
            print(f"[{bench_name}] rank {rank}: {j+1}/{len(my_indices)} "
                  f"({time.time()-t0:.1f}s)", flush=True)

    _write_cache(videos_path, entries, bench_name, rank, t0)


def _write_cache(videos_path, entries, bench_name, rank, t0):
    os.makedirs(os.path.dirname(videos_path), exist_ok=True)
    tmp = videos_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(entries, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, videos_path)
    ok = sum(1 for e in entries if "error" not in e)
    print(f"[{bench_name}] rank {rank}: decoded {len(entries)} entries "
          f"({ok} ok, {len(entries)-ok} errors) in {time.time()-t0:.1f}s "
          f"→ {videos_path}", flush=True)


def preprocess_bench(bench_name, rank, world, video_hash, model_family):
    videos_path = videos_cache_file(video_hash, bench_name, rank)
    if os.path.exists(videos_path):
        print(f"[{bench_name}] rank {rank}: cache exists, skipping", flush=True)
        return

    src = f"{BENCHMARKS_DIR}/eval_{bench_name}.json"
    with open(src) as f:
        data = json.load(f)
    my_indices = list(range(rank, len(data), world))
    print(f"[{bench_name}] rank {rank}: {len(my_indices)}/{len(data)} samples", flush=True)

    if model_family == "internvl2.5":
        decode_videos_internvl(bench_name, rank, world, data, my_indices, video_hash)
    else:
        decode_videos_qwen(bench_name, rank, world, data, my_indices, video_hash)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_family", choices=MODEL_FAMILIES, default="qwen2.5-vl",
                   help="Model family the cache is built for.")
    p.add_argument("--processor_path", default=PROCESSOR_PATH,
                   help="qwen2.5-vl: model whose image_processor config keys the "
                        "videos cache (the whole Qwen2.5-VL family shares one "
                        "hash). Ignored for internvl2.5 (raw frames are "
                        "model-agnostic).")
    p.add_argument("--benchmarks", default=None,
                   help="Comma-separated bench names; default: all from ALL_BENCHMARKS")
    args = p.parse_args()

    rank, world = get_rank_world_size()
    video_hash = video_cache_hash(args.processor_path, args.model_family)
    print(f"[rank {rank}/{world}] model_family={args.model_family}", flush=True)
    print(f"[rank {rank}/{world}] video hash={video_hash}", flush=True)

    benches = args.benchmarks.split(",") if args.benchmarks else ALL_BENCHMARKS
    for b in benches:
        preprocess_bench(b, rank, world, video_hash, args.model_family)
    print(f"[rank {rank}] all done", flush=True)


if __name__ == "__main__":
    main()
