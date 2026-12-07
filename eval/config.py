"""Shared config for the eval pipeline.

Question templates and reward_fn are shared across model families.

Model-family switch (`model_family`):
- "qwen2.5-vl": vision goes through the vendored qwen_vl_utils
  (eval/qwen_vl_utils). Vision kwargs come from env vars
  (VIDEO_MAX_PIXELS_PER_FRAME, FPS_MAX_FRAMES) set in the launch script.
- "internvl2.5": native InternVL vision — 32 uniformly sampled frames per
  video (middle-of-segment, matching the training pipeline), tiling/resize
  handled by the model's own processor configs inside vLLM.

Paths are configurable via env vars (defaults are relative to the repo root):
  VIOS_EVAL_RUNS_DIR   — cache + results         (default: <repo>/eval-runs)
  VIOS_BENCHMARKS_DIR  — eval_<bench>.json files (default: <repo>/benchmarks)
  VIOS_MEDIA_ROOT      — benchmark media         (default: <repo>/benchmark-media)
"""
import hashlib
import os
import re

import numpy as np
import torch


MODEL_FAMILIES = ("qwen2.5-vl", "internvl2.5")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EVAL_RUNS_DIR = os.environ.get("VIOS_EVAL_RUNS_DIR", f"{_REPO_ROOT}/eval-runs")
BENCHMARKS_DIR = os.environ.get("VIOS_BENCHMARKS_DIR", f"{_REPO_ROOT}/benchmarks")
MEDIA_ROOT = os.environ.get("VIOS_MEDIA_ROOT", f"{_REPO_ROOT}/benchmark-media")
CACHE_DIR = f"{EVAL_RUNS_DIR}/cache"
RESULTS_DIR = f"{EVAL_RUNS_DIR}/results"

# Keys the qwen2.5-vl preprocess cache (see video_cache_hash). Any
# Qwen2.5-VL-family model works — they share the same image_processor config.
PROCESSOR_PATH = os.environ.get("VIOS_PROCESSOR_PATH", "Qwen/Qwen2.5-VL-7B-Instruct")

# Frames sampled per video for internvl2.5, matching the training pipeline
# (32 x 256 tokens per frame).
EVAL_NUM_FRAMES = 32

# InternVL2.5's native default system message — injected explicitly because
# the HF chat template does not include it (same as training).
SYSTEM_MESSAGE = (
    "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。"
)


# ---------------------------------------------------------------------------
# Benchmarks and their media roots
# ---------------------------------------------------------------------------
ALL_BENCHMARKS = [
    "mvbench", "tempcompass", "videomme", "videommmu", "vsibench", "mmvu",
    "mlvu", "longvideobench", "tvbench", "videomathqa", "scivideobench",
    "minerva",
]

BENCH_ROOTS = {
    "mvbench":          f"{MEDIA_ROOT}/MVBench/video",
    "tempcompass":      f"{MEDIA_ROOT}/TempCompass/videos",
    "videomme":         f"{MEDIA_ROOT}/VideoMME/data",
    "videommmu":        f"{MEDIA_ROOT}/VideoMMMU/flat",
    "vsibench":         f"{MEDIA_ROOT}/VSIBench",
    "mmvu":             f"{MEDIA_ROOT}/MMVU",
    "mlvu":             f"{MEDIA_ROOT}/MLVU",
    "longvideobench":   f"{MEDIA_ROOT}/LongVideoBench/videos",
    "tvbench":          f"{MEDIA_ROOT}/TVBench/video",
    "videomathqa":      f"{MEDIA_ROOT}/VideoMathQA",
    "scivideobench":    f"{MEDIA_ROOT}/SciVideoBench",
    "minerva":          f"{MEDIA_ROOT}/MINERVA",
}

_PATH_PREFIX_TO_BENCH = {
    "./Evaluation/MVBench":                        "mvbench",
    "./Evaluation/TempCompass":                    "tempcompass",
    "./Evaluation/VideoMME":                       "videomme",
    "./Evaluation/VideoMMMU":                      "videommmu",
    "./Evaluation/VSIBench":                       "vsibench",
    "./Evaluation/MMVU":                           "mmvu",
    "./Evaluation/MLVU":                           "mlvu",
    "./Evaluation/LongVideoBench":                 "longvideobench",
    "./Evaluation/TVBench":                        "tvbench",
    "./Evaluation/VideoMathQA":                    "videomathqa",
    "./Evaluation/SciVideoBench":                  "scivideobench",
    "./Evaluation/MINERVA":                        "minerva",
}


def resolve_media_path(rel_path: str) -> str:
    for prefix, bench in _PATH_PREFIX_TO_BENCH.items():
        if rel_path.startswith(prefix):
            return BENCH_ROOTS[bench] + rel_path[len(prefix):]
    raise ValueError(f"Unknown path prefix: {rel_path}")


# ---------------------------------------------------------------------------
# Native InternVL frame sampling (mirrors the trainer's _sample_video_frames):
# middle frame of each uniform segment, decord.
# ---------------------------------------------------------------------------
def sample_video_frames(video_path, num_segments=EVAL_NUM_FRAMES):
    """Returns (num_segments, 448, 448, C) uint8 array; short videos yield
    repeated frames, matching InternVL's get_index(sample='middle').

    Frames are pre-resized to 448x448 with PIL BICUBIC — the InternVL
    authors' own frame transform (T.Resize((448,448), BICUBIC) on PIL) —
    which keeps the cache ~10x smaller than raw-resolution frames and makes
    the processor's internal resize a no-op.
    """
    from decord import VideoReader, cpu
    from PIL import Image

    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    vlen = len(vr)
    edges = np.linspace(0, vlen, num_segments + 1)
    indices = ((edges[:-1] + edges[1:]) / 2).astype(int).clip(0, vlen - 1)
    frames = vr.get_batch(indices).asnumpy()
    return np.stack([
        np.asarray(Image.fromarray(f).resize((448, 448), Image.BICUBIC))
        for f in frames
    ])


# ---------------------------------------------------------------------------
# vLLM config
# ---------------------------------------------------------------------------
SAMPLING_KWARGS = dict(
    temperature=0.1,
    top_p=0.001,
    max_tokens=1024,
    stop_token_ids=[],
)


def llm_kwargs(model_family):
    return dict(
        tensor_parallel_size=torch.cuda.device_count(),
        max_model_len=8192 * 2,
        # internvl2.5 uses 0.75 (not 0.8): on GH200 the OS page cache spills
        # into HBM after the preprocess phase streams the video pickles, and
        # vLLM's startup check refuses to boot if free < util * total. 0.75
        # keeps margin on the worst node.
        gpu_memory_utilization=0.75 if model_family == "internvl2.5" else 0.8,
        limit_mm_per_prompt={"image": 1, "video": 1},
    )


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
QUESTION_TEMPLATE = (
    "{Question}\n"
    "Please think about this question as if you were a human pondering deeply. "
    "Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions "
    "It's encouraged to include self-reflection or verification in the reasoning process. "
    "Provide your detailed reasoning between the <think> and </think> tags, and then give your final answer between the <answer> and </answer> tags."
)

TYPE_TEMPLATE = {
    "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
    "numerical":       " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "OCR":             " Please transcribe text from the image/video clearly and provide your text answer within the <answer> </answer> tags.",
    "free-form":       " Please provide your text answer within the <answer> </answer> tags.",
    "regression":      " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
}


# ---------------------------------------------------------------------------
# Extraction / reward
# ---------------------------------------------------------------------------
def extract_think(output_str):
    m = re.search(r"<think>\s*(.*?)\s*</think>", output_str, re.DOTALL)
    return m.group(1).strip() if m else ""


def extract_answer(text):
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def normalize_number(num_str):
    try:
        return float(num_str.replace(",", ""))
    except Exception:
        return None


def mean_relative_accuracy(pred, target, start=0.5, end=0.95, interval=0.05):
    if not torch.is_tensor(pred):
        pred = torch.tensor(pred, dtype=torch.float32)
    if not torch.is_tensor(target):
        target = torch.tensor(target, dtype=torch.float32)
    epsilon = 1e-8
    rel_error = torch.abs(pred - target) / (torch.abs(target) + epsilon)
    thresholds = torch.arange(start, end + interval / 2, interval, dtype=torch.float32)
    return (rel_error < (1 - thresholds)).float().mean().item()


def reward_fn(sample, model_output, question_type):
    try:
        output_ans = extract_answer(model_output)
        if output_ans == "":
            output_ans = model_output
        gt_ans = extract_answer(sample.get("solution", ""))
        if question_type == "multiple choice":
            return 1.0 if output_ans.strip() == gt_ans.strip() else 0.0
        elif question_type == "numerical":
            gt_has_decimal = ("." in gt_ans) or ("," in gt_ans)
            out_has_decimal = ("." in output_ans) or ("," in output_ans)
            if gt_has_decimal != out_has_decimal:
                return 0.0
            gt_number = normalize_number(gt_ans)
            out_number = normalize_number(output_ans)
            if gt_number is None or out_number is None:
                return 0.0
            return 1.0 if round(gt_number, 2) == round(out_number, 2) else 0.0
        elif question_type == "regression":
            gt_number = normalize_number(gt_ans)
            out_number = normalize_number(output_ans)
            if gt_number is None or out_number is None:
                return 0.0
            return mean_relative_accuracy(out_number, gt_number)
        else:
            return 0.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Loose (tag-tolerant) scoring — evaluation-fairness variant.
#
# Strict reward_fn scores 0 whenever a model answers correctly but omits the
# <answer> tags, which deflates base models that don't natively emit the tag
# format (and conflates format acquisition with capability gains across
# training). loose_reward_fn extracts a best-guess answer from untagged
# output via deterministic per-type fallbacks, then applies the SAME
# comparison semantics as reward_fn. It is applied uniformly to every
# checkpoint, so no model is scored on formatting. Tagged outputs use the
# tagged answer, so loose == strict whenever the model complies.
# ---------------------------------------------------------------------------
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _answer_region(output_str):
    """Text after the last </think> — the model's post-reasoning region."""
    idx = output_str.rfind("</think>")
    return output_str[idx + len("</think>"):] if idx != -1 else output_str


def _option_letters(sample):
    """Valid option letters for an MC sample (options look like 'A. text')."""
    letters = []
    for op in sample.get("options") or []:
        m = re.match(r"\(?([A-Za-z])[).:]", op.strip())
        if m:
            letters.append(m.group(1).upper())
    return letters or ["A", "B", "C", "D", "E"]


def loose_extract_answer(sample, output_str, question_type):
    """Best-guess answer: strict <answer> tags first, else per-type fallback
    on the post-</think> region. Returns "" if nothing extractable."""
    tagged = extract_answer(output_str)
    if tagged != "":
        return tagged
    region = _answer_region(output_str)
    if question_type == "multiple choice":
        letters = _option_letters(sample)
        # Explicit declarations ("the answer is B", "Answer: (b)"), last wins
        decl = [
            d.upper()
            for d in re.findall(
                r"answer\s*(?:is|:)?\s*\**\(?([A-Za-z])\)?\b", region, re.IGNORECASE
            )
            if d.upper() in letters
        ]
        if decl:
            return decl[-1]
        # Last standalone option letter (uppercase only — a lowercase 'a' is
        # usually the article, not option A)
        standalone = [t for t in re.findall(r"\b([A-Z])\b", region) if t in letters]
        if standalone:
            return standalone[-1]
    elif question_type in ("numerical", "regression"):
        m = _NUMBER_RE.findall(region)
        if m:
            return m[-1]
    return ""


def loose_reward_fn(sample, model_output, question_type):
    """reward_fn with loose extraction. The comparison branches below mirror
    reward_fn verbatim — only the extraction differs."""
    try:
        output_ans = loose_extract_answer(sample, model_output, question_type)
        if output_ans == "":
            output_ans = model_output
        gt_ans = extract_answer(sample.get("solution", ""))
        if question_type == "multiple choice":
            return 1.0 if output_ans.strip() == gt_ans.strip() else 0.0
        elif question_type == "numerical":
            gt_has_decimal = ("." in gt_ans) or ("," in gt_ans)
            out_has_decimal = ("." in output_ans) or ("," in output_ans)
            if gt_has_decimal != out_has_decimal:
                return 0.0
            gt_number = normalize_number(gt_ans)
            out_number = normalize_number(output_ans)
            if gt_number is None or out_number is None:
                return 0.0
            return 1.0 if round(gt_number, 2) == round(out_number, 2) else 0.0
        elif question_type == "regression":
            gt_number = normalize_number(gt_ans)
            out_number = normalize_number(output_ans)
            if gt_number is None or out_number is None:
                return 0.0
            return mean_relative_accuracy(out_number, gt_number)
        else:
            return 0.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Message builder.
# internvl2.5 prepends the model's native system turn (matches training).
# ---------------------------------------------------------------------------
def build_messages(sample, model_family="qwen2.5-vl"):
    if sample["problem_type"] == "multiple choice":
        question = sample["problem"] + "Options:\n"
        for op in sample["options"]:
            question += op + "\n"
    else:
        question = sample["problem"]

    media_type = "video" if sample["data_type"] == "frame" else sample["data_type"]
    abs_path = resolve_media_path(sample["path"])

    user_turn = {
        "role": "user",
        "content": [
            {"type": media_type, media_type: abs_path},
            {
                "type": "text",
                "text": QUESTION_TEMPLATE.format(Question=question) + TYPE_TEMPLATE[sample["problem_type"]],
            },
        ],
    }
    if model_family == "internvl2.5":
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_MESSAGE}],
            },
            user_turn,
        ]
    return [user_turn]


# ---------------------------------------------------------------------------
# Cache namespacing: the preprocess cache is keyed on everything that affects
# the decoded video data, so different model families (and different vision
# settings) never share pickles.
# ---------------------------------------------------------------------------
def video_cache_hash(processor_path, model_family="qwen2.5-vl"):
    """Short hash of everything that affects the cached video data.

    qwen2.5-vl: patch sizes + the env vars qwen_vl_utils reads at import
    time. Excludes image_processor_type (slow vs fast class name differs
    across saved configs but produces identical tensors for the video path).
    All Qwen2.5-VL-family models share the same hash, so one preprocess run
    covers them all.

    internvl2.5: the cache stores RAW uint8 frames (no model-specific
    resize/normalize — that happens inside vLLM's processor), so only the
    sampling scheme matters; processor_path is unused.
    """
    if model_family == "internvl2.5":
        payload = ("internvl-448-frames", EVAL_NUM_FRAMES, "middle", 448)
        return hashlib.sha256(repr(payload).encode()).hexdigest()[:10]

    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(processor_path)
    ip = proc.image_processor
    payload = (
        getattr(ip, "patch_size", None),
        getattr(ip, "temporal_patch_size", None),
        getattr(ip, "merge_size", None),
        os.environ.get("VIDEO_MAX_PIXELS_PER_FRAME", ""),
        os.environ.get("FPS_MAX_FRAMES", ""),
    )
    return hashlib.sha256(repr(payload).encode()).hexdigest()[:10]


def videos_cache_file(video_hash, bench, rank):
    """Model-family-scoped: decoded video data (uint8) + sample metadata."""
    return f"{CACHE_DIR}/videos/{video_hash}/{bench}_rank{rank}.pkl"


# ---------------------------------------------------------------------------
# MPI rank discovery (ibrun on TACC exports OMPI_* or PMI_* env vars)
# ---------------------------------------------------------------------------
def get_rank_world_size():
    rank = int(os.environ.get("OMPI_COMM_WORLD_RANK",
               os.environ.get("PMI_RANK", "0")))
    world = int(os.environ.get("OMPI_COMM_WORLD_SIZE",
                os.environ.get("PMI_SIZE", "1")))
    return rank, world
