"""Offline FLOPs computation from logged token counts.

Reads per-microbatch token counts from one of three input modes (wandb run,
CSV export, or trainer text log) and produces a per-step + cumulative FLOPs
trace using the Kaplan / Chinchilla approximation:

    fwd+bwd:   6 * N * tokens
    fwd only:  2 * N * tokens

Each pass is bucketed by which subnetwork does the work (LLM backbone vs ViT)
because the two networks see different token streams (the LLM sees text +
visual placeholders; the ViT sees patches only).

Inputs (param counts; from wandb config when present, else CLI overrides):
    n_llm_params : non-embedding LLM backbone params
    n_vit_params : non-embedding ViT params
    gradient_accumulation_steps : read from wandb config; 1 in our runs

Per-microbatch metrics expected in the input rows:
    tokens/student_fwdbwd_llm    -- 6 * N_LLM cost (both methods)
    tokens/student_fwdbwd_vit    -- 6 * N_ViT cost (both methods)
    tokens/teacher_fwd_llm       -- 2 * N_LLM      (VIOS only)
    tokens/teacher_fwd_vit       -- 2 * N_ViT      (VIOS only)
    tokens/contra_fwd_llm        -- 2 * N_LLM      (VIOS only)
    tokens/contra_fwd_vit        -- 2 * N_ViT      (VIOS only)
    tokens/ref_fwd_llm           -- 2 * N_LLM      (baseline only; KL ref pass)
    tokens/ref_fwd_vit           -- 2 * N_ViT      (baseline only)
    tokens/vllm_prefill_llm      -- 2 * N_LLM      (both)
    tokens/vllm_prefill_vit      -- 2 * N_ViT      (both)
    tokens/vllm_decode_llm       -- 2 * N_LLM      (both; decode is text-only)
    samples_step                 -- per-microbatch sum across ranks

Note: the baseline in temporal mode runs vLLM twice per microbatch (one normal,
one with frame-shuffled video). Both passes are already absorbed into
tokens/vllm_prefill_* and tokens/vllm_decode_llm in the trainer.

Usage:
    python tools/compute_flops.py --log /path/to/train.out
    python tools/compute_flops.py --run-path entity/project/run_id
    python tools/compute_flops.py --csv path/to/history.csv --n-llm 6.526e9 --n-vit 6.75e8
"""

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

# (param_count_kind, fwd_or_bwd) for each metric key.
_BUCKETS = {
    "tokens/student_fwdbwd_llm": ("llm", "6N"),
    "tokens/student_fwdbwd_vit": ("vit", "6N"),
    "tokens/teacher_fwd_llm":    ("llm", "2N"),
    "tokens/teacher_fwd_vit":    ("vit", "2N"),
    "tokens/contra_fwd_llm":     ("llm", "2N"),
    "tokens/contra_fwd_vit":     ("vit", "2N"),
    "tokens/ref_fwd_llm":        ("llm", "2N"),
    "tokens/ref_fwd_vit":        ("vit", "2N"),
    "tokens/vllm_prefill_llm":   ("llm", "2N"),
    "tokens/vllm_prefill_vit":   ("vit", "2N"),
    "tokens/vllm_decode_llm":    ("llm", "2N"),
}

_VIOS_ONLY = {"tokens/teacher_fwd_llm", "tokens/teacher_fwd_vit",
              "tokens/contra_fwd_llm", "tokens/contra_fwd_vit"}
_GRPO_ONLY = {"tokens/ref_fwd_llm", "tokens/ref_fwd_vit"}


def _coef(mult: str) -> float:
    return 6.0 if mult == "6N" else 2.0


def per_step_flops(row: Dict[str, float], n_llm: float, n_vit: float,
                   grad_accum: int = 1) -> float:
    """Total FLOPs for one optimizer step from a row of logged token counts."""
    flops = 0.0
    for key, (kind, mult) in _BUCKETS.items():
        tokens = row.get(key, 0.0) or 0.0
        n = n_llm if kind == "llm" else n_vit
        flops += _coef(mult) * n * tokens
    return flops * grad_accum


def per_step_samples(row: Dict[str, float], grad_accum: int = 1) -> float:
    return (row.get("samples_step", 0.0) or 0.0) * grad_accum


def per_step_tokens_generated(row: Dict[str, float], grad_accum: int = 1) -> float:
    """Tokens generated = vLLM completion tokens."""
    return (row.get("tokens/vllm_decode_llm", 0.0) or 0.0) * grad_accum


# ---------------------------------------------------------------------------
# Input modes
# ---------------------------------------------------------------------------

_DICT_RE = re.compile(r"\{'loss': .*?\}")


def stream_rows_from_log(path: str) -> Iterable[Dict[str, float]]:
    """Parse the trainer's per-step `{'loss': ...}` print dicts from a text log.

    Each line in the log ends with a Python-literal dict where the keys are
    bare strings and the values are stringified floats. ast.literal_eval
    handles the dict; we then coerce string-numeric values to floats.
    """
    text = Path(path).read_text(errors="replace")
    rows = []
    for m in _DICT_RE.finditer(text):
        try:
            d = ast.literal_eval(m.group(0))
        except (SyntaxError, ValueError):
            continue
        out = {}
        for k, v in d.items():
            if isinstance(v, str):
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
            else:
                out[k] = v
        rows.append(out)
    return rows


def _token_rows(rows: Iterable[Dict]) -> list:
    """Keep the rows with token counters, under the names used in _BUCKETS.

    The HF Trainer logs every metric to wandb with a `train/` prefix.
    """
    rows = [{k.removeprefix("train/"): v for k, v in row.items()} for row in rows]
    return [row for row in rows if any(row.get(key) is not None for key in _BUCKETS)]


def stream_rows_from_wandb(run_path: str) -> Tuple[Iterable, Optional[float], Optional[float], int]:
    import wandb
    api = wandb.Api()
    run = api.run(run_path)
    n_llm = run.config.get("n_llm_params")
    n_vit = run.config.get("n_vit_params")
    grad_accum = run.config.get("gradient_accumulation_steps", 1)
    history = _token_rows(run.scan_history())
    return history, n_llm, n_vit, grad_accum


def stream_rows_from_csv(csv_path: str):
    import csv
    rows = []
    with open(csv_path) as f:
        for raw in csv.DictReader(f):
            row = {}
            for k, v in raw.items():
                if v in ("", None):
                    continue
                try:
                    row[k] = float(v)
                except ValueError:
                    row[k] = v
            rows.append(row)
    return _token_rows(rows)


# ---------------------------------------------------------------------------
# Method detection + breakdown
# ---------------------------------------------------------------------------

def detect_method(rows) -> str:
    keys = set()
    for r in rows:
        keys.update(r.keys())
    has_vios = bool(keys & _VIOS_ONLY)
    has_grpo = bool(keys & _GRPO_ONLY)
    if has_vios and not has_grpo:
        return "VIOS"
    if has_grpo and not has_vios:
        return "Baseline (GRPO)"
    if has_vios and has_grpo:
        return "BOTH? (unexpected)"
    return "unknown"


def bucket_breakdown(rows, n_llm: float, n_vit: float, grad_accum: int) -> Dict:
    """Return cumulative-token and cumulative-FLOP totals per bucket."""
    out = {}
    for key, (kind, mult) in _BUCKETS.items():
        cum_tok = sum((r.get(key, 0.0) or 0.0) for r in rows) * grad_accum
        if cum_tok == 0:
            continue
        n = n_llm if kind == "llm" else n_vit
        cum_flops = _coef(mult) * n * cum_tok
        out[key] = {
            "tokens": cum_tok,
            "kind": kind,
            "mult": mult,
            "n": n,
            "coef": _coef(mult),
            "flops": cum_flops,
        }
    return out


def format_breakdown(breakdown: Dict, total_flops: float) -> str:
    header = (
        f"  {'Bucket':32s} {'cum tokens':>12s} {'coef':>5s}  "
        f"{'N':>11s}  {'FLOPs':>12s}  {'%':>6s}"
    )
    lines = [header, "  " + "-" * (len(header) - 2)]
    for key, b in sorted(breakdown.items(), key=lambda kv: -kv[1]["flops"]):
        pct = 100.0 * b["flops"] / total_flops if total_flops else 0.0
        lines.append(
            f"  {key:32s} {b['tokens']:12.3e} {b['coef']:5.0f}  "
            f"{b['n']:11.3e}  {b['flops']:12.3e}  {pct:5.1f}%"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--log", help="trainer text log (stdout of a training run)")
    src.add_argument("--run-path", help="wandb run path entity/project/run_id")
    src.add_argument("--csv", help="path to a wandb-exported history CSV")
    p.add_argument("--n-llm", type=float, default=None,
                   help="LLM non-embedding params. Default: wandb config when "
                        "available, else Qwen2.5-VL-7B = 6.526e9")
    p.add_argument("--n-vit", type=float, default=None,
                   help="ViT non-embedding params. Default: wandb config when "
                        "available, else Qwen2.5-VL-7B = 6.750e8")
    p.add_argument("--grad-accum", type=int, default=None,
                   help="gradient_accumulation_steps (default 1, or wandb config)")
    p.add_argument("--out", help="write per-step JSON trace here")
    p.add_argument("--label", help="optional label printed in the summary header")
    args = p.parse_args()

    # Qwen2.5-VL-7B non-embedding param counts (the published comparison)
    default_n_llm, default_n_vit = 6.526e9, 6.750e8

    if args.log:
        rows = stream_rows_from_log(args.log)
        n_llm = args.n_llm if args.n_llm is not None else default_n_llm
        n_vit = args.n_vit if args.n_vit is not None else default_n_vit
        grad_accum = args.grad_accum or 1
        source = f"log:{args.log}"
    elif args.run_path:
        rows, n_llm, n_vit, grad_accum = stream_rows_from_wandb(args.run_path)
        # Explicit CLI values win; otherwise use the wandb config, falling
        # back to the 7B defaults if the run logged no param counts (or 0).
        if args.n_llm is not None:
            n_llm = args.n_llm
        elif not n_llm:
            n_llm = default_n_llm
        if args.n_vit is not None:
            n_vit = args.n_vit
        elif not n_vit:
            n_vit = default_n_vit
        if args.grad_accum is not None:
            grad_accum = args.grad_accum
        source = f"wandb:{args.run_path}"
    else:
        rows = stream_rows_from_csv(args.csv)
        n_llm = args.n_llm if args.n_llm is not None else default_n_llm
        n_vit = args.n_vit if args.n_vit is not None else default_n_vit
        grad_accum = args.grad_accum or 1
        source = f"csv:{args.csv}"

    if not rows:
        sys.exit(f"no rows parsed from {source}")
    if n_llm is None or n_vit is None:
        sys.exit("n_llm / n_vit not available; pass --n-llm and --n-vit")

    n_llm, n_vit, grad_accum = float(n_llm), float(n_vit), int(grad_accum)
    method = detect_method(rows)

    cum_flops = cum_samples = cum_decode = 0.0
    trace = []
    for i, row in enumerate(rows):
        f = per_step_flops(row, n_llm, n_vit, grad_accum)
        s = per_step_samples(row, grad_accum)
        d = per_step_tokens_generated(row, grad_accum)
        cum_flops += f
        cum_samples += s
        cum_decode += d
        trace.append({
            "step": int(row.get("_step", row.get("step", i + 1))),
            "flops_step": f,
            "samples_step": s,
            "tokens_generated_step": d,
            "cum_flops": cum_flops,
            "cum_samples": cum_samples,
            "cum_tokens_generated": cum_decode,
            "loss": row.get("loss") or row.get("main_loss"),
        })

    breakdown = bucket_breakdown(rows, n_llm, n_vit, grad_accum)

    label = f" [{args.label}]" if args.label else ""
    print(f"=== compute_flops{label} — {source} ===")
    print(f"  detected method  : {method}")
    print(f"  N_LLM            : {n_llm:.3e}")
    print(f"  N_ViT            : {n_vit:.3e}")
    print(f"  grad_accum       : {grad_accum}")
    print(f"  microbatch rows  : {len(rows)}")
    print()
    print("  Per-bucket cumulative breakdown:")
    print(format_breakdown(breakdown, cum_flops))
    print()
    print(f"  cum FLOPs                : {cum_flops:.3e}")
    print(f"  cum samples              : {cum_samples:.0f}")
    print(f"  cum tokens generated     : {cum_decode:.0f}")
    print(f"  per-step avg FLOPs       : {cum_flops / max(1, len(rows)):.3e}")
    print(f"  per-step avg samples     : {cum_samples / max(1, len(rows)):.2f}")
    print(f"  per-step avg tok-gen     : {cum_decode / max(1, len(rows)):.2f}")

    if args.out:
        Path(args.out).write_text(
            json.dumps({
                "source": source,
                "method": method,
                "n_llm_params": n_llm,
                "n_vit_params": n_vit,
                "grad_accum": grad_accum,
                "breakdown": {k: {kk: v for kk, v in b.items()} for k, b in breakdown.items()},
                "trace": trace,
            }, indent=2)
        )


if __name__ == "__main__":
    main()
