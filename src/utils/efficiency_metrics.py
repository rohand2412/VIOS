"""Param counter for Qwen2.5-VL FLOPs accounting.

Returns (N_LLM, N_ViT): non-embedding param counts of the language backbone
and the vision encoder. Used by the offline FLOPs computation script along
with the per-step token counts logged by the trainer (see trainer/vios_trainer.py
and the baseline's vllm_grpo_trainer_modified.py).

"Non-embedding" excludes:
  - embed_tokens / lm_head (LLM token vocabulary projection)
  - patch_embed (ViT patch projection)

These exclusions match the Kaplan/Chinchilla convention where the 6N·tokens
cost models the dense transformer FLOPs, not the lookup-table embedding cost.
"""

from typing import Tuple

import torch.nn as nn


_LLM_EMBED_NAMES = ("embed_tokens", "lm_head")
_VIT_EMBED_NAMES = ("patch_embed",)


def _sum_params(module: nn.Module, exclude_names: tuple[str, ...]) -> int:
    """Sum parameter counts of `module`, skipping submodules whose qualified
    name contains any of `exclude_names` as a path component."""
    total = 0
    for name, param in module.named_parameters():
        parts = name.split(".")
        if any(ex in parts for ex in exclude_names):
            continue
        total += getattr(param, "ds_numel", param.numel())
    return total


def count_params(model: nn.Module) -> Tuple[int, int]:
    """Return (N_LLM, N_ViT) for a Qwen2.5-VL conditional generation model.

    Supports both layouts:
      - Old (transformers <=4.x): `model.model` is the LLM backbone,
        `model.visual` is the ViT.
      - New (transformers 5.x): `model.model` is a Qwen2_5_VLModel wrapper
        containing `model.model.language_model` (LLM) and
        `model.model.visual` (ViT). `lm_head` remains on the outer model.
    """
    # Locate the ViT: try the outer attribute first, then nested under model.
    visual_module = None
    if hasattr(model, "visual") and isinstance(model.visual, nn.Module):
        visual_module = model.visual
    elif hasattr(model, "model") and hasattr(model.model, "visual"):
        candidate = model.model.visual
        if isinstance(candidate, nn.Module):
            visual_module = candidate

    # Locate the LLM backbone.
    llm_module = None
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        candidate = inner.language_model
        if isinstance(candidate, nn.Module):
            llm_module = candidate
    elif inner is not None and not hasattr(inner, "visual"):
        # Old layout: `model.model` IS the LLM (not a Qwen2_5_VLModel wrapper).
        llm_module = inner

    if llm_module is None or visual_module is None:
        outer_keys = list(getattr(model, "_modules", {}).keys())
        inner_keys = list(getattr(inner, "_modules", {}).keys()) if inner is not None else []
        raise ValueError(
            "count_params could not locate the LLM backbone and ViT. "
            f"Outer modules: {outer_keys}. Inner modules: {inner_keys}."
        )

    n_llm = _sum_params(llm_module, _LLM_EMBED_NAMES)
    n_vit = _sum_params(visual_module, _VIT_EMBED_NAMES)

    return n_llm, n_vit
