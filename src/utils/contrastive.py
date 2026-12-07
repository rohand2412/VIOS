"""Vision-removal contrastive loss for VIOS self-distillation.

Provides:
  - Vision removal for building the no-vision contrastive prompts
  - The contrastive loss, gap-gated (published config) or un-gated (ablation)

The gate is normalized per-sequence with min-max and centered to mean=1
("unit" centering) — the configuration used for all published runs.
"""

import copy
from typing import Optional

import torch
from torch import Tensor

from utils.jsd_loss import generalized_jsd_loss, fused_lm_head_jsd_loss


# ---------------------------------------------------------------------------
# Vision removal
# ---------------------------------------------------------------------------

def create_no_vision_msgs(msgs: list[dict]) -> list[dict]:
    """Strip vision content from messages, returning text-only version."""
    no_vision = copy.deepcopy(msgs)
    for entry in no_vision:
        if "content" in entry and isinstance(entry["content"], list):
            for sub in entry["content"]:
                if isinstance(sub, dict):
                    for k in [k for k, v in sub.items() if v is None]:
                        del sub[k]
    # Media lives in the user turn (the last message; msgs[0] may be a system turn)
    no_vision[-1]["content"] = [
        c for c in no_vision[-1]["content"]
        if c.get("type") not in ("image", "video")
    ]
    return no_vision


# ---------------------------------------------------------------------------
# Contrastive loss
# ---------------------------------------------------------------------------

def compute_contrastive_loss(
    student_logits: Tensor,
    contrastive_logits: Tensor,
    mask: Tensor,
    gate: bool = True,
    beta: float = 0.5,
    temperature: float = 1.0,
    # gate-specific
    teacher_logits: Optional[Tensor] = None,
    gate_contrastive_logits: Optional[Tensor] = None,
    # Pre-computed gate-side d_teacher (memory optimization). When set,
    # the teacher-side gate JSD is not recomputed — saves having to keep
    # the teacher's no-vision logits alive in the caller. Same shape and
    # temperature as the inline computation would produce.
    precomputed_d_teacher: Optional[Tensor] = None,
    # When set, treat student_logits and contrastive_logits as HIDDEN STATES
    # [B, C, hidden] and apply this (student) lm_head to both per chunk inside
    # fused_lm_head_jsd_loss. Avoids ever materializing the full [B, C, V]
    # student logits tensor.
    student_lm_head=None,
) -> tuple[Tensor, Optional[Tensor]]:
    """Compute the vision-removal contrastive loss.

    Returns ``(loss, gate_values)`` where *loss* is always meant to be
    **added** to the total training loss:

    - ``gate=False``: returns ``-JSD(student, student_no_vision)`` (adding
      it subtracts → maximises divergence from the no-vision distribution).
    - ``gate=True``: returns ``-(gate · JSD) / count``, weighted by the
      min-max-normalized, unit-centered per-token gap gate
      ``JSD(teacher, teacher_nv) − JSD(student, student_nv)``.

    *gate_values* is only non-None when ``gate=True``.

    ``temperature`` is applied to both sides of every JSD.
    ``gate_contrastive_logits`` (the teacher's no-vision logits) feed the
    gate's teacher-side JSD; ``contrastive_logits`` are used if unset.
    """
    jsd_kwargs = dict(beta=beta, temperature=temperature)

    # Dispatcher: when a student_lm_head is provided, the first arg is
    # student hidden states and we run lm_head fused with JSD chunk-by-chunk
    # to avoid materializing the full [B, C, V] student logits tensor.
    # Otherwise fall back to the original logits-based path.
    def _student_jsd(student_input, target_input, mask, **kwargs):
        if student_lm_head is None:
            return generalized_jsd_loss(student_input, target_input, mask, **kwargs)
        return fused_lm_head_jsd_loss(
            hidden_a=student_input,
            hidden_b=target_input,
            mask=mask,
            lm_head_a=student_lm_head,
            lm_head_b=student_lm_head,
            **kwargs,
        )

    # Number of examples that actually contribute (rows with any unmasked
    # tokens); normally this equals batch size.
    tokens_per_example = mask.sum(dim=1)                    # [B]
    contributing = (tokens_per_example > 0).sum().clamp(min=1)  # scalar

    # Student–no-vision divergence (gradients through student). Used directly
    # as the loss term, and reused (detached) as the gate's student side.
    d_sc = _student_jsd(student_logits, contrastive_logits, mask, **jsd_kwargs)

    if not gate:
        per_example = d_sc.sum(dim=1) / tokens_per_example.clamp(min=1)
        return -(per_example.sum() / contributing), None

    if teacher_logits is None and precomputed_d_teacher is None:
        raise ValueError("Gated contrastive requires teacher_logits or precomputed_d_teacher")

    with torch.no_grad():
        # Gap gate: JSD(teacher, teacher_nv) - JSD(student, student_nv)
        # Positive where teacher relies on vision more than student
        if precomputed_d_teacher is not None:
            d_teacher = precomputed_d_teacher
        else:
            gate_contra = gate_contrastive_logits if gate_contrastive_logits is not None else contrastive_logits
            d_teacher = generalized_jsd_loss(teacher_logits, gate_contra, mask, **jsd_kwargs)
        d_tn = d_teacher - d_sc.detach()

        mask_f = mask.float()
        tpe = tokens_per_example.clamp(min=1).unsqueeze(1)     # [B, 1]

        # Per-sequence min-max: maps directly to [0, 1], no sigmoid needed.
        d_masked = d_tn.clone()
        d_masked[mask == 0] = float("inf")
        d_min = d_masked.min(dim=1, keepdim=True).values     # [B, 1]
        d_masked[mask == 0] = float("-inf")
        d_max = d_masked.max(dim=1, keepdim=True).values     # [B, 1]
        gate_values = (d_tn - d_min) / (d_max - d_min).clamp(min=1e-6)
        gate_values = gate_values * mask_f  # zero out padding

        # Zero out fully-masked rows.  Normalization produces NaN for
        # these rows (inf/-inf), and NaN * 0 = NaN so mask multiplication
        # alone cannot recover.  Use masked_fill to overwrite NaN with 0.
        fully_masked = (tokens_per_example == 0).unsqueeze(1)  # [B, 1]
        gate_values = gate_values.masked_fill(fully_masked, 0.0)

    # Normalize to mean=1: preserves relative reweighting without scaling loss
    gate_mean = (gate_values * mask_f).sum(dim=1, keepdim=True) / tpe
    gate_values = gate_values / gate_mean.clamp(min=1e-6)

    per_example = (gate_values * d_sc * mask).sum(dim=1) / tokens_per_example.clamp(min=1)
    return -(per_example.sum() / contributing), gate_values
