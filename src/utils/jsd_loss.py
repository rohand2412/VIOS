"""Generalized Jensen-Shannon Divergence loss for self-distillation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def _jsd_chunk(student_logits, teacher_logits, temperature, beta):
    """KL/JSD for a single sequence chunk — checkpointed to save memory."""
    s_lp = F.log_softmax(student_logits / temperature, dim=-1)
    t_lp = F.log_softmax(teacher_logits / temperature, dim=-1)
    if beta == 0:
        jsd = F.kl_div(s_lp, t_lp, reduction="none", log_target=True)
    elif beta == 1:
        jsd = F.kl_div(t_lp, s_lp, reduction="none", log_target=True)
    else:
        log_beta = torch.log(beta)
        mixture = torch.logsumexp(torch.stack([s_lp + torch.log1p(-beta), t_lp + log_beta]), dim=0)
        kl_t = F.kl_div(mixture, t_lp, reduction="none", log_target=True)
        kl_s = F.kl_div(mixture, s_lp, reduction="none", log_target=True)
        jsd = beta * kl_t + (1 - beta) * kl_s
    return jsd.sum(dim=-1)


def _pair_jsd_chunk(hidden_a_chunk, hidden_b_chunk, lm_head_a, lm_head_b, temperature, beta):
    """LM heads + JSD for a single sequence chunk — checkpointed.

    Computes JSD between lm_head_a(hidden_a) and lm_head_b(hidden_b).
    lm_head modules are called via their Module.forward so DeepSpeed ZeRO-3's
    allgather hooks fire per chunk. Per-chunk transient memory is small
    ([B, chunk, V] for two logits tensors, freed at chunk end via the
    checkpoint).

    The b-side is treated as a constant — no gradient flows through lm_head_b
    or hidden_b. Mirrors the original semantics where the contrastive logits
    (e.g., the no-vision forward's logits) were a no_grad tensor used as a
    target.
    """
    logits_a = lm_head_a(hidden_a_chunk)
    # Apply lm_head_b under no_grad so the b-side does not contribute
    # gradient to lm_head_b's weights nor to hidden_b.
    with torch.no_grad():
        logits_b = lm_head_b(hidden_b_chunk)
    return _jsd_chunk(logits_a, logits_b, temperature, beta)


def fused_lm_head_jsd_loss(
    hidden_a: Tensor,
    hidden_b: Tensor,
    mask: Tensor,
    lm_head_a: nn.Module,
    lm_head_b: nn.Module,
    beta: float = 0.5,
    temperature: float = 1.0,
    chunk_size: int = 512,
) -> Tensor:
    """Memory-efficient JSD that fuses the lm_heads into chunked computation.

    Equivalent to generalized_jsd_loss(lm_head_a(hidden_a),
    lm_head_b(hidden_b), mask, ...). Per chunk runs lm_head + JSD inside
    torch.utils.checkpoint, so the full [B, seq_len, V] logits tensor is
    never materialized; the student-side is recomputed during backward.

    Returns per-position losses [B, seq_len], zeroed where mask == 0.

    chunk_size defaults to 512 — chosen empirically: larger chunks (1024+)
    saturate the cublas workspace allocator at C=8192 BS=8 even with
    expandable_segments. 512 is the largest value that fits with margin.
    """
    dtype, device = hidden_a.dtype, hidden_a.device
    temp_t = torch.tensor(temperature, dtype=dtype, device=device)
    beta_t = torch.tensor(beta, dtype=dtype, device=device)

    seq_len = hidden_a.shape[1]
    chunks = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        chunks.append(checkpoint(
            _pair_jsd_chunk,
            hidden_a[:, start:end],
            hidden_b[:, start:end],
            lm_head_a, lm_head_b,
            temp_t, beta_t,
            use_reentrant=False,
        ))
    jsd = torch.cat(chunks, dim=1)
    return jsd * mask


def generalized_jsd_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    mask: Tensor,
    beta: float = 0.5,
    temperature: float = 1.0,
    chunk_size: int = 128,
) -> Tensor:
    """Compute generalized JSD between student and teacher logit distributions.

    Args:
        student_logits: [B, seq_len, vocab_size] — student model logits.
        teacher_logits: [B, seq_len, vocab_size] — teacher model logits.
        mask: [B, seq_len] — binary mask. 1 = compute loss, 0 = ignore.
        beta: Interpolation weight for mixture distribution. 0.5 = symmetric JSD.
        temperature: Softmax temperature for both sides. Higher = softer distributions.
        chunk_size: Process sequence in chunks of this size to limit peak memory.

    Returns:
        Per-position losses [B, seq_len], zeroed where mask == 0.
    """
    dtype, device = student_logits.dtype, student_logits.device
    temp_t = torch.tensor(temperature, dtype=dtype, device=device)
    beta_t = torch.tensor(beta, dtype=dtype, device=device)

    seq_len = student_logits.shape[1]
    chunks = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        chunks.append(checkpoint(
            _jsd_chunk,
            student_logits[:, start:end],
            teacher_logits[:, start:end],
            temp_t, beta_t,
            use_reentrant=False,
        ))
    jsd = torch.cat(chunks, dim=1)
    return jsd * mask
