from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def compute_weighted_causal_lm_loss(
    logits,
    labels,
    loss_weights,
):
    """Return (loss, denominator) for weighted causal LM token loss."""
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_weights = loss_weights[:, 1:].contiguous()

    ce = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
        ignore_index=-100,
    ).view_as(shift_labels)

    valid = (shift_labels != -100).float()
    weighted = ce * shift_weights * valid
    denom = (shift_weights * valid).sum().clamp(min=1e-8)
    return weighted.sum() / denom, denom
