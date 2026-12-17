"""Pure tensor helpers for D25 boundary-lifecycle bookkeeping.

These helpers intentionally avoid CUDA-only model code so D25 aggregation and
safety decisions can be covered by CPU unit tests.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import torch


SkyRiskSample = Tuple[
    torch.Tensor,
    torch.Tensor,
    Mapping[str, Any],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]


def unpack_sky_risk_sample(
    sample: Tuple[Any, ...],
    *,
    includes_reset_risk: bool,
    includes_structure_support: bool,
) -> SkyRiskSample:
    """Normalize the four legal sample_sky_prior_for_gabors return variants."""
    expected_length = 3 + int(includes_reset_risk) + int(includes_structure_support)
    if not isinstance(sample, tuple) or len(sample) != expected_length:
        raise ValueError(
            "Unexpected sky-risk sample shape: expected "
            f"{expected_length} values for reset={includes_reset_risk}, "
            f"structure_support={includes_structure_support}; got {len(sample) if isinstance(sample, tuple) else type(sample).__name__}"
        )

    sampled_risk, visible, stats = sample[:3]
    index = 3
    sampled_reset_risk = sample[index] if includes_reset_risk else None
    index += int(includes_reset_risk)
    sampled_structure_support = sample[index] if includes_structure_support else None
    return sampled_risk, visible, stats, sampled_reset_risk, sampled_structure_support


def _column(values: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(values, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if values.dim() == 1:
        return values.reshape(-1, 1)
    if values.dim() == 2 and values.shape[1] == 1:
        return values
    raise ValueError(f"{name} must have shape [N] or [N, 1], got {tuple(values.shape)}")


def update_history(
    accum: torch.Tensor,
    denom: torch.Tensor,
    values: torch.Tensor,
    observation_filter: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return copied boundary-history buffers updated for valid observations.

    A zero-valued risk/support observation still increments ``denom``. This is
    essential for an unbiased multi-view mean.
    """
    accum = _column(accum, "accum")
    denom = _column(denom, "denom")
    values = _column(values, "values").to(device=accum.device, dtype=accum.dtype)
    observation_filter = observation_filter.to(device=accum.device).bool().reshape(-1)

    if accum.shape != denom.shape or accum.shape != values.shape:
        raise ValueError(
            "D25 history buffers must share shape; got "
            f"accum={tuple(accum.shape)}, denom={tuple(denom.shape)}, values={tuple(values.shape)}"
        )
    if observation_filter.shape[0] != accum.shape[0]:
        raise ValueError(
            "D25 observation filter length must match history; got "
            f"{observation_filter.shape[0]} and {accum.shape[0]}"
        )

    next_accum = accum.clone()
    next_denom = denom.clone()
    if observation_filter.any():
        indices = torch.nonzero(observation_filter, as_tuple=False).flatten()
        next_accum[indices] += values[indices].clamp(0.0, 1.0)
        next_denom[indices] += 1
    return next_accum, next_denom


def observed_mean(
    accum: torch.Tensor,
    denom: torch.Tensor,
    min_observations: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return a bounded mean and its minimum-observation validity mask."""
    if min_observations < 1:
        raise ValueError("min_observations must be at least 1")
    accum = _column(accum, "accum")
    denom = _column(denom, "denom")
    if accum.shape != denom.shape:
        raise ValueError("accum and denom must have matching shapes")
    observed = denom >= int(min_observations)
    mean = accum / denom.clamp_min(1.0)
    return torch.where(observed, mean.clamp(0.0, 1.0), torch.zeros_like(mean)), observed


def boundary_lifecycle_masks(
    risk_accum: torch.Tensor,
    risk_denom: torch.Tensor,
    support_accum: torch.Tensor,
    support_denom: torch.Tensor,
    *,
    min_observations: int,
    risk_threshold: float,
    support_threshold: float,
    support_strength: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return mean risk/support plus observed, blocked, and support-relief masks."""
    if not 0.0 <= risk_threshold <= 1.0:
        raise ValueError("risk_threshold must be in [0, 1]")
    if not 0.0 <= support_threshold <= 1.0:
        raise ValueError("support_threshold must be in [0, 1]")
    if not 0.0 <= support_strength <= 1.0:
        raise ValueError("support_strength must be in [0, 1]")

    risk_mean, risk_observed = observed_mean(risk_accum, risk_denom, min_observations)
    support_mean, support_observed = observed_mean(support_accum, support_denom, min_observations)
    observed = risk_observed & support_observed
    raw_risky = observed & (risk_mean >= risk_threshold)
    support_eligible = support_mean >= support_threshold
    effective_risk = risk_mean * (1.0 - support_mean * support_strength).clamp(0.0, 1.0)
    support_relieved = raw_risky & support_eligible & (effective_risk < risk_threshold)
    blocked = raw_risky & ~support_relieved
    return risk_mean, support_mean, observed, blocked, support_relieved
