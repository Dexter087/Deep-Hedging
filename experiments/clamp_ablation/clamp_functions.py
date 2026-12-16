"""A1: band-enforcement (clamp) functions for the clamp ablation.

Notation (handoff section 05):
    x = previous hedge, lo = lower bound, hi = upper bound,
    m = (lo + hi) / 2,  h = (hi - lo) / 2,  z = (x - m) / h.

    Hard(x)     = max(lo, min(x, hi))
    Tanh(x)     = m + h * tanh(beta * z)                       (Arzel & Lehdili 2026)
    Softplus(x) = m + h * (-1 + softplus(beta*(z+1))/beta
                              - softplus(beta*(z-1))/beta)     (normalized; tested here)

Conventions copied from the existing code, not changed:
  * hard_clamp is identical to paper_reproduction_v2.clamp_band, including the
    midpoint fallback when lo > hi.
  * tanh_clamp is identical to modern_comparison.Band.forward's soft branch,
    including the midpoint fallback when h <= 1e-7 (degenerate or crossed band).
  * softplus_clamp uses the same h <= 1e-7 midpoint fallback.

All functions are pure PyTorch, broadcast over their arguments, keep the input
device/dtype and are differentiable with autograd. Nothing is detached and NumPy
is not used. The Softplus function itself is not a novelty claim; the project
tests its use as a band-enforcement mechanism.
"""
import math

import torch
from torch.nn import functional as F

# Same threshold as modern_comparison.Band.forward (absolute hedge units).
DEGENERATE_HALF_WIDTH = 1e-7


def _check_beta(beta):
    if isinstance(beta, bool):
        raise TypeError('beta must be a positive real number, not bool')
    beta = float(beta)
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError(f'beta must be finite and > 0, got {beta}')
    return beta


def _as_tensors(x, lo, hi):
    if not torch.is_tensor(x):
        raise TypeError('x must be a torch.Tensor')
    lo = lo if torch.is_tensor(lo) else torch.as_tensor(lo, dtype=x.dtype, device=x.device)
    hi = hi if torch.is_tensor(hi) else torch.as_tensor(hi, dtype=x.dtype, device=x.device)
    return x, lo, hi


def hard_clamp(x, lo, hi):
    """Hard clamp; same expression as base.clamp_band (midpoint when lo > hi)."""
    x, lo, hi = _as_tensors(x, lo, hi)
    return torch.where(lo > hi, (lo + hi) / 2,
                       torch.maximum(lo, torch.minimum(x, hi)))


def tanh_clamp(x, lo, hi, beta=10.):
    """2026 soft clamp; same expression as modern_comparison.Band.forward."""
    beta = _check_beta(beta)
    x, lo, hi = _as_tensors(x, lo, hi)
    m = (lo + hi) / 2
    h = (hi - lo) / 2
    safe = h.clamp_min(DEGENERATE_HALF_WIDTH)
    return torch.where(h > DEGENERATE_HALF_WIDTH,
                       m + h * torch.tanh(beta * (x - m) / safe), m)


def _softplus_shape(z, beta):
    """g(z) = -1 + [softplus(b(z+1)) - softplus(b(z-1))] / b, evaluated stably.

    For z >= 0 the identity softplus(t) = t + softplus(-t) gives
    g(z) = 1 + [softplus(-b(z+1)) - softplus(-b(z-1))] / b,
    which avoids subtracting two large numbers. Each branch only receives the
    z values it is used for (the unused entries are replaced by 0), so neither
    branch can overflow and no NaN/Inf can enter the backward pass through
    torch.where. The largest softplus argument in either branch is beta.
    """
    nonneg = z >= 0
    zero = torch.zeros_like(z)
    zn = torch.where(nonneg, zero, z)   # used where z < 0
    zp = torch.where(nonneg, z, zero)   # used where z >= 0
    neg = -1 + (F.softplus(beta * (zn + 1)) - F.softplus(beta * (zn - 1))) / beta
    pos = 1 + (F.softplus(-beta * (zp + 1)) - F.softplus(-beta * (zp - 1))) / beta
    return torch.where(nonneg, pos, neg)


def softplus_clamp(x, lo, hi, beta=10.):
    """Normalized Softplus clamp: smooth approximation to the hard clamp.

    Strictly inside (lo, hi) for ordered bands, tends to the hard clamp as
    beta -> infinity; returns the midpoint when h <= 1e-7.
    """
    beta = _check_beta(beta)
    x, lo, hi = _as_tensors(x, lo, hi)
    m = (lo + hi) / 2
    h = (hi - lo) / 2
    safe = h.clamp_min(DEGENERATE_HALF_WIDTH)
    z = (x - m) / safe
    return torch.where(h > DEGENERATE_HALF_WIDTH, m + h * _softplus_shape(z, beta), m)


CLAMPS = {'hard': hard_clamp, 'tanh': tanh_clamp, 'softplus': softplus_clamp}


def apply_clamp(name, x, lo, hi, beta=10.):
    """Dispatch by name; beta is ignored by the hard clamp."""
    if name == 'hard':
        return hard_clamp(x, lo, hi)
    if name not in CLAMPS:
        raise ValueError(f'unknown clamp {name!r}; choose from {sorted(CLAMPS)}')
    return CLAMPS[name](x, lo, hi, beta)
