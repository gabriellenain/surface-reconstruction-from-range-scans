"""Sphere tracing with the implicit (IDR) gradient through the first hit (paper Sec. 3.3)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .model import FTheta


@dataclass
class TraceConfig:
    iters: int = 192                  # max sphere-tracing iterations K
    eps: float = 5e-4                 # hit when |f| < eps
    t_far: float = 5.0                # rays beyond this depth are misses
    newton_steps: int = 2             # Newton refinement steps on hit rays
    bsphere_start_radius: float = 0.0  # > 0: start each ray where it enters this sphere


def ray_sphere_entry(o: Tensor, d: Tensor, R: float) -> Tensor:
    """Near intersection depth of each ray (|d| = 1) with the origin-centred sphere of
    radius R; 0 for rays that miss it or start inside."""
    b = (o * d).sum(-1)
    c = (o * o).sum(-1) - R * R
    disc = b * b - c
    t = -b - disc.clamp(min=0.0).sqrt()
    return torch.where((disc > 0) & (t > 0), t, torch.zeros_like(t))


@torch.no_grad()
def _refine_bracketed_roots(f, o: Tensor, d: Tensor, t_lo: Tensor, t_hi: Tensor,
                            mask: Tensor, steps: int) -> Tensor:
    """Safeguarded Newton inside a sign-change interval (for PE fields, which are not
    1-Lipschitz, so a sphere-tracing step can overshoot the surface)."""
    if steps <= 0 or not mask.any():
        return 0.5 * (t_lo + t_hi)
    lo = torch.minimum(t_lo, t_hi).clone()
    hi = torch.maximum(t_lo, t_hi).clone()
    flo = f(o + lo.unsqueeze(-1) * d)
    t = 0.5 * (lo + hi)
    eps_fd = 1e-3
    for _ in range(steps):
        x = o + t.unsqueeze(-1) * d
        fval = f(x)
        ddir = (f(x + eps_fd * d) - f(x - eps_fd * d)) / (2.0 * eps_fd)
        sign = torch.where(ddir != 0, ddir.sign(), torch.ones_like(ddir))
        newton = t - fval / (sign * ddir.abs().clamp(min=1e-6))
        mid = 0.5 * (lo + hi)
        inside = (newton > lo) & (newton < hi) & torch.isfinite(newton) & (ddir.abs() > 1e-6)
        cand = torch.where(inside, newton, mid)
        fc = f(o + cand.unsqueeze(-1) * d)
        left = flo * fc <= 0
        hi = torch.where(mask & left, cand, hi)
        lo = torch.where(mask & ~left, cand, lo)
        flo = torch.where(mask & ~left, fc, flo)
        t = torch.where(mask, cand, t)
    return t


def _newton_step(f: FTheta, o: Tensor, d: Tensor, t: Tensor, gate: Tensor,
                 eps: float) -> Tensor:
    """One Newton step on g(t) = f(o + t d) with the analytic g' = grad f . d, the
    correction clamped to +-3 eps so a near-grazing ray cannot overshoot."""
    with torch.enable_grad():
        x = (o + t.unsqueeze(-1) * d).detach().requires_grad_(True)
        fx = f(x)
        g = torch.autograd.grad(fx.sum(), x)[0]
    ddir = (g.detach() * d).sum(-1)
    sign = torch.where(ddir >= 0, torch.ones_like(ddir), -torch.ones_like(ddir))
    delta = (fx.detach() / (sign * ddir.abs().clamp(min=1e-6))).clamp(-3 * eps, 3 * eps)
    return t - torch.where(gate, delta, torch.zeros_like(t))


def trace_idr(f: FTheta, o: Tensor, d: Tensor, cfg: TraceConfig,
              trace_field=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """First hit of each ray (o, d), differentiable w.r.t. the field parameters.

    A no-grad sphere trace finds x*, then the implicit function theorem attaches the
    gradient without backpropagating through the trace (Yariv et al. 2020):
        x_theta = x* - f(x*) / (n . d) * d,   n = grad_x f(x*) (detached).
    Only rays still marching are evaluated at each iteration (active-ray compaction).
    `trace_field` (a GraphedTraceField) replaces f for the no-grad field calls only.

    Returns x_theta (B,3), t (B,) detached, hit (B,) bool, n = grad_x f(x*) (B,3).
    """
    B = o.shape[0]
    field = trace_field if trace_field is not None else f
    use_bracket = f.multires > 0
    t_far = torch.full((B,), cfg.t_far, device=o.device)

    with torch.no_grad():
        if cfg.bsphere_start_radius > 0:
            t = ray_sphere_entry(o, d, cfg.bsphere_start_radius)
        else:
            t = torch.zeros(B, device=o.device)
        converged = torch.zeros(B, dtype=torch.bool, device=o.device)
        prev_t = torch.zeros(B, device=o.device)
        prev_sdf = torch.zeros(B, device=o.device)
        have_prev = torch.zeros(B, dtype=torch.bool, device=o.device)
        bracketed = torch.zeros(B, dtype=torch.bool, device=o.device)
        bracket_lo = torch.zeros(B, device=o.device)
        bracket_hi = torch.zeros(B, device=o.device)
        for _ in range(cfg.iters):
            active = ~(converged | (t >= t_far))
            idx = active.nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                break
            active_a = active[idx]
            t_a = t[idx]
            sdf_a = field(o[idx] + t_a.unsqueeze(-1) * d[idx])
            if use_bracket:
                crossing = active_a & have_prev[idx] & (prev_sdf[idx] * sdf_a < 0)
                bracket_lo[idx] = torch.where(crossing, prev_t[idx], bracket_lo[idx])
                bracket_hi[idx] = torch.where(crossing, t_a, bracket_hi[idx])
                bracketed[idx] = bracketed[idx] | crossing
                new_conv = active_a & ((sdf_a.abs() < cfg.eps) | bracketed[idx])
            else:
                new_conv = active_a & (sdf_a.abs() < cfg.eps)
            converged[idx] = converged[idx] | new_conv
            keep = active_a & ~new_conv
            prev_t[idx] = torch.where(keep, t_a, prev_t[idx])
            prev_sdf[idx] = torch.where(keep, sdf_a, prev_sdf[idx])
            have_prev[idx] = have_prev[idx] | keep
            t[idx] = torch.where(active_a, t_a + torch.where(new_conv, 0.0, sdf_a), t_a)

        if use_bracket and bracketed.any():
            t = torch.where(bracketed,
                            _refine_bracketed_roots(field, o, d, bracket_lo, bracket_hi,
                                                    bracketed, cfg.newton_steps),
                            t)
        hit = converged & (t < t_far) & (t >= 0)
        gate = hit & ~bracketed
        for _ in range(cfg.newton_steps):
            t = _newton_step(f, o, d, t, gate, cfg.eps)

    x_star = (o + t.unsqueeze(-1) * d).detach()
    xr = x_star.requires_grad_(True)
    with torch.enable_grad():
        n = torch.autograd.grad(f(xr).sum(), xr)[0].detach()
    n_dot_d = (n * d).sum(-1)
    sign = torch.where(n_dot_d != 0, n_dot_d.sign(), torch.ones_like(n_dot_d))
    n_dot_d = sign * n_dot_d.abs().clamp(min=1e-3)
    with torch.enable_grad():
        f_star = f(x_star)
    correction = torch.where(hit, f_star / n_dot_d, torch.zeros_like(f_star))
    x_theta = x_star - correction.unsqueeze(-1) * d
    return x_theta, t, hit, n
