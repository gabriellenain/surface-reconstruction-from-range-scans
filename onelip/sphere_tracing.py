"""Sphere tracing, differentiable at the first hit."""
from __future__ import annotations

import torch
from torch import Tensor

from .model import LipschitzMLP
from .trace_graph import GraphedMarch

ACTIVE, HIT, CROSSED = 0, 1, 2      # CROSSED: the step jumped over the surface


def sphere_entry(o: Tensor, d: Tensor, radius: float) -> Tensor:
    """Distance along each ray to a sphere centred at the origin."""
    b = (o * d).sum(-1)
    disc = b * b - ((o * o).sum(-1) - radius * radius)
    t = -b - disc.clamp(min=0.0).sqrt()
    return torch.where((disc > 0) & (t > 0), t, torch.zeros_like(t))


class SphereTracer:
    """Finds the first zero of f along rays.

    On a GPU, `batch` (the number of rays per call) turns on the CUDA-graph version."""

    def __init__(self, f: LipschitzMLP, t_far: float, eps: float = 5e-4, iters: int = 192,
                 batch: int | None = None) -> None:
        self.f, self.t_far, self.eps, self.iters = f, t_far, eps, iters
        self.graphs = GraphedMarch(self._march, batch) if batch else None

    def _march(self, rays: Tensor) -> Tensor:
        """One tracing step. The columns are o, d, t, previous t, previous f, side, status."""
        od, (t, t_prev, f_prev, side, status) = rays[:, :6], rays[:, 6:].unbind(1)
        v = self.f(od[:, :3] + t.unsqueeze(-1) * od[:, 3:])
        active = (status == ACTIVE) & (t < self.t_far)
        hit = active & (v.abs() < self.eps / self.f.output_scale)
        if self.f.L > 0:            # with an encoding, f can be steeper than 1
            crossed = active & (f_prev * v < 0)
            status = torch.where(crossed, CROSSED, status)
            hit = hit & ~crossed
            active = active & ~crossed
        status = torch.where(hit, HIT, status)
        move = active & ~hit
        state = (torch.where(move, t + side * v, t), torch.where(move, t, t_prev),
                 torch.where(move, v, f_prev), side, status)
        return torch.cat((od, torch.stack(state, dim=1)), dim=1)

    def _refine(self, rays: Tensor) -> Tensor:
        """Two Newton steps, or bisections, between the last two positions."""
        o, d, t0, t1 = rays[:, :3], rays[:, 3:6], rays[:, 7], rays[:, 6]
        f = lambda t: self.f(o + t.unsqueeze(-1) * d)
        lo, hi = torch.minimum(t0, t1), torch.maximum(t0, t1)
        f_lo = f(lo)
        t = 0.5 * (lo + hi)
        for _ in range(2):
            v = f(t)
            x, h = o + t.unsqueeze(-1) * d, 1e-3
            slope = (self.f(x + h * d) - self.f(x - h * d)) / (2.0 * h)
            newton = t - v / torch.where(slope.abs() > 1e-6, slope, 1e-6)
            inside = (newton > lo) & (newton < hi) & (slope.abs() > 1e-6)
            t = torch.where(inside, newton, 0.5 * (lo + hi))
            v = f(t)
            left = f_lo * v <= 0
            lo, hi, f_lo = (torch.where(left, lo, t), torch.where(left, t, hi),
                            torch.where(left, f_lo, v))
        return t

    def _polish(self, o: Tensor, d: Tensor, t: Tensor) -> Tensor:
        """One Newton step along the ray, at most 3 eps long."""
        with torch.enable_grad():
            x = (o + t.unsqueeze(-1) * d).requires_grad_(True)
            v = self.f(x)
            g = torch.autograd.grad(v.sum(), x)[0]
        slope = (g * d).sum(-1)
        sign = torch.where(slope >= 0, 1.0, -1.0)
        eps = 3 * self.eps / self.f.output_scale
        return t - (v.detach() / (sign * slope.abs().clamp(min=1e-6))).clamp(-eps, eps)

    def __call__(self, o: Tensor, d: Tensor, t_start: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """First hits (differentiable in the weights of f), hit mask and normals."""
        with torch.no_grad():
            zero = torch.zeros_like(t_start)
            # a sensor inside the surface walks by -f, up to the first crossing
            side = torch.ones_like(t_start)
            idx = (t_start == 0).nonzero()[:, 0]
            if len(idx):
                side[idx] = torch.where(self.f(o[idx]) < 0, -1.0, 1.0)
            rays = torch.cat((o, d, torch.stack((t_start, zero, zero, side, zero), dim=1)), dim=1)
            i = 0
            while i < self.iters:
                idx = ((rays[:, 10] == ACTIVE) & (rays[:, 6] < self.t_far)).nonzero()[:, 0]
                if len(idx) == 0:
                    break
                # finished rays are dropped after each step, or after 8 when few are left
                steps = min(8, self.iters - i) if self.graphs and len(idx) <= 1024 else 1
                rays[idx] = (self.graphs(rays[idx], steps) if self.graphs else
                             self._march(rays[idx]))
                i += steps
            idx = (rays[:, 10] == CROSSED).nonzero()[:, 0]
            if len(idx):
                rays[idx, 6] = self._refine(rays[idx])
            t, status = rays[:, 6].clone(), rays[:, 10]
            hit = (status != ACTIVE) & (t < self.t_far) & (t >= 0)
            idx = (hit & (status == HIT)).nonzero()[:, 0]
            for _ in range(2):
                t[idx] = self._polish(o[idx], d[idx], t[idx])

        x = (o + t.unsqueeze(-1) * d).requires_grad_(True)
        normal = torch.autograd.grad(self.f(x).sum(), x)[0]
        slope = (normal * d).sum(-1)
        slope = torch.where(slope != 0, slope.sign(), 1.0) * slope.abs().clamp(min=1e-3)
        # implicit function theorem: dt = -df / slope
        x = x.detach()
        step = torch.where(hit, self.f(x) / slope, 0.0)
        return x - step.unsqueeze(-1) * d, hit, normal
