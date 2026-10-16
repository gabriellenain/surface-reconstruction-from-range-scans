"""1-Lipschitz implicit field f(x) = v^T Phi(A gamma_L(x)) + beta  (paper Sec. 3.4, App. A.3).

Phi interleaves 1-Lipschitz blocks (CPL, or Sandwich as the App. C.3 variant) with
MaxMin activations; A is zero-padding to the hidden width and v is unit-norm.
gamma_L is the Fourier positional encoding of level L (L = 0: identity).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ConvexPotentialLayer(nn.Module):
    """CPL block (Meunier et al. 2022): l(x) = x - (2/||W||^2) W^T relu(Wx + b).

    ||W||_2 is estimated by one power-iteration step per gradient step; no-grad
    calls (sphere tracing) reuse the cached estimate.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        nn.init.orthogonal_(self.weight)
        self.register_buffer("_u", F.normalize(torch.randn(dim), dim=0, eps=1e-12))
        self.register_buffer("_sigma_sq_buf", torch.ones(1))

    def _sigma_sq(self) -> Tensor:
        if not torch.is_grad_enabled():
            return self._sigma_sq_buf
        w = self.weight
        with torch.no_grad():
            v = F.normalize(w.t() @ self._u, dim=0, eps=1e-12)
            self._u.copy_(F.normalize(w @ v, dim=0, eps=1e-12))
        u = self._u.detach().clone()
        v = F.normalize(w.t() @ u, dim=0, eps=1e-12).detach()
        sigma = torch.dot(u, w @ v)
        sigma_sq = sigma * sigma
        self._sigma_sq_buf.copy_(sigma_sq.detach())
        return sigma_sq

    def forward(self, x: Tensor) -> Tensor:
        sigma_sq = self._sigma_sq().clamp(min=1e-12)
        y = F.relu(F.linear(x, self.weight, self.bias))
        return x - (2.0 / sigma_sq) * F.linear(y, self.weight.t())


def _rectangular_cayley(weight: Tensor) -> Tensor:
    """Row-orthogonal Cayley map used by the dense Sandwich construction."""
    rows, cols = weight.shape
    if cols < rows:
        return _rectangular_cayley(weight.t()).t()
    u, v = weight[:, :rows], weight[:, rows:]
    eye = torch.eye(rows, device=weight.device, dtype=weight.dtype)
    a = u - u.t() + v @ v.t()
    inv = torch.linalg.solve(eye + a, eye)
    return torch.cat((inv @ (eye - a), -2.0 * inv @ v), dim=1)


class SandwichLayer(nn.Module):
    """Dense 1-Lipschitz Sandwich layer (Wang & Manchester 2023):
    x -> sqrt(2) A^T Psi relu(sqrt(2) Psi^-1 B x + b), with Q = [A B] row-orthogonal.

    Q is cached in a buffer and refreshed once per optimizer update, so the many
    no-grad sphere-tracing calls at fixed parameters do not recompute it.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, 2 * dim))
        nn.init.xavier_normal_(self.weight)
        self.alpha = nn.Parameter(self.weight.detach().norm().reshape(1))
        self.psi = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.bias, std=1e-3)
        self.register_buffer("_q_buf", torch.zeros(dim, 2 * dim))
        self._cache_version = (-1, -1)

    def matrix(self) -> Tensor:
        scaled = self.alpha * self.weight / self.weight.norm().clamp_min(1e-12)
        return _rectangular_cayley(scaled)

    @torch.no_grad()
    def refresh_cache(self) -> None:
        """Bring _q_buf up to date. Called eagerly before every CUDA-graph replay,
        since a replay skips the Python-side version check."""
        version = (self.weight._version, self.alpha._version)
        if self._cache_version != version:
            self._q_buf.copy_(self.matrix())
            self._cache_version = version

    def forward(self, x: Tensor) -> Tensor:
        if torch.is_grad_enabled():
            q = self.matrix()
            self._q_buf.copy_(q.detach())
            self._cache_version = (self.weight._version, self.alpha._version)
        else:
            self.refresh_cache()
            q = self._q_buf
        dim = self.bias.numel()
        a, b = q[:, :dim], q[:, dim:]
        scale = math.sqrt(2.0)
        z = scale * F.linear(x, b) * torch.exp(-self.psi) + self.bias
        z = F.relu(z) * torch.exp(self.psi)
        return scale * F.linear(z, a.t())


class MaxMin(nn.Module):
    """GroupSort-2: sorts coordinates in pairs. Norm-preserving, 1-Lipschitz."""

    def forward(self, x: Tensor) -> Tensor:
        pairs = x.view(*x.shape[:-1], -1, 2)
        return torch.stack([pairs.max(-1).values, pairs.min(-1).values], dim=-1).view(x.shape)


class FTheta(nn.Module):
    """The implicit field. `multires` is the PE level L (0 = no encoding).

    `output_scale` divides the output; --rescale-every lowers it so that the sampled
    max ||grad f|| is 1 (paper Sec. 3.5). It is a float, not part of the state_dict.
    """

    def __init__(self, hidden: int = 256, depth: int = 8, multires: int = 0,
                 architecture: str = "cpl") -> None:
        super().__init__()
        if architecture not in ("cpl", "sandwich"):
            raise ValueError(f"unknown architecture {architecture!r}")
        if hidden % 2:
            raise ValueError("hidden must be even (MaxMin pairs)")
        self.hidden = hidden
        self.depth = depth
        self.multires = multires
        self.architecture = architecture
        self.in_dim = 3 * (2 * multires + 1)
        if self.in_dim > hidden:
            raise ValueError(f"encoded dim {self.in_dim} exceeds hidden dim {hidden}")
        self.register_buffer("freq_bands", 2.0 ** torch.arange(multires, dtype=torch.float32),
                             persistent=False)
        self.output_scale = 1.0

        block = ConvexPotentialLayer if architecture == "cpl" else SandwichLayer
        layers: list[nn.Module] = []
        for i in range(depth):
            layers.append(block(hidden))
            if i < depth - 1:
                layers.append(MaxMin())
        self.net = nn.Sequential(*layers)
        self.head_weight = nn.Parameter(torch.empty(hidden))
        self.head_bias = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.head_weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.register_buffer("_head_w_buf",
                                 self.head_weight / self.head_weight.norm().clamp(min=1e-6))

    def encode(self, x: Tensor) -> Tensor:
        """gamma_L(x) = [x, sin(2^k x), cos(2^k x)]_{k<L}, zero-padded to `hidden`."""
        if self.multires > 0:
            xb = x.unsqueeze(-2) * self.freq_bands.to(x.dtype).unsqueeze(-1)
            sin_cos = torch.stack((torch.sin(xb), torch.cos(xb)), dim=-2)
            x = torch.cat((x, sin_cos.reshape(*x.shape[:-1], -1)), dim=-1)
        return F.pad(x, (0, self.hidden - x.shape[-1]))

    def forward(self, x: Tensor) -> Tensor:
        h = self.net(self.encode(x))
        if torch.is_grad_enabled():
            w = self.head_weight / torch.linalg.vector_norm(self.head_weight).clamp(min=1e-6)
            self._head_w_buf.copy_(w.detach())
        else:
            w = self._head_w_buf
        return ((h * w).sum(-1) + self.head_bias.squeeze(-1)) / self.output_scale

    @torch.no_grad()
    def geometric_init(self, radius: float, n_samples: int = 16384, seed: int = 1234) -> None:
        """Closed-form sphere init (paper App. A.3): keep the random blocks and solve
        the head (v, beta) by least squares so that f(x) ~ ||x|| - radius, then
        unit-normalise v. Only accurate for CPL without PE; the other configurations
        are fitted to the sphere by SGD in fit.py.
        """
        device = self.head_weight.device
        bound = radius * 1.5
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = ((2 * torch.rand(n_samples, 3, generator=g) - 1) * bound).to(device)
        h = self.net(self.encode(x))
        target = self.output_scale * (x.norm(dim=-1) - radius)
        A = torch.cat([h, torch.ones(n_samples, 1, device=device)], dim=-1)
        # float64 SVD solver on CPU: the default float32 lstsq is not run-to-run
        # deterministic, so the same seed would not give the same init.
        sol = torch.linalg.lstsq(A.double().cpu(), target.double().cpu(),
                                 driver="gelsd").solution.float().to(device)
        w, b = sol[:-1], sol[-1]
        wn = w.norm().clamp(min=1e-6)
        self.head_weight.copy_(w)
        self._head_w_buf.copy_(w / wn)
        # forward() evaluates <h, w>/||w|| + b, so b is divided by ||w|| too: the zero
        # set stays at `radius` and the slope is 1/||w|| (~1 for CPL).
        self.head_bias.copy_((b / wn).reshape(1))
        print(f"  geometric_init  r={radius:.4f}  ||w||={wn.item():.3f} (~1 = eikonal)")


def make_model(hidden: int = 256, depth: int = 8, multires: int = 0,
               architecture: str = "cpl") -> FTheta:
    return FTheta(hidden=hidden, depth=depth, multires=multires, architecture=architecture)
