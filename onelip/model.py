"""1-Lipschitz implicit field."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ConvexPotentialLayer(nn.Module):
    """x - 2/||W||^2 W^T relu(Wx + b)  (Meunier et al. 2022)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        nn.init.orthogonal_(self.weight)
        self.register_buffer("_u", F.normalize(torch.randn(dim), dim=0, eps=1e-12))
        self.register_buffer("_sigma_sq_buf", torch.ones(1))

    def _sigma_sq(self) -> Tensor:
        """||W||^2 by one power iteration, or its last value when gradients are off."""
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


class MaxMin(nn.Module):

    def forward(self, x: Tensor) -> Tensor:
        a, b = x.view(*x.shape[:-1], -1, 2).unbind(-1)
        return torch.stack((torch.where(a >= b, a, b), torch.where(a <= b, a, b)),
                           dim=-1).view(x.shape)


class LipschitzMLP(nn.Module):
    """L is the positional encoding level (0: no encoding)."""

    def __init__(self, L: int = 0, hidden: int = 256, depth: int = 8) -> None:
        super().__init__()
        self.L = L
        self.hidden = hidden
        self.register_buffer("freq_bands", 2.0 ** torch.arange(L, dtype=torch.float32),
                             persistent=False)
        self.register_buffer("output_scale", torch.ones((), dtype=torch.float64))
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers += [ConvexPotentialLayer(hidden), MaxMin()]
        self.net = nn.Sequential(*layers[:-1])
        self.head_weight = nn.Parameter(torch.empty(hidden))
        self.head_bias = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.head_weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.register_buffer("_head_w_buf",
                                 self.head_weight / self.head_weight.norm().clamp(min=1e-6))

    def encode(self, x: Tensor) -> Tensor:
        if self.L > 0:
            xb = x.unsqueeze(-2) * self.freq_bands.unsqueeze(-1)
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
        """Least-squares fit of the head to ||x|| - radius (L = 0 only)."""
        device = self.head_weight.device
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = ((2 * torch.rand(n_samples, 3, generator=g) - 1) * (1.5 * radius)).to(device)
        A = torch.cat([self.net(self.encode(x)), torch.ones(n_samples, 1, device=device)], dim=-1)
        target = x.norm(dim=-1) - radius
        # float32 lstsq is not deterministic
        sol = torch.linalg.lstsq(A.double().cpu(), target.double().cpu(),
                                 driver="gelsd").solution.float().to(device)
        w, b = sol[:-1], sol[-1]
        wn = w.norm().clamp(min=1e-6)
        self.head_weight.copy_(w)
        self._head_w_buf.copy_(w / wn)
        # forward() normalises w, so b is scaled too to keep the zero set at radius
        self.head_bias.copy_((b / wn).reshape(1))
