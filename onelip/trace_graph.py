"""Tracing steps as compiled CUDA graphs."""
from __future__ import annotations

import torch
from torch import Tensor


class GraphedMarch:
    """Replays calls of fn on a batch of rays, padded to a few fixed sizes."""

    def __init__(self, fn, batch: int) -> None:
        self.fn = fn
        self.sizes = sorted({(batch * q) >> (k + 3) for k in range(7) for q in (5, 6, 7, 8)} - {0})
        self.graphs: dict[tuple[int, int], tuple[Tensor, Tensor, torch.cuda.CUDAGraph]] = {}
        # one compiled version per size; torch keeps only 8 by default
        torch.compiler.reset()
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        self.compiled = torch.compile(fn, dynamic=False)

    def _run(self, rays: Tensor, steps: int) -> Tensor:
        for _ in range(steps):
            rays = self.fn(rays)
        return rays

    def _capture(self, size: int, steps: int, columns: int, device) -> None:
        buf = torch.zeros(size, columns, device=device)
        try:
            self.compiled(buf)
            self.fn = self.compiled
        except Exception as e:
            print(f"torch.compile failed, tracing will be slower ({type(e).__name__})")
            self.compiled = self.fn
        self._run(buf, 1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._run(buf, steps)
        self.graphs[size, steps] = (buf, out, graph)

    def __call__(self, rays: Tensor, steps: int) -> Tensor:
        n = len(rays)
        size = next(s for s in self.sizes if s >= n)
        if (size, steps) not in self.graphs:
            self._capture(size, steps, rays.shape[1], rays.device)
        buf, out, graph = self.graphs[size, steps]
        buf[:n] = rays
        buf[n:, -1] = 1             # padding rows do not move
        graph.replay()
        return out[:n]
