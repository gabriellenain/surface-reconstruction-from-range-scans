"""CUDA-graph replay of the no-grad field calls during tracing."""
from __future__ import annotations

import torch
from torch import Tensor


class GraphedTraceField:
    def __init__(self, field, max_bucket: int = 4096, exact_sizes: tuple[int, ...] = ()) -> None:
        self.field = field
        self.max_bucket = max_bucket
        self.exact_sizes = frozenset(exact_sizes)
        self._graphs: dict[int, tuple[Tensor, Tensor, torch.cuda.CUDAGraph, float]] = {}
        # replay skips the Python-side cache update of Sandwich layers
        self._cached_layers = [m for m in field.modules() if hasattr(m, "refresh_cache")]

    @torch.no_grad()
    def __call__(self, x: Tensor) -> Tensor:
        for m in self._cached_layers:
            m.refresh_cache()
        n = x.shape[0]
        if not x.is_cuda or n == 0 or (n > self.max_bucket and n not in self.exact_sizes):
            return self.field(x)
        bucket = n if n in self.exact_sizes else 1 << (n - 1).bit_length()
        if bucket not in self._graphs:
            static_x = torch.zeros((bucket, x.shape[-1]), device=x.device, dtype=x.dtype)
            side = torch.cuda.Stream(device=x.device)
            side.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.field(static_x)
            torch.cuda.current_stream(x.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_y = self.field(static_x)
            self._graphs[bucket] = (static_x, static_y, graph, float(self.field.output_scale))
        static_x, static_y, graph, scale_cap = self._graphs[bucket]
        static_x[:n].copy_(x)
        graph.replay()
        # output_scale may have changed since capture (rescaling)
        scale_now = float(self.field.output_scale)
        if scale_now == scale_cap:
            return static_y[:n].clone()
        return static_y[:n] * (scale_cap / scale_now)
