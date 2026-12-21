"""Mesh extraction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes

from .model import LipschitzMLP


def save_mc_mesh(f: LipschitzMLP, out: Path, points: np.ndarray, res: int, device: str,
                 centre=0.0, scale: float = 1.0) -> None:
    """Marching cubes on the DiGS grid: `res` samples along the shortest bbox axis.

    The mesh is written as scale * x + centre."""
    eps = 0.1                       # margin around the points
    p = np.asarray(points, dtype=np.float64)
    cp = p.mean(0)
    half = float(np.abs(p - cp).max())
    q = (p - cp) / half
    bbox = np.array([q.min(0), q.max(0)]).T
    sa = int(np.argmin(bbox[:, 1] - bbox[:, 0]))
    main = np.linspace(bbox[sa, 0] - eps, bbox[sa, 1] + eps, res)
    cw = float(main[1] - main[0])
    axes = [main if i == sa else np.arange(bbox[i, 0] - eps, bbox[i, 1] + cw + eps, cw)
            for i in range(3)]
    shape = tuple(len(a) for a in axes)

    # DiGS queries the grid in float16
    ax, ay, az = (a.astype(np.float16).astype(np.float64) * half + c for a, c in zip(axes, cp))
    yz = np.stack(np.meshgrid(ay, az, indexing="ij"), axis=-1).reshape(-1, 2)
    slab = torch.empty(len(yz), 3, device=device)
    slab[:, 1:] = torch.from_numpy(yz.astype(np.float32)).to(device)
    vol = np.empty(shape, dtype=np.float32)
    with torch.no_grad():
        for i, x in enumerate(ax.astype(np.float32)):
            slab[:, 0] = float(x)
            vals = torch.cat([f(c) for c in slab.split(262144)])
            vol[i] = vals.float().cpu().numpy().reshape(shape[1:])
    if vol.min() > 0 or vol.max() < 0:
        print("marching cubes skipped: no zero crossing in grid")
        return
    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=(cw, cw, cw))
    verts = ((verts + np.array([a[0] for a in axes])) * half + cp) * scale + centre
    trimesh.Trimesh(vertices=verts.astype(np.float32), faces=faces,
                    process=False).export(out)
    print(f"saved mesh (grid {shape[0]}x{shape[1]}x{shape[2]}) -> {out}")
