"""Marching cubes on the DiGS grid, and Chamfer / normal consistency against a GT mesh."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import FTheta


def save_mc_mesh(f: FTheta, out: Path, points: np.ndarray, res: int, device: str,
                 eps: float = 0.1) -> tuple[int, int]:
    """Extract the zero level set on the marching-cubes grid of DiGS.

    The grid is derived from the input `points` (same frame as f): normalise by the
    centroid and the max absolute coordinate, take the tight bbox padded by `eps`,
    put `res` samples along its SHORTEST axis and use the same cubic cell on the
    other two. (DiGS builds the coordinates in float16; we use float32.)
    The mesh is written in the frame of f.
    """
    from skimage.measure import marching_cubes
    import trimesh

    p = np.asarray(points, dtype=np.float64)
    cp = p.mean(0)
    scale = float(np.abs(p - cp).max())
    q = (p - cp) / scale
    bbox = np.array([q.min(0), q.max(0)]).T
    sa = int(np.argmin(bbox[:, 1] - bbox[:, 0]))
    main = np.linspace(bbox[sa, 0] - eps, bbox[sa, 1] + eps, res)
    cw = float(main[1] - main[0])
    axes = [main if i == sa else np.arange(bbox[i, 0] - eps, bbox[i, 1] + cw + eps, cw)
            for i in range(3)]
    shape = tuple(len(a) for a in axes)

    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1) * scale + cp
    grid_t = torch.from_numpy(grid.astype(np.float32)).to(device)
    vals = []
    with torch.no_grad():
        for i in range(0, len(grid_t), 262144):
            vals.append(f(grid_t[i:i + 262144]).float().cpu())
    vol = torch.cat(vals).reshape(shape).numpy()
    if vol.min() > 0 or vol.max() < 0:
        print("marching cubes skipped: no zero crossing in grid")
        return 0, 0
    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=(cw, cw, cw))
    verts = (verts + np.array([a[0] for a in axes])) * scale + cp
    trimesh.Trimesh(vertices=verts.astype(np.float32), faces=faces,
                    process=False).export(out)
    print(f"saved mesh (grid {shape[0]}x{shape[1]}x{shape[2]}) -> {out}")
    return len(verts), len(faces)


def compute_chamfer(gt_mesh, pred_mesh_path: Path, n_points: int = 100_000) -> dict:
    """Symmetric Chamfer (unsquared, 0.5 (acc + comp)) and normal consistency between
    a GT trimesh and the largest connected component of the predicted mesh."""
    import trimesh
    from scipy.spatial import cKDTree

    if not pred_mesh_path.exists():
        return {}
    pred = trimesh.load(str(pred_mesh_path), force="mesh")
    if len(pred.faces) == 0:
        return {}
    comps = trimesh.graph.connected_components(pred.face_adjacency,
                                               nodes=np.arange(len(pred.faces)))
    if len(comps) > 1:
        area = pred.area_faces
        pred = pred.submesh([max(comps, key=lambda c: float(area[c].sum()))], append=True)

    gt_pts, gt_fid = gt_mesh.sample(n_points, return_index=True)
    pr_pts, pr_fid = pred.sample(n_points, return_index=True)
    gt_pts, pr_pts = gt_pts.astype(np.float32), pr_pts.astype(np.float32)
    gt_n = np.asarray(gt_mesh.face_normals)[gt_fid].astype(np.float32)
    pr_n = np.asarray(pred.face_normals)[pr_fid].astype(np.float32)
    comp_d, comp_i = cKDTree(pr_pts).query(gt_pts, workers=-1)   # gt -> pred
    acc_d, acc_i = cKDTree(gt_pts).query(pr_pts, workers=-1)     # pred -> gt
    nc = 0.5 * (np.abs((gt_n * pr_n[comp_i]).sum(-1)).clip(0, 1).mean()
                + np.abs((pr_n * gt_n[acc_i]).sum(-1)).clip(0, 1).mean())
    acc, comp = float(acc_d.mean()), float(comp_d.mean())
    return {"accuracy": acc, "completeness": comp, "chamfer": 0.5 * (acc + comp),
            "normal_consistency": float(nc), "n_points": n_points}
