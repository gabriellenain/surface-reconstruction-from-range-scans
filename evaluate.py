"""Chamfer distance and normal consistency of a mesh, as in the paper's SRB tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def chamfer(mesh: trimesh.Trimesh, gt: trimesh.Trimesh, scale: float = 1.0, centre=0.0,
            n: int = 1_000_000) -> tuple[float, float, float]:
    """Mean of accuracy and completeness (unsquared), in the units of scale * x + centre."""
    q = trimesh.sample.sample_surface(gt, n, seed=0)[0] * scale + centre
    mesh = trimesh.Trimesh(mesh.vertices * scale + centre, mesh.faces, process=False)
    p = trimesh.sample.sample_surface(mesh, n, seed=0)[0]
    accuracy = cKDTree(q).query(p, workers=-1)[0].mean()
    completeness = cKDTree(p).query(q, workers=-1)[0].mean()
    return 0.5 * (accuracy + completeness), accuracy, completeness


def normal_consistency(mesh: trimesh.Trimesh, gt: trimesh.Trimesh, n: int = 100_000) -> float:
    """Mean |cos| between the normals of nearest samples, over both directions."""
    p, i = trimesh.sample.sample_surface(mesh, n, seed=0)
    q, j = trimesh.sample.sample_surface(gt, n, seed=0)
    a, b = mesh.face_normals[i], gt.face_normals[j]
    pq = np.abs((a * b[cKDTree(q).query(p, workers=-1)[1]]).sum(-1)).clip(0, 1).mean()
    qp = np.abs((b * a[cKDTree(p).query(q, workers=-1)[1]]).sum(-1)).clip(0, 1).mean()
    return 0.5 * (pq + qp)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mesh", type=Path, help="reconstruction, all of its components are scored")
    ap.add_argument("gt", type=Path, help="ground-truth mesh, in the same frame")
    ap.add_argument("--scan", type=Path,
                    help=".npz with world_scale and world_centre, to report in the original units")
    args = ap.parse_args()

    mesh, gt = (trimesh.load(p, force="mesh", process=False) for p in (args.mesh, args.gt))
    scale, centre = 1.0, 0.0
    if args.scan:
        z = np.load(args.scan)
        scale, centre = float(z["world_scale"]), z["world_centre"].astype(np.float64)
    cd, accuracy, completeness = chamfer(mesh, gt, scale, centre)
    print(f"Chamfer {cd:.4f}  accuracy {accuracy:.4f}  completeness {completeness:.4f}  "
          f"normal consistency {normal_consistency(mesh, gt):.4f}")


if __name__ == "__main__":
    main()
