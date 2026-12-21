"""Fit a 1-Lipschitz field to a range scan and extract its mesh."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from onelip import GraphedTraceField, TraceConfig, make_model, save_mc_mesh, trace_idr

R_INIT = 1.0499082505702972     # initial sphere, for a scene of radius 1
INITS = Path(__file__).parent / "inits"


def load_scan(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Sensors and points, centred and scaled to radius 1 unless the file gives obj_r."""
    z = np.load(path)
    o, p = z["o"].astype(np.float64), z["p"].astype(np.float64)
    if "obj_r" in z:
        centre, scale = (z["centre"].astype(np.float64) if "centre" in z else np.zeros(3)), 1.0
    else:
        centre = 0.5 * (p.min(0) + p.max(0))
        scale = float(np.linalg.norm(p - centre, axis=1).max())
    o, p = (o - centre) / scale, (p - centre) / scale
    inside = np.linalg.norm(o, axis=1) < R_INIT
    if inside.any():
        raise SystemExit(f"{inside.sum()} sensors lie inside the initial sphere; crop the scan")
    return o, p, centre, scale


def huber_delta(p: np.ndarray) -> float:
    """0.005 if more than 0.5% of the points are isolated (outliers), else 0.05."""
    s = cKDTree(p).query(p, k=2, workers=-1)[0][:, 1]
    return 0.005 if (s > 4 * np.median(s)).mean() > 0.005 else 0.05


def max_slope(f, p: torch.Tensor, n: int = 32768, chunk: int = 8192) -> float:
    """Largest |grad f| over probes drawn half in the initial ball, half near the points."""
    v = torch.randn(n // 2, 3, device=p.device)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    v = v * R_INIT * torch.rand(n // 2, 1, device=p.device).pow(1.0 / 3.0)
    s = p[torch.randint(0, len(p), (min(n - n // 2, len(p)),), device=p.device)]
    x = torch.cat([v, s + 0.01 * torch.randn_like(s)])
    slope = 0.0
    for xc in x.split(chunk):
        xc = xc.detach().requires_grad_(True)
        g = torch.autograd.grad(f(xc).sum(), xc)[0]
        slope = max(slope, float(g.norm(dim=-1).max()))
    return slope


def learning_rate(step: int, steps: int, lr: float, warmup: int) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    return lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def fit(o: torch.Tensor, p: torch.Tensor, args) -> torch.nn.Module:
    device = o.device
    t_obs = (p - o).norm(dim=-1)
    d = (p - o) / t_obs.unsqueeze(-1)
    n = len(o)
    batch = args.batch or (n if n <= 32768 else 16384)

    f = make_model(multires=args.L).to(device)
    if args.L == 0:
        f.geometric_init(R_INIT)
    else:
        init = INITS / f"sphere_L{args.L}.pt"
        if not init.exists():
            raise SystemExit(f"no sphere initialization for L={args.L}")
        f.load_state_dict(torch.load(init, map_location=device))

    cfg = TraceConfig(iters=args.iters, eps=args.eps, bsphere_start_radius=R_INIT,
                      t_far=1.3 * float(t_obs.max()) + 2 * R_INIT)
    field = None
    if args.trace_graph and device.type == "cuda":
        field = GraphedTraceField(f, exact_sizes=(batch,) if batch <= 16384 else ())
    opt = torch.optim.Adam(f.parameters(), lr=args.lr)

    t0 = time.time()
    for step in range(args.steps + 1):
        if args.rescale_every and step and step % args.rescale_every == 0:
            slope = max_slope(f, p)
            if math.isfinite(slope) and abs(1 / max(slope, 1e-6) - 1) > 1e-3:
                f.output_scale *= max(slope, 1e-6)
                cfg.eps = args.eps / f.output_scale
        for group in opt.param_groups:
            group["lr"] = learning_rate(step, args.steps, args.lr, args.warmup)

        if batch < n:
            idx = torch.randint(0, n, (batch,), device=device)
            ob, db, tb = o[idx], d[idx], t_obs[idx]
        else:
            ob, db, tb = o, d, t_obs
        x, _, hit, normal = trace_idr(f, ob, db, cfg, trace_field=field)
        residual = ((x - ob) * db).sum(-1) - tb
        cos = (F.normalize(normal, dim=-1) * db).sum(-1).abs()
        valid = hit & (cos > args.grazing_cos)
        if not valid.any():
            raise RuntimeError(f"no ray hits the surface at step {step}")
        w = cos[valid]
        r = residual[valid] * (w / w.mean().clamp_min(1e-6))
        loss = F.huber_loss(r, torch.zeros_like(r), delta=args.huber_delta)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0)):
            opt.step()

        if step % args.log_every == 0:
            print(f"step {step:5d}  loss {loss.item():.4e}  "
                  f"median depth error {residual[valid].abs().median().item():.5f}  "
                  f"hit {hit.float().mean().item():.1%}  {time.time() - t0:.0f}s", flush=True)
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scan", type=Path, help=".npz with sensors o (N, 3) and points p (N, 3)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--L", type=int, default=2, help="positional encoding level: 0, 2, 4 or 6")
    ap.add_argument("--huber-delta", type=float, help="default: chosen from the point spacing")
    ap.add_argument("--lr", type=float, help="default: 1e-4 for L=0, 1e-2 for L>0")
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--batch", type=int, default=0,
                    help="rays per step; default: all of them, or 16384 for scans above 32768")
    ap.add_argument("--iters", type=int, default=256, help="sphere tracing iterations")
    ap.add_argument("--eps", type=float, default=5e-4, help="sphere tracing tolerance")
    ap.add_argument("--grazing-cos", type=float, default=0.1)
    ap.add_argument("--rescale-every", type=int, default=50, help="0 keeps the certified field")
    ap.add_argument("--trace-graph", action=argparse.BooleanOptionalAction, default=True,
                    help="replay the tracing calls as CUDA graphs")
    ap.add_argument("--mesh-res", type=int, default=512, help="samples along the shortest axis")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    o, p, centre, scale = load_scan(args.scan)
    if args.huber_delta is None:
        args.huber_delta = huber_delta(p)
    if args.lr is None:
        args.lr = 1e-2 if args.L else 1e-4
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    print(f"{args.scan}: {len(p)} rays, L={args.L}, delta={args.huber_delta}")

    device = torch.device(args.device)
    to = lambda a: torch.from_numpy(a.astype(np.float32)).to(device)
    f = fit(to(o), to(p), args)
    torch.save({"model": f.state_dict(), "output_scale": f.output_scale, "L": args.L,
                "centre": centre, "scale": scale}, args.out / "field.pt")
    save_mc_mesh(f, args.out / "mesh.ply", p, args.mesh_res, args.device,
                 centre=centre, scale=scale)


if __name__ == "__main__":
    main()
