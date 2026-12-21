"""Rebuild the SRB and ShapeNet scans of the paper from the data released by their authors.

    python prepare_data.py srb         -> data/srb
    python prepare_data.py shapenet    -> data/shapenet
"""
from __future__ import annotations

import argparse
import io
import math
import struct
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import trimesh

# Scans and meshes of the DSR benchmark, github.com/raphaelsulzer/dsr-benchmark
SRB_URL = ("https://drive.usercontent.google.com/download"
           "?id=18usEYyY0A1KqbVdbwu7QDA2rH-UNRdsj&export=download&confirm=t")
# Watertight ShapeNet meshes, github.com/autonomousvision/occupancy_networks
SHAPENET_URL = ("https://s3.eu-central-1.amazonaws.com/avg-projects/"
                "occupancy_networks/data/watertight.zip")

SHAPES = ("anchor", "daratech", "dc", "gargoyle", "lordquas")
NOISE = (0, 0.125, 0.25, 0.5, 0.75, 1)
OUTLIERS = (0, 0.05, 0.1, 0.2)
SIGMA = 0.005       # ShapeNet noise, in the units of the watertight meshes


class RemoteFile(io.RawIOBase):
    """Part of a remote file, read by HTTP ranges, so that archives are not downloaded whole."""

    def __init__(self, url: str, start: int = 0, size: int | None = None):
        self.url, self.start, self.pos = url, start, 0
        if size is None:
            with self._get(0, 0) as r:
                size = int(r.headers["Content-Range"].split("/")[1])
        self.size = size

    def _get(self, a: int, b: int):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
        r = urllib.request.urlopen(request, timeout=60)
        if r.status != 206:
            raise OSError(f"{self.url} does not serve partial downloads")
        return r

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        with self._get(self.start + self.pos, self.start + self.pos + n - 1) as r:
            data = r.read()
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip(url: str, inner: str | None = None) -> zipfile.ZipFile:
    """A remote zip, or the uncompressed zip `inner` stored inside it."""
    raw = RemoteFile(url)
    archive = zipfile.ZipFile(io.BufferedReader(raw, 1 << 20))
    if inner is None:
        return archive
    info = archive.getinfo(inner)
    raw.seek(info.header_offset)
    header = raw.read(30)
    start = info.header_offset + 30 + sum(struct.unpack("<HH", header[26:30]))
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(url, start, info.file_size), 1 << 20))


def load_mesh(data: bytes) -> tuple[trimesh.Trimesh, np.ndarray, float]:
    """An .off mesh with the centre and scale that map it into the unit sphere."""
    mesh = trimesh.load(io.BytesIO(data), file_type="off", force="mesh")
    centre = 0.5 * (mesh.vertices.min(0) + mesh.vertices.max(0))
    return mesh, centre, float(np.linalg.norm(mesh.vertices - centre, axis=1).max())


def save_mesh(path: Path, mesh: trimesh.Trimesh, centre: np.ndarray, scale: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh((mesh.vertices - centre) / scale, mesh.faces, process=False).export(path)


def save_scan(path: Path, o, p, obj_r, centre, scale) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, o=o.astype(np.float32), p=p.astype(np.float32),
                        obj_r=np.float32(obj_r), world_centre=centre.astype(np.float32),
                        world_scale=np.float32(scale))


# ---------------------------------------------------------------- SRB

def rays(o, p, centre, scale):
    """Sensors, points, directions and depths in the unit-sphere frame, in single precision."""
    o, p = (o.astype(np.float64) - centre) / scale, (p.astype(np.float64) - centre) / scale
    t = np.linalg.norm(p - o, axis=1)
    return [a.astype(np.float32) for a in (o, p, (p - o) / t[:, None], t)]


def scanner_noise(clean, noisy):
    """Clean depths and range errors of the rays of the noisy scan, all present in the clean one."""
    from scipy.spatial import cKDTree
    key = lambda o, d: np.hstack([np.round(o, 4), np.round(d, 6)])
    gap, i = cKDTree(key(clean[0], clean[2])).query(key(noisy[0], noisy[2]))
    assert (gap < 1e-5).all(), "the two scans do not share their rays"
    t = clean[3][i].astype(np.float64)
    return t, noisy[3].astype(np.float64) - t


def uniform_outliers(o, p, n, seed):
    """n points uniform in the bounding box of the scan, each given to a random sensor."""
    p, sensors = p.astype(np.float64), np.unique(o, axis=0)
    rng = np.random.default_rng(seed)
    points = rng.uniform(p.min(0), p.max(0), size=(n, 3))
    return sensors[rng.integers(0, len(sensors), size=n)], points


def ray_outliers(o, p, d, t, obj_r, fraction, seed, margin=0.1):
    """Redraw the depth of some rays inside the scene sphere, away from the true depth."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(t))
    o, d, t = (a.astype(np.float64) for a in (o, d, t))
    b = 2 * np.einsum("ij,ij->i", d, o)
    root = np.sqrt(np.maximum(b * b - 4 * (np.einsum("ij,ij->i", o, o) - obj_r ** 2), 0))
    near, far = (-b - root) / 2, (-b + root) / 2
    before = np.clip(t - margin * obj_r - near, 0, None)
    after = np.clip(far - t - margin * obj_r, 0, None)
    s = rng.uniform(size=len(t)) * (before + after)
    drawn = np.where(s < before, near + s, t + margin * obj_r + s - before)
    drawn = np.where(before + after > 0, drawn, np.where(far - t >= t - near, far, near))
    i = order[:math.floor(fraction * len(t))]
    t[i] = drawn[i]
    return o + t[:, None] * d


def make_srb(out: Path) -> None:
    archive = open_zip(SRB_URL)
    for k, shape in enumerate(SHAPES):
        mesh, centre, scale = load_mesh(archive.read(f"reconbench/mesh/{shape}.off"))
        save_mesh(out / "gt" / f"{shape}.ply", mesh, centre, scale)
        scans = []
        for config in (1, 2):       # the clean and the noisy scan
            z = np.load(io.BytesIO(archive.read(f"reconbench/scan/{shape}_{config}.npz")))
            scans.append(rays(z["sensor_position"], z["points"], centre, scale))
        o, p, d, t = scans[0]
        obj_r = np.linalg.norm(p.astype(np.float64), axis=1).max()
        save = lambda name, o, p: save_scan(out / name, o, p, obj_r, centre, scale)

        t_clean, error = scanner_noise(*scans)
        o2, d2 = scans[1][0].astype(np.float64), scans[1][2].astype(np.float64)
        d2 /= np.linalg.norm(d2, axis=1, keepdims=True)
        for level in NOISE:
            save(f"noise/{shape}_{level}.npz", o2, o2 + (t_clean + level * error)[:, None] * d2)

        n = [math.floor(a * len(p)) for a in OUTLIERS]
        o_out, p_out = uniform_outliers(o, p, max(n), 20260728 + k)
        for level, m in zip(OUTLIERS, n):
            save(f"outliers/{shape}_{level}.npz", np.concatenate([o, o_out[:m]]),
                 np.concatenate([p, p_out[:m].astype(np.float32)]))
        save(f"ray_outliers/{shape}_0.1.npz", o,
             ray_outliers(o, p, d, t, np.float32(obj_r), 0.1, 20260911 + k))
        print(shape, flush=True)


# ----------------------------------------------------------- ShapeNet
# Python version of the `scan` tool of github.com/raphaelsulzer/mesh-tools (MIT licence), with the
# random numbers of the C++ libraries it uses, so that the scans are the same.

class Rand48:
    """boost::rand48, used by CGAL to draw the sensors and the targets."""

    def __init__(self, seed: int):
        self.x = (seed << 16) | 0x330E
        self()      # CGAL::Random draws one number when it is created

    def __call__(self) -> float:
        self.x = (self.x * 0x5DEECE66D + 0xB) & ((1 << 48) - 1)
        return (self.x >> 17) / 2 ** 31

    def on_sphere(self) -> tuple[float, float, float]:
        alpha = self() * 2 * math.pi
        z = 2 * self() - 1
        r = math.sqrt(1 - z * z)
        return r * math.cos(alpha), r * math.sin(alpha), z


class MinStd:
    """std::default_random_engine of libstdc++, with its integer and normal distributions."""
    RANGE = 2 ** 31 - 2

    def __init__(self, seed: int):
        self.x, self.saved = seed, None

    def next(self) -> int:
        self.x = self.x * 16807 % (2 ** 31 - 1)
        return self.x - 1

    def integer(self, n: int) -> int:
        scale = (self.RANGE - 1) // n
        while True:
            v = self.next()
            if v < n * scale:
                return v // scale

    def uniform(self) -> float:
        low = float(self.next())
        return (low + float(self.next()) * self.RANGE) / (float(self.RANGE) * self.RANGE)

    def normal(self) -> float:
        if self.saved is not None:
            v, self.saved = self.saved, None
            return v
        while True:
            x, y = 2 * self.uniform() - 1, 2 * self.uniform() - 1
            r2 = x * x + y * y
            if 0 < r2 <= 1:
                break
        m = math.sqrt(-2 * math.log(r2) / r2)
        self.saved = x * m
        return y * m


def sensors_and_targets(n_sensors: int, n_targets: int):
    """Sensors on two spheres (3.5 and 2.5 times the scene radius), targets on the unit one."""
    rng = Rand48(42)
    first = [rng.on_sphere() for _ in range(3)]
    draw = lambda point, n: [point] + [rng.on_sphere() for _ in range(n - 1)]
    outer = 3.5 * np.array(draw(first[0], n_sensors // 2))
    inner = 2.5 * np.array(draw(first[1], n_sensors // 2))
    return np.concatenate([outer, inner]), np.array(draw(first[2], n_targets))


def first_hits(mesh: trimesh.Trimesh, o: np.ndarray, d: np.ndarray) -> np.ndarray:
    """First intersection of each ray with the mesh, nan if none."""
    face = mesh.ray.intersects_first(o, d)
    a, n = mesh.triangles[face][:, 0], np.cross(*np.moveaxis(np.diff(mesh.triangles[face], axis=1), 1, 0))
    t = np.einsum("ij,ij->i", a - o, n) / np.einsum("ij,ij->i", d, n)
    return np.where((face >= 0)[:, None], o + t[:, None] * d, np.nan)


def scan(mesh: trimesh.Trimesh, sensors: np.ndarray, targets: np.ndarray, n: int):
    """n rays that hit the mesh, with their hits, isotropic noise and noise along the ray."""
    lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
    centre, radius = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2
    c, q = sensors * radius + centre, targets * radius + centre
    i, j = (a.ravel() for a in np.indices((len(c), len(q))))
    hits = first_hits(mesh, c[i], q[j] - c[i]).reshape(len(c), len(q), 3)
    rng, o, p, noise = MinStd(42), [], [], []
    while len(p) < n:
        i, j = rng.integer(len(c)), rng.integer(len(q))
        if np.isfinite(hits[i, j, 0]):
            o.append(c[i])
            p.append(hits[i, j])
            noise.append([SIGMA * rng.normal() for _ in range(3)])
    o, p, noise = np.array(o), np.array(p), np.array(noise)
    d = (p - o) / np.linalg.norm(p - o, axis=1, keepdims=True)
    return o, p + noise, p + noise[:, :1] * d


def make_shapenet(out: Path) -> None:
    sensors, targets = sensors_and_targets(10, 3000)
    models = {}
    for line in (Path(__file__).parent / "shapenet_models.txt").read_text().split():
        category, model = line.split("/")
        models.setdefault(category, []).append(model)
    for category, names in models.items():
        archive = open_zip(SHAPENET_URL, f"{category}.zip")
        for name in names:
            mesh, centre, scale = load_mesh(
                archive.read(f"{category}/4_watertight_scaled/{name}.off"))
            save_mesh(out / "gt" / f"{category}_{name}.ply", mesh, centre, scale)
            o, isotropic, aligned = scan(mesh, sensors, targets, 3000)
            for kind, p in (("isotropic", isotropic), ("ray_aligned", aligned)):
                obj_r = np.linalg.norm((p - centre) / scale, axis=1).max()
                save_scan(out / kind / f"{category}_{name}.npz",
                          (o - centre) / scale, (p - centre) / scale, obj_r, centre, scale)
        print(category, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=("srb", "shapenet"))
    ap.add_argument("--out", type=Path, help="default: data/<dataset>")
    args = ap.parse_args()
    out = args.out or Path("data") / args.dataset
    (make_srb if args.dataset == "srb" else make_shapenet)(out)


if __name__ == "__main__":
    main()
