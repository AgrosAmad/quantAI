"""Mesh loading, signed-distance sampling and marching-cubes export for the 3D (SDF) benchmark.

The distance/sign functions are written once for both NumPy and PyTorch (``xp`` = numpy or
torch) so verify_geometry_numpy.py can check exactly the code that runs on the GPU.
Unsigned distance: exact point-to-triangle distance. Sign: generalised winding number
(robust for the non-watertight meshes common in ShapeNet); inside => negative distance.
"""
import math
from pathlib import Path

import numpy as np


def load_obj(path):
    """Vertices (V, 3) and triangles (F, 3) from a Wavefront OBJ (polygons are fan-triangulated)."""
    verts, faces = [], []
    for line in Path(path).read_text(errors='ignore').splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == 'v':
            verts.append([float(x) for x in parts[1:4]])
        elif parts[0] == 'f':
            idx = []
            for token in parts[1:]:
                i = int(token.split('/')[0])
                idx.append(i - 1 if i > 0 else len(verts) + i)
            for k in range(1, len(idx) - 1):
                faces.append([idx[0], idx[k], idx[k + 1]])
    v, f = np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        raise ValueError(f'No mesh found in {path}')
    return v, f


def normalise(v):
    """DeepSDF convention: centre the bounding box, scale into the unit sphere with 3% margin."""
    centre = (v.min(0) + v.max(0)) / 2
    v = v - centre
    return v / (np.linalg.norm(v, axis=1).max() * 1.03)


def sample_surface(v, f, n, rng):
    tri = v[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(f), size=n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    t = tri[pick]
    return (1 - r1) * t[:, 0] + r1 * (1 - r2) * t[:, 1] + r1 * r2 * t[:, 2]


def query_points(v, f, n, rng):
    """Paper: 100k non-uniform samples per shape, denser near the surface (DeepSDF-style)."""
    near = int(0.9 * n)
    surface = sample_surface(v, f, near, rng)
    sigma = np.where(np.arange(near) % 2 == 0, 0.05, 0.0158)[:, None]   # DeepSDF variances 0.0025 / 0.00025
    pts = np.concatenate([surface + rng.normal(size=surface.shape) * sigma, rng.uniform(-1, 1, size=(n - near, 3))])
    return pts[rng.permutation(n)]


# ---------------------------------------------------------------- backend-agnostic geometry
def _dot(a, b):
    return (a * b).sum(-1)


def _cross(a, b, xp):
    return xp.stack((a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]), -1)


def _segment_dist2(p, a, b, xp):
    ab = b - a
    t = xp.clip(_dot(p - a, ab) / xp.clip(_dot(ab, ab), 1e-30, None), 0.0, 1.0)
    d = p - (a + t[..., None] * ab)
    return _dot(d, d)


def point_triangle_dist2(p, a, b, c, xp):
    """Squared distance between points p (P,1,3) and triangles a,b,c (1,F,3) -> (P,F)."""
    n = _cross(b - a, c - a, xp)
    n2 = _dot(n, n)
    nn2 = xp.clip(n2, 1e-30, None)
    w = p - a
    # barycentric test of the projection onto the plane
    s1 = _dot(_cross(b - a, p - a, xp), n)
    s2 = _dot(_cross(c - b, p - b, xp), n)
    s3 = _dot(_cross(a - c, p - c, xp), n)
    inside = (s1 >= 0) & (s2 >= 0) & (s3 >= 0) & (n2 > 1e-24)   # degenerate faces: edges only
    plane2 = _dot(w, n) ** 2 / nn2
    edge2 = xp.minimum(xp.minimum(_segment_dist2(p, a, b, xp), _segment_dist2(p, b, c, xp)), _segment_dist2(p, c, a, xp))
    return xp.where(inside, plane2, edge2)


def solid_angle_sum(p, a, b, c, xp):
    """Sum over triangles of the signed solid angle seen from p (Van Oosterom & Strackee) -> (P,)."""
    ra, rb, rc = a - p, b - p, c - p
    la, lb, lc = xp.sqrt(_dot(ra, ra)), xp.sqrt(_dot(rb, rb)), xp.sqrt(_dot(rc, rc))
    num = _dot(ra, _cross(rb, rc, xp))
    den = la * lb * lc + _dot(ra, rb) * lc + _dot(rb, rc) * la + _dot(rc, ra) * lb
    atan2 = xp.arctan2 if xp is np else xp.atan2
    return (2 * atan2(num, den)).sum(-1)


def signed_distance(points, v, f, xp, point_chunk=4096, face_chunk=8192):
    """Signed distance of points (P,3) to the mesh; negative inside (winding number > 0.5)."""
    out = []
    for i in range(0, len(points), point_chunk):
        p = points[i:i + point_chunk][:, None, :]
        best, wind = None, 0.0
        for j in range(0, len(f), face_chunk):
            fj = f[j:j + face_chunk]
            a, b, c = v[fj[:, 0]][None], v[fj[:, 1]][None], v[fj[:, 2]][None]
            d2 = point_triangle_dist2(p, a, b, c, xp)
            d2 = d2.min(-1) if xp is np else d2.min(-1).values
            best = d2 if best is None else xp.minimum(best, d2)
            wind = wind + solid_angle_sum(p, a, b, c, xp)
        dist = xp.sqrt(best)
        inside = abs(wind / (4 * math.pi)) > 0.5         # abs: tolerate consistently inverted faces
        out.append(xp.where(inside, -dist, dist))
    return xp.concatenate(out) if xp is np else xp.cat(out)


def marching_cubes_obj(sdf_grid, path, level=0.0):
    """Write the zero level set of an (R,R,R) SDF grid on [-1,1]^3 as OBJ. Needs scikit-image."""
    try:
        from skimage.measure import marching_cubes
    except ImportError:
        return False
    if not (sdf_grid.min() < level < sdf_grid.max()):
        return False
    r = sdf_grid.shape[0]
    verts, faces, _, _ = marching_cubes(sdf_grid, level=level, spacing=(2 / (r - 1),) * 3)
    verts = verts - 1.0
    with open(path, 'w') as fh:
        fh.writelines(f'v {x:.5f} {y:.5f} {z:.5f}\n' for x, y, z in verts)
        fh.writelines(f'f {a + 1} {b + 1} {c + 1}\n' for a, b, c in faces)
    return True


def chamfer(a, b, xp, chunk=4096):
    """Symmetric mean squared Chamfer distance between point sets a (N,3) and b (M,3)."""
    def one(x, y):
        m = []
        for i in range(0, len(x), chunk):
            d = ((x[i:i + chunk][:, None] - y[None]) ** 2).sum(-1)
            m.append(d.min(-1) if xp is np else d.min(-1).values)
        return (xp.concatenate(m) if xp is np else xp.cat(m)).mean()
    return float(one(a, b) + one(b, a))
